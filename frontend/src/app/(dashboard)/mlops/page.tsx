"use client";

import {
  Activity,
  AlertTriangle,
  ArrowUpCircle,
  CheckCircle2,
  ClipboardCheck,
  Database,
  ExternalLink,
  FlaskConical,
  GitCompareArrows,
  History,
  Loader2,
  Play,
  Radar,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";

import { PageHeader, Pagination, Section, StatCard, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingRows } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { errorMessage } from "@/lib/api/client";
import {
  useCaptureBaseline,
  useCheckDrift,
  useDriftHistory,
  useDriftReport,
  useEvaluateCandidate,
  useMlflowExperiments,
  useMlopsOverview,
  useModelPerformance,
  useOutcomes,
  usePromoteModel,
  useRecordOutcome,
  useRequestRetraining,
  useRetrainingRuns,
  useRollbackModel,
  useTaskEvaluations,
  useTaskLifecycle,
} from "@/lib/api/hooks";
import type {
  DriftReportBrief,
  DriftStatus,
  EvaluationReport,
  ModelVersionStage,
  RetrainingRun,
  TaskOverview,
} from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatDateTime, formatInteger, formatNumber, humanize } from "@/lib/format";

const TASKS = ["ai4i", "cmapss_fd001", "cmapss_fd002", "cmapss_fd003", "cmapss_fd004"] as const;
const ALL = "all";

const STAGE_STYLES: Record<string, { label: string; color: string }> = {
  production: { label: "Production", color: "var(--status-good)" },
  candidate: { label: "Candidate", color: "var(--chart-1)" },
  retired: { label: "Retired", color: "var(--muted-foreground)" },
  rejected: { label: "Rejected", color: "var(--status-critical)" },
};

const DRIFT_STYLES: Record<DriftStatus, { label: string; color: string }> = {
  ok: { label: "No drift", color: "var(--status-good)" },
  warning: { label: "Warning", color: "var(--status-warning)" },
  drift: { label: "Drift detected", color: "var(--status-critical)" },
  insufficient_data: { label: "Insufficient data", color: "var(--muted-foreground)" },
};

function DotBadge({ label, color }: { label: string; color: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border border-border bg-muted/40 px-2 py-0.5 text-xs font-medium whitespace-nowrap">
      <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ backgroundColor: color }} />
      {label}
    </span>
  );
}

function StageBadge({ stage }: { stage: string }) {
  const tone = STAGE_STYLES[stage] ?? { label: humanize(stage), color: "var(--muted-foreground)" };
  return <DotBadge label={tone.label} color={tone.color} />;
}

function DriftBadge({ status }: { status: DriftStatus | null | undefined }) {
  if (!status) return <span className="text-xs text-muted-foreground">Not checked</span>;
  const tone = DRIFT_STYLES[status] ?? { label: humanize(status), color: "var(--muted-foreground)" };
  return <DotBadge label={tone.label} color={tone.color} />;
}

function formatPrimaryMetrics(task: string, metrics: Record<string, unknown> | undefined): string {
  if (!metrics) return "—";
  if (task === "ai4i") {
    const clf = (metrics.classification as Record<string, number> | undefined) ?? (metrics as Record<string, number>);
    const f1 = clf?.f1;
    const pr = clf?.pr_auc;
    const rec = clf?.recall;
    const parts: string[] = [];
    if (typeof f1 === "number") parts.push(`F1 ${formatNumber(f1, 3)}`);
    if (typeof rec === "number") parts.push(`Recall ${formatNumber(rec, 3)}`);
    if (typeof pr === "number") parts.push(`PR-AUC ${formatNumber(pr, 3)}`);
    return parts.join(" · ") || "—";
  }
  const rmse = typeof metrics.rmse === "number" ? metrics.rmse : undefined;
  const mae = typeof metrics.mae === "number" ? metrics.mae : undefined;
  const parts: string[] = [];
  if (rmse !== undefined) parts.push(`RMSE ${formatNumber(rmse, 2)}`);
  if (mae !== undefined) parts.push(`MAE ${formatNumber(mae, 2)}`);
  return parts.join(" · ") || "—";
}

export default function MlopsPage() {
  const { hasRole } = useAuth();
  const isEngineer = hasRole("engineer");
  const isAdmin = hasRole("admin");
  const overview = useMlopsOverview();

  const tasks = overview.data?.tasks ?? [];
  const activeCount = tasks.filter((t) => Boolean(t.production_version)).length;
  const driftedCount = tasks.filter((t) => t.drift?.status === "drift").length;
  const warningCount = tasks.filter((t) => t.drift?.status === "warning").length;
  const candidateCount = tasks.reduce((acc, t) => acc + t.candidates, 0);
  const mlflow = overview.data?.mlflow;

  return (
    <>
      <PageHeader
        title="MLOps & model lifecycle"
        description="Experiment tracking in self-hosted MLflow, production promotion gates and rollback, sensor data drift vs. ground-truth performance, and automated retraining."
        actions={
          mlflow?.ui_url ? (
            <Button variant="outline" size="sm" asChild>
              <a href={mlflow.ui_url} target="_blank" rel="noreferrer">
                <ExternalLink aria-hidden />
                Open MLflow UI
              </a>
            </Button>
          ) : null
        }
      />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard
          label="Production models"
          icon={ShieldCheck}
          accent="var(--status-good)"
          value={`${formatInteger(activeCount)} / ${formatInteger(tasks.length || 5)}`}
          loading={overview.isLoading}
          footer={candidateCount ? `${formatInteger(candidateCount)} candidate(s) awaiting review` : "All tasks serving verified bundles"}
        />
        <StatCard
          label="MLflow tracking"
          icon={FlaskConical}
          accent={mlflow?.reachable ? "var(--status-good)" : "var(--status-warning)"}
          value={mlflow?.reachable ? "Connected" : mlflow?.configured ? "Unreachable" : "Local only"}
          loading={overview.isLoading}
          footer={mlflow?.uri ?? "Set PDM_MLFLOW_TRACKING_URI"}
        />
        <StatCard
          label="Drift status"
          icon={Radar}
          accent={driftedCount > 0 ? "var(--status-critical)" : warningCount > 0 ? "var(--status-warning)" : "var(--status-good)"}
          value={driftedCount > 0 ? `${formatInteger(driftedCount)} drifted` : warningCount > 0 ? `${formatInteger(warningCount)} warning` : "Nominal"}
          loading={overview.isLoading}
          footer={
            overview.data?.last_drift_check ? (
              <>
                Last check <Timestamp value={overview.data.last_drift_check} />
              </>
            ) : (
              "No drift checks run yet"
            )
          }
        />
        <StatCard
          label="Retraining pipeline"
          icon={RefreshCw}
          value={overview.data?.retraining_enabled ? "Enabled" : "Disabled"}
          loading={overview.isLoading}
          footer={
            overview.data?.last_retraining ? (
              <>
                Last run <Timestamp value={overview.data.last_retraining} />
              </>
            ) : (
              `Auto-promote: ${overview.data?.auto_promote ? "on" : "manual gate"}`
            )
          }
        />
      </div>

      <Tabs defaultValue="lifecycle" className="gap-4">
        <TabsList className="max-w-full overflow-x-auto">
          <TabsTrigger value="lifecycle">Lifecycle & registry</TabsTrigger>
          <TabsTrigger value="drift">Data drift</TabsTrigger>
          <TabsTrigger value="performance">Ground-truth performance</TabsTrigger>
          <TabsTrigger value="retraining">Retraining pipeline</TabsTrigger>
          <TabsTrigger value="mlflow">MLflow experiments</TabsTrigger>
        </TabsList>

        <TabsContent value="lifecycle" className="space-y-4">
          <FleetRegistryOverview tasks={tasks} loading={overview.isLoading} error={overview.error} onRetry={() => overview.refetch()} />
          <TaskLifecycleInspector canEvaluate={isEngineer} canPromote={isAdmin} />
        </TabsContent>

        <TabsContent value="drift" className="space-y-4">
          <DriftMonitoringSection canCheck={isEngineer} canBaseline={isAdmin} />
        </TabsContent>

        <TabsContent value="performance" className="space-y-4">
          <PerformanceMonitoringSection canRecord={isEngineer} />
        </TabsContent>

        <TabsContent value="retraining" className="space-y-4">
          <RetrainingPipelineSection canRequest={isAdmin} policy={overview.data?.retrain_policy} />
        </TabsContent>

        <TabsContent value="mlflow" className="space-y-4">
          <MlflowExperimentsSection mlflow={mlflow} />
        </TabsContent>
      </Tabs>
    </>
  );
}

function FleetRegistryOverview({
  tasks,
  loading,
  error,
  onRetry,
}: {
  tasks: TaskOverview[];
  loading: boolean;
  error: unknown;
  onRetry: () => void;
}) {
  return (
    <Section
      title="Active production models across tasks"
      description="Training a candidate never overwrites the serving model automatically. Promotion requires a passing held-out benchmark evaluation."
    >
      {loading ? (
        <LoadingRows rows={5} />
      ) : error ? (
        <ErrorState error={error} onRetry={onRetry} />
      ) : !tasks.length ? (
        <EmptyState icon={Database} title="No model tasks found in registry" />
      ) : (
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="pl-4">Task</TableHead>
                <TableHead>Production version</TableHead>
                <TableHead>Selected algorithm</TableHead>
                <TableHead>Benchmark test metrics</TableHead>
                <TableHead>Candidates</TableHead>
                <TableHead>Latest evaluation</TableHead>
                <TableHead>Input drift</TableHead>
                <TableHead className="pr-4">Trained</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {tasks.map((item) => (
                <TableRow key={item.task}>
                  <TableCell className="pl-4 font-mono text-xs font-medium">{item.task}</TableCell>
                  <TableCell className="font-mono text-xs">
                    {item.production_version ?? "—"}
                    {item.latest_version && item.latest_version !== item.production_version ? (
                      <span className="ml-2 text-[11px] text-muted-foreground">(latest: {item.latest_version})</span>
                    ) : null}
                  </TableCell>
                  <TableCell className="text-sm">{humanize(item.selected_model ?? "—")}</TableCell>
                  <TableCell className="tabular text-xs">{formatPrimaryMetrics(item.task, item.test_metrics)}</TableCell>
                  <TableCell className="tabular text-xs">
                    {item.candidates > 0 ? `${item.candidates} candidate` : "0"}
                    {item.rejected > 0 ? ` · ${item.rejected} rejected` : ""}
                  </TableCell>
                  <TableCell className="text-xs">
                    {item.latest_evaluation ? (
                      <DotBadge
                        label={item.latest_evaluation.passed ? "Passed gate" : "Failed gate"}
                        color={item.latest_evaluation.passed ? "var(--status-good)" : "var(--status-critical)"}
                      />
                    ) : (
                      <span className="text-muted-foreground">Baseline</span>
                    )}
                  </TableCell>
                  <TableCell>
                    <DriftBadge status={item.drift?.status} />
                  </TableCell>
                  <TableCell className="pr-4 text-xs">
                    <Timestamp value={item.trained_at} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </Section>
  );
}

function TaskLifecycleInspector({ canEvaluate, canPromote }: { canEvaluate: boolean; canPromote: boolean }) {
  const [task, setTask] = useState<string>("ai4i");
  const [promoteReason, setPromoteReason] = useState("Passed held-out benchmark acceptance checks");
  const [rollbackReason, setRollbackReason] = useState("Rolling back to previous verified production bundle");
  const [selectedEvaluation, setSelectedEvaluation] = useState<EvaluationReport | null>(null);

  const lifecycle = useTaskLifecycle(task);
  const evaluations = useTaskEvaluations(task);
  const evaluate = useEvaluateCandidate(task);
  const promote = usePromoteModel(task);
  const rollback = useRollbackModel(task);

  async function runEvaluate(version: string) {
    try {
      const report = await evaluate.mutateAsync({ version });
      setSelectedEvaluation(report);
      if (report.passed) {
        toast.success(`Candidate ${version} passed all acceptance checks`);
      } else {
        toast.warning(`Candidate ${version} failed acceptance criteria`);
      }
    } catch (error) {
      toast.error("Evaluation failed", { description: errorMessage(error) });
    }
  }

  async function runPromote(version: string, evaluationId?: string | null) {
    if (promoteReason.trim().length < 5) {
      toast.error("Enter a promotion reason (at least 5 characters).");
      return;
    }
    try {
      const res = await promote.mutateAsync({
        version,
        reason: promoteReason.trim(),
        evaluation_id: evaluationId ?? null,
      });
      toast.success(`Promoted ${task}@${res.event.version} to production`);
    } catch (error) {
      toast.error("Could not promote candidate", { description: errorMessage(error) });
    }
  }

  async function runRollback(to?: string | null) {
    if (rollbackReason.trim().length < 5) {
      toast.error("Enter a rollback reason (at least 5 characters).");
      return;
    }
    try {
      const res = await rollback.mutateAsync({ to: to ?? null, reason: rollbackReason.trim() });
      toast.success(`Rolled back ${task} to ${res.event.version}`);
    } catch (error) {
      toast.error("Rollback failed", { description: errorMessage(error) });
    }
  }

  const data = lifecycle.data;

  return (
    <>
      <Section
        title="Task version history, promotion gate & rollback"
        description="Inspect every trained bundle for a task, run the held-out acceptance gate, promote passing candidates, or roll back to an earlier verified version."
        actions={
          <Select value={task} onValueChange={setTask}>
            <SelectTrigger size="sm" className="w-44" aria-label="Select model task">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {TASKS.map((t) => (
                <SelectItem key={t} value={t}>
                  {t}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
      >
        {lifecycle.isLoading ? (
          <LoadingRows rows={4} />
        ) : lifecycle.isError || !data ? (
          <ErrorState error={lifecycle.error} onRetry={() => lifecycle.refetch()} />
        ) : (
          <div className="space-y-4">
            {canPromote ? (
              <div className="grid gap-3 border-b border-border bg-muted/20 p-4 md:grid-cols-2">
                <Field>
                  <FieldLabel htmlFor="promote-reason">Audit reason for promotion</FieldLabel>
                  <Input
                    id="promote-reason"
                    value={promoteReason}
                    onChange={(e) => setPromoteReason(e.target.value)}
                    placeholder="Reason recorded in lifecycle.json and audit log"
                  />
                </Field>
                <Field>
                  <FieldLabel htmlFor="rollback-reason">Rollback to previous production ({data.rollback_target ?? "none available"})</FieldLabel>
                  <div className="flex gap-2">
                    <Input
                      id="rollback-reason"
                      value={rollbackReason}
                      onChange={(e) => setRollbackReason(e.target.value)}
                      placeholder="Reason for rolling back"
                    />
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={!data.rollback_target || rollback.isPending}
                      onClick={() => runRollback(data.rollback_target)}
                    >
                      {rollback.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <RotateCcw aria-hidden />}
                      Rollback
                    </Button>
                  </div>
                </Field>
              </div>
            ) : null}

            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-4">Version</TableHead>
                    <TableHead>Stage</TableHead>
                    <TableHead>Algorithm</TableHead>
                    <TableHead>Dataset</TableHead>
                    <TableHead>Test metrics</TableHead>
                    <TableHead>Acceptance gate</TableHead>
                    <TableHead>Trained</TableHead>
                    <TableHead className="pr-4 text-right">Actions</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.versions.map((ver: ModelVersionStage) => (
                    <TableRow key={ver.version}>
                      <TableCell className="pl-4 font-mono text-xs font-medium">{ver.version}</TableCell>
                      <TableCell>
                        <StageBadge stage={ver.stage} />
                      </TableCell>
                      <TableCell className="text-sm">{humanize(ver.selected_model ?? "—")}</TableCell>
                      <TableCell className="font-mono text-xs">{ver.dataset_version ?? "—"}</TableCell>
                      <TableCell className="tabular text-xs">{formatPrimaryMetrics(task, ver.test_metrics)}</TableCell>
                      <TableCell className="text-xs">
                        {ver.latest_evaluation ? (
                          <span className="inline-flex items-center gap-1.5">
                            {ver.latest_evaluation.passed ? (
                              <CheckCircle2 aria-hidden className="size-3.5" style={{ color: "var(--status-good)" }} />
                            ) : (
                              <XCircle aria-hidden className="size-3.5" style={{ color: "var(--status-critical)" }} />
                            )}
                            {ver.latest_evaluation.passed
                              ? "Passed"
                              : `Failed (${ver.latest_evaluation.failed_checks.join(", ")})`}
                          </span>
                        ) : ver.is_production ? (
                          <span className="text-muted-foreground">Baseline production</span>
                        ) : (
                          <span className="text-muted-foreground">Not evaluated</span>
                        )}
                      </TableCell>
                      <TableCell className="text-xs">
                        <Timestamp value={ver.created_at} />
                      </TableCell>
                      <TableCell className="pr-4 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          {canEvaluate && !ver.is_production ? (
                            <Button
                              variant="outline"
                              size="xs"
                              disabled={evaluate.isPending}
                              onClick={() => runEvaluate(ver.version)}
                            >
                              {evaluate.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <GitCompareArrows aria-hidden />}
                              Evaluate
                            </Button>
                          ) : null}
                          {canPromote && !ver.is_production && ver.latest_evaluation?.passed ? (
                            <Button
                              size="xs"
                              disabled={promote.isPending}
                              onClick={() => runPromote(ver.version, ver.latest_evaluation?.evaluation_id)}
                            >
                              {promote.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <ArrowUpCircle aria-hidden />}
                              Promote
                            </Button>
                          ) : null}
                          {canPromote && !ver.is_production && ver.was_production ? (
                            <Button
                              variant="outline"
                              size="xs"
                              disabled={rollback.isPending}
                              onClick={() => runRollback(ver.version)}
                            >
                              Restore
                            </Button>
                          ) : null}
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </div>
        )}
      </Section>

      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Candidate evaluations" description={`Acceptance gate reports for ${task}`}>
          {evaluations.isLoading ? (
            <LoadingRows rows={3} />
          ) : !evaluations.data?.length ? (
            <EmptyState
              icon={GitCompareArrows}
              title="No candidate evaluations yet"
              description="Run Evaluate on a candidate version or trigger a retraining run to compare against production."
            />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">When</TableHead>
                  <TableHead>Candidate vs. baseline</TableHead>
                  <TableHead>Verdict</TableHead>
                  <TableHead className="pr-4 text-right">Details</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {evaluations.data.map((ev) => (
                  <TableRow key={ev.evaluation_id}>
                    <TableCell className="pl-4 text-xs">
                      <Timestamp value={ev.created_at} />
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {String(ev.candidate.version ?? "—")} vs. {String(ev.baseline?.version ?? "none")}
                    </TableCell>
                    <TableCell>
                      <DotBadge
                        label={ev.passed ? "Passed" : "Rejected"}
                        color={ev.passed ? "var(--status-good)" : "var(--status-critical)"}
                      />
                    </TableCell>
                    <TableCell className="pr-4 text-right">
                      <Button variant="ghost" size="xs" onClick={() => setSelectedEvaluation(ev)}>
                        Checks ({ev.checks.length})
                      </Button>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </Section>

        <Section title="Lifecycle audit trail" description={`Promotion and rollback history for ${task}`}>
          {!data?.history.length ? (
            <EmptyState icon={History} title="No lifecycle events" />
          ) : (
            <ul className="divide-y divide-border">
              {data.history.map((event, idx) => (
                <li key={`${event.at}-${idx}`} className="space-y-1 px-4 py-3 text-sm">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium">
                      {humanize(event.action)} → <span className="font-mono text-xs">{event.version}</span>
                      {event.previous ? (
                        <span className="text-xs text-muted-foreground"> (from {event.previous})</span>
                      ) : null}
                    </span>
                    <Timestamp value={event.at} className="text-xs text-muted-foreground" />
                  </div>
                  <p className="text-xs text-muted-foreground">
                    {event.reason} · by {event.actor}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </Section>
      </div>

      <Sheet open={selectedEvaluation !== null} onOpenChange={(open) => !open && setSelectedEvaluation(null)}>
        <SheetContent className="w-full overflow-y-auto sm:max-w-xl">
          {selectedEvaluation ? (
            <>
              <SheetHeader>
                <SheetTitle>Evaluation {selectedEvaluation.evaluation_id}</SheetTitle>
                <SheetDescription>
                  Task {selectedEvaluation.task} · Candidate {String(selectedEvaluation.candidate.version)} vs. Baseline{" "}
                  {String(selectedEvaluation.baseline?.version ?? "none")} · {formatDateTime(selectedEvaluation.created_at)}
                </SheetDescription>
              </SheetHeader>
              <div className="space-y-4 px-4 pb-6">
                <Section title="Acceptance checks">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead className="pl-4">Check</TableHead>
                        <TableHead>Result</TableHead>
                        <TableHead className="pr-4">Detail</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {selectedEvaluation.checks.map((chk) => (
                        <TableRow key={chk.name}>
                          <TableCell className="pl-4 font-mono text-xs">{chk.name}</TableCell>
                          <TableCell>
                            <DotBadge
                              label={chk.passed ? "Pass" : "Fail"}
                              color={chk.passed ? "var(--status-good)" : "var(--status-critical)"}
                            />
                          </TableCell>
                          <TableCell className="pr-4 text-xs text-muted-foreground">{chk.detail}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </Section>
              </div>
            </>
          ) : null}
        </SheetContent>
      </Sheet>
    </>
  );
}

function DriftMonitoringSection({ canCheck, canBaseline }: { canCheck: boolean; canBaseline: boolean }) {
  const [scopeFilter, setScopeFilter] = useState<string>(ALL);
  const [checkScope, setCheckScope] = useState<string>(ALL);
  const [windowHours, setWindowHours] = useState<string>("24");
  const [page, setPage] = useState(1);
  const [selectedId, setSelectedId] = useState<number | undefined>(undefined);

  const history = useDriftHistory({
    scope: scopeFilter === ALL ? undefined : scopeFilter,
    page,
    page_size: 10,
  });
  const detail = useDriftReport(selectedId);
  const checkDrift = useCheckDrift();
  const captureBaseline = useCaptureBaseline();

  async function runCheck() {
    const hrs = Number(windowHours);
    if (!Number.isFinite(hrs) || hrs <= 0) {
      toast.error("Enter a valid time window in hours.");
      return;
    }
    try {
      const reports = await checkDrift.mutateAsync({
        scope: checkScope === ALL ? null : checkScope,
        window_hours: hrs,
      });
      const drifted = reports.filter((r) => r.status === "drift").length;
      toast.success(
        `Checked ${reports.length} scope(s): ${drifted ? `${drifted} with drift detected` : "no drift detected"}`,
      );
    } catch (error) {
      toast.error("Drift check failed", { description: errorMessage(error) });
    }
  }

  async function runBaseline() {
    const hrs = Number(windowHours);
    try {
      const base = await captureBaseline.mutateAsync({
        scope: "ai4i",
        window_hours: Number.isFinite(hrs) && hrs > 0 ? hrs : 24,
      });
      toast.success(`Captured auxiliary baseline (${base.samples} samples, channels: ${base.channels.join(", ")})`);
    } catch (error) {
      toast.error("Could not capture auxiliary baseline", { description: errorMessage(error) });
    }
  }

  return (
    <>
      {canCheck ? (
        <Section
          title="Run sensor distribution drift check"
          description="Compares recent production sensor readings against the training split reference using Population Stability Index (PSI), 2-sample Kolmogorov–Smirnov test, and standardized mean shift."
          contentClassName="p-4"
        >
          <div className="flex flex-wrap items-end gap-3">
            <Field className="w-48">
              <FieldLabel htmlFor="check-scope">Scope</FieldLabel>
              <Select value={checkScope} onValueChange={setCheckScope}>
                <SelectTrigger id="check-scope" size="sm">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={ALL}>All production tasks</SelectItem>
                  {TASKS.map((t) => (
                    <SelectItem key={t} value={t}>
                      {t}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field className="w-36">
              <FieldLabel htmlFor="check-window">Window (hours)</FieldLabel>
              <Input
                id="check-window"
                type="number"
                min={1}
                max={2160}
                value={windowHours}
                onChange={(e) => setWindowHours(e.target.value)}
              />
            </Field>
            <Button size="sm" onClick={runCheck} disabled={checkDrift.isPending}>
              {checkDrift.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <Radar aria-hidden />}
              Run drift check
            </Button>
            {canBaseline ? (
              <Button size="sm" variant="outline" onClick={runBaseline} disabled={captureBaseline.isPending}>
                {captureBaseline.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <Database aria-hidden />}
                Capture auxiliary baseline (vibration & pressure)
              </Button>
            ) : null}
          </div>
        </Section>
      ) : null}

      <Section
        title="Drift report history"
        description="Select a report to inspect per-feature PSI, KS test statistic/p-value, and mean shifts."
        actions={
          <Select
            value={scopeFilter}
            onValueChange={(value) => {
              setScopeFilter(value);
              setPage(1);
            }}
          >
            <SelectTrigger size="sm" className="w-44" aria-label="Filter drift reports by scope">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>All scopes</SelectItem>
              {TASKS.map((t) => (
                <SelectItem key={t} value={t}>
                  {t}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
      >
        {history.isLoading ? (
          <LoadingRows rows={5} />
        ) : history.isError ? (
          <ErrorState error={history.error} onRetry={() => history.refetch()} />
        ) : !history.data?.items.length ? (
          <EmptyState
            icon={Radar}
            title="No drift reports recorded yet"
            description="Run a drift check above to compare current sensor distributions against the training reference."
          />
        ) : (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-4">Checked</TableHead>
                    <TableHead>Scope</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="text-right">Samples</TableHead>
                    <TableHead>Drifted features</TableHead>
                    <TableHead>Auxiliary</TableHead>
                    <TableHead>Policy recommendation</TableHead>
                    <TableHead className="pr-4 text-right">Details</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {history.data.items.map((item: DriftReportBrief) => (
                    <TableRow key={item.id}>
                      <TableCell className="pl-4 text-xs">
                        <Timestamp value={item.created_at} />
                      </TableCell>
                      <TableCell className="font-mono text-xs">{item.scope}</TableCell>
                      <TableCell>
                        <DriftBadge status={item.status} />
                      </TableCell>
                      <TableCell className="tabular text-right text-xs">
                        {formatInteger(item.samples)} ({formatInteger(item.machine_count)} machine{item.machine_count === 1 ? "" : "s"})
                      </TableCell>
                      <TableCell className="max-w-xs truncate font-mono text-xs">
                        {item.drifted_features.length ? item.drifted_features.join(", ") : "—"}
                      </TableCell>
                      <TableCell className="text-xs">{humanize(item.auxiliary_status ?? "—")}</TableCell>
                      <TableCell className="text-xs">
                        {humanize(String((item.recommendation as { action?: string })?.action ?? "none"))}
                      </TableCell>
                      <TableCell className="pr-4 text-right">
                        <Button variant="ghost" size="xs" onClick={() => setSelectedId(item.id)}>
                          Inspect
                        </Button>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            <Pagination
              page={page}
              pages={history.data.pages}
              total={history.data.total}
              pageSize={10}
              onPage={setPage}
              fetching={history.isFetching}
            />
          </>
        )}
      </Section>

      <Sheet open={selectedId !== undefined} onOpenChange={(open) => !open && setSelectedId(undefined)}>
        <SheetContent className="w-full overflow-y-auto sm:max-w-2xl">
          {detail.data ? (
            <>
              <SheetHeader>
                <SheetTitle>
                  Drift report #{detail.data.id} ({detail.data.scope})
                </SheetTitle>
                <SheetDescription>
                  Model {detail.data.model_version ?? "—"} · {formatInteger(detail.data.samples)} readings ·{" "}
                  {formatDateTime(detail.data.created_at)}
                </SheetDescription>
              </SheetHeader>
              <div className="space-y-4 px-4 pb-6">
                <Section title="Per-feature distribution comparison">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead className="pl-4">Feature</TableHead>
                        <TableHead>Status</TableHead>
                        <TableHead className="text-right">PSI</TableHead>
                        <TableHead className="text-right">KS stat</TableHead>
                        <TableHead className="text-right">KS p-val</TableHead>
                        <TableHead className="pr-4 text-right">Mean shift (σ)</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {Object.entries(detail.data.feature_summary).map(([name, feat]) => (
                        <TableRow key={name}>
                          <TableCell className="pl-4 font-mono text-xs">{name}</TableCell>
                          <TableCell>
                            <DriftBadge status={feat.status} />
                          </TableCell>
                          <TableCell className="tabular text-right text-xs">
                            {feat.psi !== null && feat.psi !== undefined ? formatNumber(feat.psi, 3) : "—"}
                          </TableCell>
                          <TableCell className="tabular text-right text-xs">
                            {feat.ks_statistic !== null && feat.ks_statistic !== undefined
                              ? formatNumber(feat.ks_statistic, 3)
                              : "—"}
                          </TableCell>
                          <TableCell className="tabular text-right text-xs">
                            {feat.ks_pvalue !== null && feat.ks_pvalue !== undefined
                              ? formatNumber(feat.ks_pvalue, 4)
                              : "—"}
                          </TableCell>
                          <TableCell className="tabular pr-4 text-right text-xs">
                            {feat.mean_shift_std !== null && feat.mean_shift_std !== undefined
                              ? formatNumber(feat.mean_shift_std, 2)
                              : "—"}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </Section>
              </div>
            </>
          ) : (
            <LoadingRows rows={6} />
          )}
        </SheetContent>
      </Sheet>
    </>
  );
}

function PerformanceMonitoringSection({ canRecord }: { canRecord: boolean }) {
  const [predictionId, setPredictionId] = useState("");
  const [failureOccurred, setFailureOccurred] = useState(false);
  const [failureMode, setFailureMode] = useState<string>("none");
  const [notes, setNotes] = useState("");
  const [page, setPage] = useState(1);

  const perf = useModelPerformance();
  const outcomes = useOutcomes({ page, page_size: 10 });
  const record = useRecordOutcome();

  async function submitOutcome(e: React.FormEvent) {
    e.preventDefault();
    const id = Number(predictionId);
    if (!Number.isInteger(id) || id <= 0) {
      toast.error("Enter a valid failure prediction ID.");
      return;
    }
    try {
      await record.mutateAsync({
        failure_prediction_id: id,
        failure_occurred: failureOccurred,
        failure_mode: failureOccurred && failureMode !== "none" ? (failureMode as "twf" | "hdf" | "pwf" | "osf" | "rnf") : null,
        notes: notes.trim() || null,
      });
      toast.success(`Recorded ground-truth outcome for prediction #${id}`);
      setPredictionId("");
      setNotes("");
    } catch (error) {
      toast.error("Could not record outcome", { description: errorMessage(error) });
    }
  }

  return (
    <>
      <Section
        title="Failure classification performance (ground-truth outcomes)"
        description={
          perf.data?.note ??
          "Live precision, recall, and F1 are computed strictly from predictions paired with recorded ground-truth outcomes—never estimated from input drift."
        }
      >
        {perf.isLoading ? (
          <LoadingRows rows={3} />
        ) : perf.isError ? (
          <ErrorState error={perf.error} onRetry={() => perf.refetch()} />
        ) : !perf.data?.classification.length ? (
          <EmptyState icon={ClipboardCheck} title="No classification models active" />
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Task & version</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Labels (Failures)</TableHead>
                  <TableHead className="text-right">TP / FP / FN / TN</TableHead>
                  <TableHead className="text-right">Live Recall / Precision / F1</TableHead>
                  <TableHead className="pr-4">Assessment</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {perf.data.classification.map((c) => (
                  <TableRow key={`${c.task}-${c.model_version}`}>
                    <TableCell className="pl-4 font-mono text-xs">
                      {c.task}@{c.model_version}
                    </TableCell>
                    <TableCell>
                      <DotBadge
                        label={
                          c.status === "insufficient_ground_truth"
                            ? "Insufficient ground truth"
                            : c.degraded
                              ? "Degraded"
                              : "Nominal"
                        }
                        color={
                          c.status === "insufficient_ground_truth"
                            ? "var(--muted-foreground)"
                            : c.degraded
                              ? "var(--status-critical)"
                              : "var(--status-good)"
                        }
                      />
                    </TableCell>
                    <TableCell className="tabular text-right text-xs">
                      {formatInteger(c.labels)} ({formatInteger(c.failures)})
                    </TableCell>
                    <TableCell className="tabular text-right text-xs">
                      {c.true_positives} / {c.false_positives} / {c.false_negatives} / {c.true_negatives}
                    </TableCell>
                    <TableCell className="tabular text-right text-xs">
                      {c.recall !== null && c.recall !== undefined
                        ? `${formatNumber(c.recall, 3)} / ${formatNumber(c.precision ?? 0, 3)} / ${formatNumber(c.f1 ?? 0, 3)}`
                        : "—"}
                    </TableCell>
                    <TableCell className="pr-4 text-xs text-muted-foreground">{c.detail}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </Section>

      <Section
        title="Remaining Useful Life performance (held-out engine replay ground truth)"
        description="Evaluated only on held-out validation/test units so training-unit memorization never masks degradation."
      >
        {perf.isLoading ? (
          <LoadingRows rows={4} />
        ) : !perf.data?.rul.length ? (
          <EmptyState icon={Activity} title="No RUL models active" />
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Task & version</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Held-out points (Engines)</TableHead>
                  <TableHead className="text-right">Held-out MAE / RMSE</TableHead>
                  <TableHead className="pr-4">Assessment</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {perf.data.rul.map((r) => (
                  <TableRow key={`${r.task}-${r.model_version}`}>
                    <TableCell className="pl-4 font-mono text-xs">
                      {r.task}@{r.model_version}
                    </TableCell>
                    <TableCell>
                      <DotBadge
                        label={
                          r.status === "insufficient_ground_truth"
                            ? "Insufficient ground truth"
                            : r.degraded
                              ? "Degraded"
                              : "Nominal"
                        }
                        color={
                          r.status === "insufficient_ground_truth"
                            ? "var(--muted-foreground)"
                            : r.degraded
                              ? "var(--status-critical)"
                              : "var(--status-good)"
                        }
                      />
                    </TableCell>
                    <TableCell className="tabular text-right text-xs">
                      {formatInteger(r.held_out_points)} ({formatInteger(r.engines)})
                    </TableCell>
                    <TableCell className="tabular text-right text-xs">
                      {r.held_out_mae !== null && r.held_out_mae !== undefined
                        ? `${formatNumber(r.held_out_mae, 2)} / ${formatNumber(r.held_out_rmse ?? 0, 2)} cycles`
                        : "—"}
                    </TableCell>
                    <TableCell className="pr-4 text-xs text-muted-foreground">{r.detail}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </Section>

      <div className="grid gap-4 xl:grid-cols-3">
        {canRecord ? (
          <Section
            title="Record ground-truth outcome"
            description="Pair a failure prediction with what actually happened on the shop floor."
            contentClassName="p-4"
          >
            <form onSubmit={submitOutcome} className="space-y-3">
              <FieldGroup className="gap-3">
                <Field>
                  <FieldLabel htmlFor="outcome-pred-id">Failure prediction ID</FieldLabel>
                  <Input
                    id="outcome-pred-id"
                    type="number"
                    min={1}
                    placeholder="e.g. 42"
                    value={predictionId}
                    onChange={(e) => setPredictionId(e.target.value)}
                  />
                </Field>
                <label className="flex cursor-pointer items-center justify-between gap-3 rounded-md border border-border px-3 py-2 text-sm">
                  <span>Actual machine failure occurred</span>
                  <Switch checked={failureOccurred} onCheckedChange={setFailureOccurred} />
                </label>
                {failureOccurred ? (
                  <Field>
                    <FieldLabel htmlFor="outcome-mode">Failure mode (optional)</FieldLabel>
                    <Select value={failureMode} onValueChange={setFailureMode}>
                      <SelectTrigger id="outcome-mode" size="sm">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="none">Unspecified</SelectItem>
                        <SelectItem value="twf">Tool wear failure (TWF)</SelectItem>
                        <SelectItem value="hdf">Heat dissipation failure (HDF)</SelectItem>
                        <SelectItem value="pwf">Power failure (PWF)</SelectItem>
                        <SelectItem value="osf">Overstrain failure (OSF)</SelectItem>
                        <SelectItem value="rnf">Random failure (RNF)</SelectItem>
                      </SelectContent>
                    </Select>
                  </Field>
                ) : null}
                <Field>
                  <FieldLabel htmlFor="outcome-notes">Inspection notes</FieldLabel>
                  <Input
                    id="outcome-notes"
                    placeholder="Technician finding or ticket reference"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                  />
                </Field>
                <Button type="submit" size="sm" disabled={record.isPending}>
                  {record.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <ClipboardCheck aria-hidden />}
                  Save outcome
                </Button>
              </FieldGroup>
            </form>
          </Section>
        ) : null}

        <Section
          title="Recorded prediction outcomes"
          description="Verified outcomes used for live classification metrics and supplementary retraining snapshots."
          className={canRecord ? "xl:col-span-2" : "xl:col-span-3"}
        >
          {outcomes.isLoading ? (
            <LoadingRows rows={4} />
          ) : outcomes.isError ? (
            <ErrorState error={outcomes.error} onRetry={() => outcomes.refetch()} />
          ) : !outcomes.data?.items.length ? (
            <EmptyState
              icon={ClipboardCheck}
              title="No ground-truth outcomes recorded yet"
              description="Record technician findings against failure predictions to unlock live precision, recall, and F1 monitoring."
            />
          ) : (
            <>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-4">Observed</TableHead>
                    <TableHead>Prediction</TableHead>
                    <TableHead>Model output</TableHead>
                    <TableHead>Actual outcome</TableHead>
                    <TableHead>Origin</TableHead>
                    <TableHead className="pr-4">Notes</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {outcomes.data.items.map((item) => (
                    <TableRow key={item.id}>
                      <TableCell className="pl-4 text-xs">
                        <Timestamp value={item.observed_at} />
                      </TableCell>
                      <TableCell className="font-mono text-xs">#{item.failure_prediction_id}</TableCell>
                      <TableCell className="tabular text-xs">
                        {item.predicted_failure ? "Failure" : "Healthy"} ({formatNumber(item.failure_probability * 100, 1)}%)
                      </TableCell>
                      <TableCell>
                        <DotBadge
                          label={
                            item.failure_occurred
                              ? `Failure${item.failure_mode ? ` (${item.failure_mode.toUpperCase()})` : ""}`
                              : "No failure"
                          }
                          color={item.failure_occurred ? "var(--status-critical)" : "var(--status-good)"}
                        />
                      </TableCell>
                      <TableCell className="text-xs">{humanize(item.label_origin)}</TableCell>
                      <TableCell className="max-w-xs truncate pr-4 text-xs text-muted-foreground">
                        {item.notes ?? "—"}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              <Pagination
                page={page}
                pages={outcomes.data.pages}
                total={outcomes.data.total}
                pageSize={10}
                onPage={setPage}
                fetching={outcomes.isFetching}
              />
            </>
          )}
        </Section>
      </div>
    </>
  );
}

function RetrainingPipelineSection({
  canRequest,
  policy,
}: {
  canRequest: boolean;
  policy: Record<string, unknown> | undefined;
}) {
  const [task, setTask] = useState<string>("ai4i");
  const [reason, setReason] = useState("Scheduled retraining and candidate benchmark evaluation");
  const [includeLabels, setIncludeLabels] = useState(true);
  const [page, setPage] = useState(1);
  const [selectedRun, setSelectedRun] = useState<RetrainingRun | null>(null);

  const runs = useRetrainingRuns({ page, page_size: 10 });
  const requestRetraining = useRequestRetraining();

  async function submitRetraining(e: React.FormEvent) {
    e.preventDefault();
    if (reason.trim().length < 5) {
      toast.error("Enter a reason (at least 5 characters).");
      return;
    }
    try {
      const run = await requestRetraining.mutateAsync({
        task,
        reason: reason.trim(),
        include_labels: includeLabels,
      });
      toast.success(`Retraining run #${run.id} queued for ${task}`);
    } catch (error) {
      toast.error("Could not start retraining", { description: errorMessage(error) });
    }
  }

  return (
    <>
      <div className="grid gap-4 xl:grid-cols-3">
        {canRequest ? (
          <Section
            title="Start retraining pipeline"
            description="Validates new labels, trains a candidate model while production keeps serving, and runs the held-out acceptance gate."
            contentClassName="p-4"
          >
            <form onSubmit={submitRetraining} className="space-y-3">
              <FieldGroup className="gap-3">
                <Field>
                  <FieldLabel htmlFor="retrain-task">Model task</FieldLabel>
                  <Select value={task} onValueChange={setTask}>
                    <SelectTrigger id="retrain-task" size="sm">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {TASKS.map((t) => (
                        <SelectItem key={t} value={t}>
                          {t}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Field>
                <Field>
                  <FieldLabel htmlFor="retrain-reason">Reason</FieldLabel>
                  <Input
                    id="retrain-reason"
                    value={reason}
                    onChange={(e) => setReason(e.target.value)}
                    placeholder="Why this retraining is requested"
                  />
                </Field>
                {task === "ai4i" ? (
                  <label className="flex cursor-pointer items-center justify-between gap-3 rounded-md border border-border px-3 py-2 text-sm">
                    <span>Include validated production outcome labels</span>
                    <Switch checked={includeLabels} onCheckedChange={setIncludeLabels} />
                  </label>
                ) : null}
                <FieldDescription>
                  Held-out test splits remain untouched so candidate vs. production benchmark comparisons stay fair.
                </FieldDescription>
                <Button type="submit" size="sm" disabled={requestRetraining.isPending}>
                  {requestRetraining.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <Play aria-hidden />}
                  Queue retraining run
                </Button>
              </FieldGroup>
            </form>
          </Section>
        ) : null}

        <Section
          title="Retraining runs"
          description="Every run logs its label snapshot, candidate version, and benchmark comparison against production."
          className={canRequest ? "xl:col-span-2" : "xl:col-span-3"}
          actions={
            policy ? (
              <span className="text-xs text-muted-foreground">
                Policy: auto-retrain {policy.auto_retrain ? "on" : "off"} · min {String(policy.min_drifted_features ?? 2)} drifted features ×{" "}
                {String(policy.consecutive_reports ?? 2)} reports
              </span>
            ) : null
          }
        >
          {runs.isLoading ? (
            <LoadingRows rows={4} />
          ) : runs.isError ? (
            <ErrorState error={runs.error} onRetry={() => runs.refetch()} />
          ) : !runs.data?.items.length ? (
            <EmptyState
              icon={RefreshCw}
              title="No retraining runs yet"
              description="Queue a retraining run or enable automatic retraining when persistent drift is detected."
            />
          ) : (
            <>
              <div className="overflow-x-auto">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead className="pl-4">Run</TableHead>
                      <TableHead>Task</TableHead>
                      <TableHead>Trigger</TableHead>
                      <TableHead>Status</TableHead>
                      <TableHead>Outcome</TableHead>
                      <TableHead>Baseline → Candidate</TableHead>
                      <TableHead className="pr-4 text-right">Details</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {runs.data.items.map((run) => (
                      <TableRow key={run.id}>
                        <TableCell className="pl-4 text-xs">
                          <span className="font-mono font-medium">#{run.id}</span> · <Timestamp value={run.created_at} />
                        </TableCell>
                        <TableCell className="font-mono text-xs">{run.task}</TableCell>
                        <TableCell className="text-xs">{humanize(run.trigger)}</TableCell>
                        <TableCell className="text-xs">{humanize(run.status)}</TableCell>
                        <TableCell>
                          {run.outcome ? (
                            <DotBadge
                              label={humanize(run.outcome)}
                              color={
                                run.outcome === "promoted" || run.outcome === "accepted"
                                  ? "var(--status-good)"
                                  : run.outcome === "rejected"
                                    ? "var(--status-critical)"
                                    : "var(--status-warning)"
                              }
                            />
                          ) : (
                            <span className="text-xs text-muted-foreground">—</span>
                          )}
                        </TableCell>
                        <TableCell className="font-mono text-xs">
                          {run.baseline_version ?? "—"} → {run.candidate_version ?? "—"}
                        </TableCell>
                        <TableCell className="pr-4 text-right">
                          <Button variant="ghost" size="xs" onClick={() => setSelectedRun(run)}>
                            Inspect
                          </Button>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
              <Pagination
                page={page}
                pages={runs.data.pages}
                total={runs.data.total}
                pageSize={10}
                onPage={setPage}
                fetching={runs.isFetching}
              />
            </>
          )}
        </Section>
      </div>

      <Sheet open={selectedRun !== null} onOpenChange={(open) => !open && setSelectedRun(null)}>
        <SheetContent className="w-full overflow-y-auto sm:max-w-xl">
          {selectedRun ? (
            <>
              <SheetHeader>
                <SheetTitle>
                  Retraining run #{selectedRun.id} ({selectedRun.task})
                </SheetTitle>
                <SheetDescription>
                  {humanize(selectedRun.status)} · Outcome: {humanize(selectedRun.outcome ?? "pending")} ·{" "}
                  {selectedRun.reason}
                </SheetDescription>
              </SheetHeader>
              <div className="space-y-4 px-4 pb-6 text-xs">
                <dl className="grid grid-cols-2 gap-3 rounded-md border border-border p-3">
                  <div>
                    <dt className="text-muted-foreground">Baseline version</dt>
                    <dd className="font-mono">{selectedRun.baseline_version ?? "—"}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Candidate version</dt>
                    <dd className="font-mono">{selectedRun.candidate_version ?? "—"}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Supplementary snapshot</dt>
                    <dd className="font-mono">{selectedRun.snapshot_id ?? "None (base dataset)"}</dd>
                  </div>
                  <div>
                    <dt className="text-muted-foreground">Evaluation ID</dt>
                    <dd className="font-mono">{selectedRun.evaluation_id ?? "—"}</dd>
                  </div>
                </dl>
                {selectedRun.error ? (
                  <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-destructive">
                    {selectedRun.error}
                  </div>
                ) : null}
                {selectedRun.log_tail ? (
                  <Section title="Execution log tail" contentClassName="p-3">
                    <pre className="max-h-72 overflow-auto font-mono text-[11px] whitespace-pre-wrap">
                      {selectedRun.log_tail}
                    </pre>
                  </Section>
                ) : null}
              </div>
            </>
          ) : null}
        </SheetContent>
      </Sheet>
    </>
  );
}

function MlflowExperimentsSection({
  mlflow,
}: {
  mlflow: { configured: boolean; reachable: boolean; uri: string | null; ui_url?: string | null; error?: string | null } | undefined;
}) {
  const [taskFilter, setTaskFilter] = useState<string>(ALL);
  const runs = useMlflowExperiments(
    taskFilter === ALL ? undefined : taskFilter,
    Boolean(mlflow?.configured && mlflow?.reachable),
  );

  if (!mlflow?.configured || !mlflow?.reachable) {
    return (
      <Section title="MLflow experiment tracking" description="Self-hosted MLflow tracking server status">
        <EmptyState
          icon={AlertTriangle}
          title={mlflow?.configured ? "MLflow server is unreachable" : "MLflow tracking URI is not configured"}
          description={
            mlflow?.error ??
            "Start the self-hosted MLflow container with `docker compose --profile mlops up -d mlflow` and set PDM_MLFLOW_TRACKING_URI=http://127.0.0.1:5000."
          }
        />
      </Section>
    );
  }

  return (
    <Section
      title="MLflow experiment runs"
      description={`Live runs from ${mlflow.uri} across failure classification, anomaly detection, RUL regression, LSTM forecasting, and candidate evaluations.`}
      actions={
        <Select value={taskFilter} onValueChange={setTaskFilter}>
          <SelectTrigger size="sm" className="w-44" aria-label="Filter MLflow runs by task">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>All tasks</SelectItem>
            {TASKS.map((t) => (
              <SelectItem key={t} value={t}>
                {t}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      }
    >
      {runs.isLoading ? (
        <LoadingRows rows={6} />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => runs.refetch()} />
      ) : !runs.data?.length ? (
        <EmptyState icon={FlaskConical} title="No MLflow runs found for this filter" />
      ) : (
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="pl-4">Experiment</TableHead>
                <TableHead>Run name</TableHead>
                <TableHead>Task</TableHead>
                <TableHead>Version</TableHead>
                <TableHead>Role</TableHead>
                <TableHead>Logged metrics</TableHead>
                <TableHead className="pr-4">Started</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {runs.data.map((run) => (
                <TableRow key={run.run_id}>
                  <TableCell className="pl-4 font-mono text-xs">{run.experiment ?? "—"}</TableCell>
                  <TableCell className="text-xs font-medium">{run.name ?? run.run_id.slice(0, 8)}</TableCell>
                  <TableCell className="font-mono text-xs">{run.task ?? "—"}</TableCell>
                  <TableCell className="font-mono text-xs">{run.model_version ?? "—"}</TableCell>
                  <TableCell className="text-xs">{humanize(run.role ?? "—")}</TableCell>
                  <TableCell className="tabular max-w-md truncate text-xs text-muted-foreground">
                    {Object.entries(run.metrics)
                      .slice(0, 4)
                      .map(([k, v]) => `${k}: ${formatNumber(v, 3)}`)
                      .join(" · ") || "—"}
                  </TableCell>
                  <TableCell className="pr-4 text-xs">
                    <Timestamp value={run.start_time} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </Section>
  );
}

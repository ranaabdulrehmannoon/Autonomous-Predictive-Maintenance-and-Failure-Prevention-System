"use client";

import { AlertOctagon, Gauge, ShieldAlert } from "lucide-react";
import { useMemo, useState } from "react";

import { TimeSeriesChart } from "@/components/charts";
import { FactorExplanation } from "@/components/explanations";
import { ALL, MachineSelect, PeriodSelect, periodStart, RiskSelect } from "@/components/filters";
import { PageHeader, Pagination, Section, StatCard, Timestamp } from "@/components/layout";
import { ActiveModels, MachineLink, useMachineLookup } from "@/components/models";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { RISK_TONES, RiskBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useAnalytics, useFailurePredictions } from "@/lib/api/hooks";
import type { FailurePrediction, RiskLevel } from "@/lib/api/types";
import { formatDateTime, formatInteger, formatPercent, humanize } from "@/lib/format";

const PAGE_SIZE = 20;
const LEVELS: RiskLevel[] = ["healthy", "warning", "high", "critical"];

export default function FailurePredictionPage() {
  const lookup = useMachineLookup();
  const snapshotMachines = [...lookup.values()].filter((m) => m.machine_type.monitoring_profile === "ai4i_snapshot");
  const [machine, setMachine] = useState(ALL);
  const [risk, setRisk] = useState(ALL);
  const [predicted, setPredicted] = useState(ALL);
  const [period, setPeriod] = useState("7d");
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<FailurePrediction | null>(null);
  // Fixed when the period changes, so the query key is stable between renders.
  const from = useMemo(() => periodStart(period), [period]);

  const base = { machine_id: machine === ALL ? undefined : machine, created_from: from };
  const list = useFailurePredictions({
    ...base,
    risk_level: risk === ALL ? undefined : risk,
    is_failure_predicted: predicted === ALL ? undefined : predicted,
    page,
    page_size: PAGE_SIZE,
  });
  // Totals per category come from the API's own counts (one row per request).
  const counts = {
    all: useFailurePredictions({ ...base, page_size: 1 }).data?.total,
    predicted: useFailurePredictions({ ...base, is_failure_predicted: true, page_size: 1 }).data?.total,
    healthy: useFailurePredictions({ ...base, risk_level: "healthy", page_size: 1 }).data?.total,
    warning: useFailurePredictions({ ...base, risk_level: "warning", page_size: 1 }).data?.total,
    high: useFailurePredictions({ ...base, risk_level: "high", page_size: 1 }).data?.total,
    critical: useFailurePredictions({ ...base, risk_level: "critical", page_size: 1 }).data?.total,
  };

  function change<T>(setter: (value: T) => void) {
    return (value: T) => {
      setter(value);
      setPage(1);
    };
  }

  return (
    <>
      <PageHeader
        title="Failure prediction"
        description="Probability that a CNC machine fails, from the AI4I failure classifier, with the sensor factors behind each prediction."
        actions={
          <>
            <MachineSelect value={machine} onChange={change(setMachine)} machines={snapshotMachines} />
            <PeriodSelect value={period} onChange={change(setPeriod)} />
          </>
        }
      />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Predictions" icon={Gauge} value={formatInteger(counts.all)} loading={counts.all === undefined} footer="In the selected period" />
        <StatCard
          label="Failures predicted"
          icon={AlertOctagon}
          accent={counts.predicted ? RISK_TONES.critical.color : undefined}
          value={formatInteger(counts.predicted)}
          loading={counts.predicted === undefined}
          footer={counts.all ? `${formatPercent((counts.predicted ?? 0) / counts.all)} of predictions` : "Above the decision threshold"}
        />
        <StatCard
          label="High or critical risk"
          icon={ShieldAlert}
          accent={RISK_TONES.high.color}
          value={formatInteger((counts.high ?? 0) + (counts.critical ?? 0))}
          loading={counts.high === undefined}
        />
        <Section title="Risk categories" contentClassName="space-y-1.5 px-4 py-3">
          {LEVELS.map((level) => (
            <div key={level} className="flex items-center justify-between text-xs">
              <RiskBadge risk={level} size="xs" />
              <span className="tabular font-medium">{formatInteger(counts[level])}</span>
            </div>
          ))}
        </Section>
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <ProbabilityTrend machineId={machine === ALL ? undefined : Number(machine)} from={from} />
        <ActiveModels taskPrefix="ai4i" title="Model information" />
      </div>

      <Section
        title="Prediction history"
        description="Select a row to see the contributing sensor factors"
        actions={
          <>
            <RiskSelect value={risk} onChange={change(setRisk)} />
            <Select value={predicted} onValueChange={change(setPredicted)}>
              <SelectTrigger size="sm" className="w-40" aria-label="Predicted outcome">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>Any outcome</SelectItem>
                <SelectItem value="true">Failure predicted</SelectItem>
                <SelectItem value="false">No failure predicted</SelectItem>
              </SelectContent>
            </Select>
          </>
        }
      >
        {list.isLoading ? (
          <LoadingRows rows={8} />
        ) : list.isError ? (
          <ErrorState error={list.error} onRetry={() => list.refetch()} />
        ) : !list.data?.items.length ? (
          <EmptyState icon={Gauge} title="No predictions in this view" description="Predictions are created when a CNC machine is assessed, for example from streamed readings." />
        ) : (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-4">Time</TableHead>
                    <TableHead>Machine</TableHead>
                    <TableHead className="text-right">Probability</TableHead>
                    <TableHead>Risk</TableHead>
                    <TableHead className="hidden md:table-cell">Outcome</TableHead>
                    <TableHead className="hidden lg:table-cell">Top factor</TableHead>
                    <TableHead className="pr-4 text-right">
                      <span className="sr-only">Details</span>
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {list.data.items.map((item) => {
                    const top = (item.top_factors as Array<{ description?: string }>)[0];
                    return (
                      <TableRow key={item.id}>
                        <TableCell className="pl-4 text-xs">
                          <Timestamp value={item.created_at} />
                        </TableCell>
                        <TableCell>
                          <MachineLink id={item.machine_id} lookup={lookup} />
                        </TableCell>
                        <TableCell className="tabular text-right font-medium">{formatPercent(item.failure_probability)}</TableCell>
                        <TableCell>
                          <RiskBadge risk={item.risk_level} size="xs" />
                        </TableCell>
                        <TableCell className="hidden text-xs md:table-cell">{item.is_failure_predicted ? "Failure predicted" : "No failure"}</TableCell>
                        <TableCell className="hidden max-w-xs truncate text-xs text-muted-foreground lg:table-cell">{top?.description ?? "—"}</TableCell>
                        <TableCell className="pr-4 text-right">
                          <Button variant="ghost" size="xs" onClick={() => setSelected(item)}>
                            Details
                          </Button>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </div>
            <Pagination page={page} pages={list.data.pages} total={list.data.total} pageSize={PAGE_SIZE} onPage={setPage} fetching={list.isFetching} />
          </>
        )}
      </Section>

      <Sheet open={selected !== null} onOpenChange={(open) => !open && setSelected(null)}>
        <SheetContent className="w-full overflow-y-auto sm:max-w-xl">
          {selected ? (
            <>
              <SheetHeader>
                <SheetTitle>Prediction #{selected.id}</SheetTitle>
                <SheetDescription>
                  {lookup.get(selected.machine_id)?.asset_tag ?? `Machine ${selected.machine_id}`} · {formatDateTime(selected.created_at)}
                </SheetDescription>
              </SheetHeader>
              <div className="space-y-4 px-4 pb-6">
                <dl className="grid grid-cols-2 gap-3 text-sm">
                  <div>
                    <dt className="text-xs text-muted-foreground">Failure probability</dt>
                    <dd className="tabular text-lg font-semibold">{formatPercent(selected.failure_probability)}</dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">Risk</dt>
                    <dd>
                      <RiskBadge risk={selected.risk_level} />
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">Decision threshold</dt>
                    <dd className="tabular">{formatPercent(selected.decision_threshold)}</dd>
                  </div>
                  <div>
                    <dt className="text-xs text-muted-foreground">Model</dt>
                    <dd>
                      {humanize(selected.model_family)} <span className="font-mono text-xs text-muted-foreground">{selected.model_version.version}</span>
                    </dd>
                  </div>
                </dl>
                <Section title="Contributing sensor factors">
                  <FactorExplanation factors={selected.top_factors} kind="failure" />
                </Section>
              </div>
            </>
          ) : null}
        </SheetContent>
      </Sheet>
    </>
  );
}

function ProbabilityTrend({ machineId, from }: { machineId: number | undefined; from: string | undefined }) {
  const series = useFailurePredictions({ machine_id: machineId, created_from: from, page_size: 100, sort: "-created_at" });
  const analytics = useAnalytics(30);

  if (machineId === undefined) {
    const daily = analytics.data?.daily.filter((day) => day.mean_failure_probability !== null) ?? [];
    return (
      <Section title="Mean failure probability per day" description="All CNC machines, last 30 days" className="xl:col-span-2" contentClassName="p-3">
        {analytics.isLoading ? (
          <LoadingBlock className="h-56" />
        ) : analytics.isError ? (
          <ErrorState error={analytics.error} onRetry={() => analytics.refetch()} />
        ) : !daily.length ? (
          <EmptyState icon={Gauge} title="No predictions in the last 30 days" />
        ) : (
          <TimeSeriesChart
            ariaLabel="Mean failure probability per day"
            data={daily.map((day) => ({ t: Date.parse(`${day.date}T12:00:00Z`), p: (day.mean_failure_probability ?? 0) * 100 }))}
            series={[{ key: "p", label: "Mean probability" }]}
            unit="%"
            domain={[0, 100]}
          />
        )}
      </Section>
    );
  }
  const items = [...(series.data?.items ?? [])].reverse();
  return (
    <Section title="Failure probability over time" description="Latest 100 predictions for this machine" className="xl:col-span-2" contentClassName="p-3">
      {series.isLoading ? (
        <LoadingBlock className="h-56" />
      ) : series.isError ? (
        <ErrorState error={series.error} onRetry={() => series.refetch()} />
      ) : !items.length ? (
        <EmptyState icon={Gauge} title="No predictions for this machine in the period" />
      ) : (
        <TimeSeriesChart
          ariaLabel="Failure probability over time"
          data={items.map((item) => ({ t: Date.parse(item.created_at), p: item.failure_probability * 100 }))}
          series={[{ key: "p", label: "Failure probability" }]}
          unit="%"
          domain={[0, 100]}
          references={[{ y: items[items.length - 1].decision_threshold * 100, label: "Decision threshold", color: "var(--status-serious)" }]}
        />
      )}
    </Section>
  );
}

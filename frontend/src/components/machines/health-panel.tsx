"use client";

import { HeartPulse } from "lucide-react";
import { useState } from "react";

import { TimeSeriesChart } from "@/components/charts";
import { DeviationExplanation, FactorExplanation } from "@/components/explanations";
import { InfoTip, Pagination, Section, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { RiskBadge } from "@/components/status";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useHealthHistory } from "@/lib/api/hooks";
import type { HealthAssessment, MachineDetail } from "@/lib/api/types";
import { formatNumber, formatPercent, humanize } from "@/lib/format";

/** Health trend, the latest assessment with its explanation, and the full assessment history. */
export function HealthPanel({ machine, engine }: { machine: MachineDetail; engine: boolean }) {
  const trend = useHealthHistory(machine.id, { page_size: 100 });
  const [page, setPage] = useState(1);
  const history = useHealthHistory(machine.id, { page, page_size: 15 });

  if (trend.isLoading) return <LoadingBlock />;
  if (trend.isError) return <ErrorState error={trend.error} onRetry={() => trend.refetch()} />;
  const assessments = trend.data?.items ?? [];
  if (!assessments.length) {
    return (
      <Section title="Health">
        <EmptyState
          icon={HeartPulse}
          title="Not assessed yet"
          description="A health assessment runs the models on this machine's data. Streamed readings are assessed automatically according to the inference policy."
        />
      </Section>
    );
  }
  const latest = assessments[0];
  const ordered = [...assessments].reverse();

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-3">
        <Section
          title={engine ? "Predicted remaining useful life" : "Failure probability"}
          description={`Last ${assessments.length} assessments`}
          className="xl:col-span-2"
          contentClassName="p-3"
        >
          {engine ? (
            <TimeSeriesChart
              ariaLabel="Predicted remaining useful life over time"
              data={ordered.filter((a) => a.rul_prediction).map((a) => ({ t: Date.parse(a.assessed_at), rul: a.rul_prediction!.predicted_rul_cycles }))}
              series={[{ key: "rul", label: "Predicted RUL" }]}
              unit="cycles"
              digits={0}
              domain={[0, "auto"]}
              references={[
                { y: 75, label: "Warning ≤ 75", color: "var(--status-warning)" },
                { y: 20, label: "Critical ≤ 20", color: "var(--status-critical)" },
              ]}
            />
          ) : (
            <TimeSeriesChart
              ariaLabel="Failure probability over time"
              data={ordered.filter((a) => a.failure_prediction).map((a) => ({ t: Date.parse(a.assessed_at), p: a.failure_prediction!.failure_probability * 100 }))}
              series={[{ key: "p", label: "Failure probability" }]}
              unit="%"
              digits={1}
              domain={[0, 100]}
              references={
                latest.failure_prediction
                  ? [{ y: latest.failure_prediction.decision_threshold * 100, label: "Decision threshold", color: "var(--status-serious)" }]
                  : []
              }
            />
          )}
        </Section>
        <LatestAssessment assessment={latest} />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Section
          title="What drove the latest prediction"
          description={engine ? "Feature attributions of the RUL model" : "Feature attributions of the failure classifier"}
        >
          <FactorExplanation
            kind={engine ? "rul" : "failure"}
            factors={engine ? latest.rul_prediction?.top_factors : latest.failure_prediction?.top_factors}
          />
        </Section>
        {!engine ? (
          <Section title="Operating state" description="Inputs furthest from normal operation (anomaly detector)">
            <DeviationExplanation deviations={latest.anomaly_event?.top_deviating_features} />
          </Section>
        ) : null}
      </div>

      <Section title="Operating history" description="Every health assessment, newest first">
        {history.isLoading ? (
          <LoadingRows />
        ) : history.isError ? (
          <ErrorState error={history.error} onRetry={() => history.refetch()} />
        ) : (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="pl-4">Assessed</TableHead>
                    <TableHead>Risk</TableHead>
                    {engine ? <TableHead className="text-right">Predicted RUL</TableHead> : <TableHead className="text-right">Failure probability</TableHead>}
                    {engine ? <TableHead className="text-right">Cycles observed</TableHead> : <TableHead className="text-right">Anomaly score</TableHead>}
                    <TableHead className="pr-4">Recommended action</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {history.data?.items.map((assessment) => (
                    <TableRow key={assessment.id}>
                      <TableCell className="pl-4 text-xs">
                        <Timestamp value={assessment.assessed_at} />
                      </TableCell>
                      <TableCell>
                        <RiskBadge risk={assessment.overall_risk_level} size="xs" />
                      </TableCell>
                      {engine ? (
                        <>
                          <TableCell className="tabular text-right">{formatNumber(assessment.rul_prediction?.predicted_rul_cycles, 0)}</TableCell>
                          <TableCell className="tabular text-right">{assessment.rul_prediction?.observed_cycles ?? "—"}</TableCell>
                        </>
                      ) : (
                        <>
                          <TableCell className="tabular text-right">{formatPercent(assessment.failure_prediction?.failure_probability)}</TableCell>
                          <TableCell className="tabular text-right">
                            {formatNumber(assessment.anomaly_event?.anomaly_score, 2)}
                            {assessment.anomaly_event?.is_anomaly ? <span className="ml-1 text-xs text-muted-foreground">(anomaly)</span> : null}
                          </TableCell>
                        </>
                      )}
                      <TableCell className="max-w-md pr-4 text-xs text-muted-foreground">
                        <span className="line-clamp-2">{assessment.recommended_action}</span>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            {history.data ? (
              <Pagination page={page} pages={history.data.pages} total={history.data.total} pageSize={15} onPage={setPage} fetching={history.isFetching} />
            ) : null}
          </>
        )}
      </Section>
    </div>
  );
}

function LatestAssessment({ assessment }: { assessment: HealthAssessment }) {
  const failure = assessment.failure_prediction;
  const anomaly = assessment.anomaly_event;
  const rul = assessment.rul_prediction;
  return (
    <Section
      title="Latest assessment"
      actions={<RiskBadge risk={assessment.overall_risk_level} />}
      contentClassName="space-y-4 p-4"
    >
      <dl className="grid grid-cols-2 gap-3 text-sm">
        <div>
          <dt className="text-xs text-muted-foreground">Assessed</dt>
          <dd>
            <Timestamp value={assessment.assessed_at} />
          </dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">Mode</dt>
          <dd>{humanize(assessment.mode)}</dd>
        </div>
        {failure ? (
          <>
            <div>
              <dt className="flex items-center gap-1 text-xs text-muted-foreground">
                Failure probability <InfoTip>Probability from the AI4I failure classifier. Above the decision threshold the model predicts a failure.</InfoTip>
              </dt>
              <dd className="tabular font-medium">{formatPercent(failure.failure_probability)}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Decision threshold</dt>
              <dd className="tabular">{formatPercent(failure.decision_threshold)}</dd>
            </div>
          </>
        ) : null}
        {anomaly ? (
          <div>
            <dt className="text-xs text-muted-foreground">Anomaly score</dt>
            <dd className="tabular">
              {formatNumber(anomaly.anomaly_score, 2)} <span className="text-xs text-muted-foreground">/ threshold {formatNumber(anomaly.anomaly_threshold, 2)}</span>
            </dd>
          </div>
        ) : null}
        {rul ? (
          <>
            <div>
              <dt className="flex items-center gap-1 text-xs text-muted-foreground">
                Predicted RUL <InfoTip>Remaining operating cycles before failure, from the C-MAPSS model. Predictions are capped at {rul.rul_upper_cap} cycles, the training target cap.</InfoTip>
              </dt>
              <dd className="tabular font-medium">{formatNumber(rul.predicted_rul_cycles, 0)} cycles</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Model</dt>
              <dd>{humanize(rul.model_family)}</dd>
            </div>
          </>
        ) : null}
      </dl>
      <div className="rounded-md border border-border bg-muted/30 p-3">
        <p className="text-xs font-medium text-muted-foreground">Recommended action</p>
        <p className="mt-1 text-sm">{assessment.recommended_action}</p>
      </div>
      <p className="text-xs leading-relaxed text-muted-foreground">{assessment.methodology_note}</p>
    </Section>
  );
}

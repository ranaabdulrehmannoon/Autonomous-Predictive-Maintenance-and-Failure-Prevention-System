"use client";

import { BarChart3, Clock, Wrench } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { CategoryBars, DailyStackedBars, SERIES_COLORS, TimeSeriesChart } from "@/components/charts";
import { PageHeader, Section, StatCard } from "@/components/layout";
import { ActiveModels } from "@/components/models";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { RISK_TONES, RiskBadge, SEVERITY_TONES } from "@/components/status";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useAnalytics, useRulAccuracy } from "@/lib/api/hooks";
import type { AnalyticsOverview } from "@/lib/api/types";
import { formatDateTime, formatHours, formatInteger, formatNumber, formatPercent, humanize } from "@/lib/format";

export default function AnalyticsPage() {
  const [days, setDays] = useState("30");
  const analytics = useAnalytics(Number(days));
  const data = analytics.data;

  return (
    <>
      <PageHeader
        title="Analytics"
        description="Trends over time, maintenance throughput and model performance, computed from stored assessments, predictions, events and tickets."
        actions={
          <>
            {data ? <span className="text-xs text-muted-foreground">Computed {formatDateTime(data.generated_at)}</span> : null}
            <Select value={days} onValueChange={setDays}>
              <SelectTrigger size="sm" className="w-36" aria-label="Period">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="7">Last 7 days</SelectItem>
                <SelectItem value="30">Last 30 days</SelectItem>
                <SelectItem value="90">Last 90 days</SelectItem>
              </SelectContent>
            </Select>
          </>
        }
      />
      {analytics.isLoading ? (
        <div className="grid gap-4 lg:grid-cols-2">
          <LoadingBlock />
          <LoadingBlock />
        </div>
      ) : analytics.isError || !data ? (
        <ErrorState error={analytics.error} onRetry={() => analytics.refetch()} />
      ) : (
        <AnalyticsContent data={data} />
      )}
    </>
  );
}

function AnalyticsContent({ data }: { data: AnalyticsOverview }) {
  const daily = data.daily;
  const totals = daily.reduce(
    (sum, day) => ({
      assessments: sum.assessments + Object.values(day.assessments).reduce((a, b) => a + b, 0),
      predictions: sum.predictions + day.failure_predictions,
      anomalies: sum.anomalies + day.anomalies,
      checks: sum.checks + day.anomaly_checks,
      opened: sum.opened + day.tickets_opened,
      resolved: sum.resolved + day.tickets_resolved,
    }),
    { assessments: 0, predictions: 0, anomalies: 0, checks: 0, opened: 0, resolved: 0 },
  );
  const risky = daily.reduce((sum, day) => sum + (day.assessments.high ?? 0) + (day.assessments.critical ?? 0), 0);
  const empty = totals.assessments === 0 && totals.opened === 0 && totals.checks === 0;
  const maintenance = data.maintenance;

  return (
    <>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatCard label="Assessments" icon={BarChart3} value={formatInteger(totals.assessments)} footer={totals.assessments ? `${formatPercent(risky / totals.assessments)} high or critical` : `Last ${data.days} days`} />
        <StatCard label="Failure predictions" value={formatInteger(totals.predictions)} />
        <StatCard label="Anomalies" value={formatInteger(totals.anomalies)} footer={totals.checks ? `${formatPercent(totals.anomalies / totals.checks)} of ${formatInteger(totals.checks)} checks` : "No checks"} />
        <StatCard label="Tickets opened / resolved" icon={Wrench} value={`${formatInteger(totals.opened)} / ${formatInteger(totals.resolved)}`} />
        <StatCard
          label="Time to resolve"
          icon={Clock}
          value={formatHours(maintenance.median_hours_to_resolve)}
          footer={maintenance.resolved_in_period ? `Median over ${formatInteger(maintenance.resolved_in_period)} tickets; mean ${formatHours(maintenance.mean_hours_to_resolve)}` : "No tickets resolved in the period"}
        />
      </div>

      {empty ? (
        <Section title="No activity in this period">
          <EmptyState icon={BarChart3} title="Nothing to analyse yet" description="Trends appear once machines are assessed and tickets are worked on. Stream data with the simulator to populate them." />
        </Section>
      ) : (
        <>
          <div className="grid gap-4 xl:grid-cols-2">
            <Section title="Failure risk trend" description="Health assessments per day by assessed risk" contentClassName="p-3">
              <DailyStackedBars
                ariaLabel="Assessments per day by risk level"
                data={daily.map((day) => ({ date: day.date, ...day.assessments }))}
                stacks={(["healthy", "warning", "high", "critical"] as const).map((level) => ({ key: level, label: RISK_TONES[level].label, color: RISK_TONES[level].color }))}
              />
            </Section>
            <Section title="Mean failure probability" description="Daily mean over all failure predictions" contentClassName="p-3">
              <TimeSeriesChart
                ariaLabel="Mean failure probability per day"
                data={daily.filter((day) => day.mean_failure_probability !== null).map((day) => ({ t: Date.parse(`${day.date}T12:00:00Z`), p: (day.mean_failure_probability ?? 0) * 100 }))}
                series={[{ key: "p", label: "Mean probability" }]}
                unit="%"
                domain={[0, 100]}
              />
            </Section>
            <Section title="Alerts per day" description="Machine events by severity" contentClassName="p-3">
              <DailyStackedBars
                ariaLabel="Events per day by severity"
                data={daily.map((day) => ({ date: day.date, ...day.events }))}
                stacks={(["info", "warning", "critical"] as const).map((severity) => ({ key: severity, label: SEVERITY_TONES[severity].label, color: SEVERITY_TONES[severity].color }))}
              />
            </Section>
            <Section title="Anomalies per day" description="Checks that flagged an unusual operating state" contentClassName="p-3">
              <DailyStackedBars
                ariaLabel="Anomalies per day"
                data={daily.map((day) => ({ date: day.date, anomalies: day.anomalies }))}
                stacks={[{ key: "anomalies", label: "Anomalies", color: SERIES_COLORS[0] }]}
              />
            </Section>
          </div>

          <div className="grid gap-4 xl:grid-cols-3">
            <Section title="Maintenance throughput" description="Tickets opened and resolved per day" className="xl:col-span-2" contentClassName="p-3">
              <TimeSeriesChart
                ariaLabel="Tickets opened and resolved per day"
                data={daily.map((day) => ({ t: Date.parse(`${day.date}T12:00:00Z`), opened: day.tickets_opened, resolved: day.tickets_resolved }))}
                series={[
                  { key: "opened", label: "Opened" },
                  { key: "resolved", label: "Resolved" },
                ]}
                digits={0}
                domain={[0, "auto"]}
              />
            </Section>
            <Section title="Maintenance statistics" contentClassName="space-y-4 p-4">
              <div>
                <p className="mb-2 text-xs font-medium text-muted-foreground">Open tickets by priority</p>
                <CategoryBars
                  ariaLabel="Open tickets by priority"
                  data={(["critical", "high", "medium", "low"] as const).map((key, index) => ({
                    key,
                    label: humanize(key),
                    value: maintenance.open_by_priority[key] ?? 0,
                    color: ["var(--status-critical)", "var(--status-serious)", "var(--chart-1)", "var(--status-neutral)"][index],
                  }))}
                />
              </div>
              <dl className="grid grid-cols-2 gap-2 text-sm">
                {Object.entries(maintenance.by_status).map(([status, count]) => (
                  <div key={status} className="flex items-center justify-between gap-2 rounded-md border border-border px-2 py-1">
                    <dt className="text-xs text-muted-foreground">{humanize(status)}</dt>
                    <dd className="tabular font-medium">{formatInteger(count)}</dd>
                  </div>
                ))}
              </dl>
              <p className="text-xs text-muted-foreground">
                Created in period by source:{" "}
                {Object.entries(maintenance.created_by_source).map(([source, count]) => `${humanize(source)} ${count}`).join(", ") || "none"}.
              </p>
            </Section>
          </div>

          <MachinePerformanceTable data={data} />
        </>
      )}

      <div className="grid gap-4 xl:grid-cols-2">
        <ActiveModels taskPrefix="ai4i" title="Prediction performance: failure model" />
        <div className="space-y-4">
          <LiveRulAccuracy />
          <ActiveModels taskPrefix="cmapss" title="Prediction performance: RUL models" />
        </div>
      </div>
    </>
  );
}

function MachinePerformanceTable({ data }: { data: AnalyticsOverview }) {
  return (
    <Section title="Machine performance" description={`Per machine over the last ${data.days} days, riskiest first`}>
      {!data.machines.length ? (
        <EmptyState icon={BarChart3} title="No machines" />
      ) : (
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="pl-4">Machine</TableHead>
                <TableHead>Current risk</TableHead>
                <TableHead className="text-right">Assessments</TableHead>
                <TableHead className="text-right">High / critical</TableHead>
                <TableHead className="text-right">Mean failure prob.</TableHead>
                <TableHead className="text-right">Peak failure prob.</TableHead>
                <TableHead className="text-right">Anomalies</TableHead>
                <TableHead className="pr-4 text-right">Open tickets</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.machines.map((machine) => (
                <TableRow key={machine.machine_id}>
                  <TableCell className="pl-4">
                    <Link href={`/machines/${machine.machine_id}`} className="block hover:underline">
                      <span className="font-mono text-xs">{machine.asset_tag}</span>
                    </Link>
                  </TableCell>
                  <TableCell>
                    <RiskBadge risk={machine.current_risk_level as never} size="xs" />
                  </TableCell>
                  <TableCell className="tabular text-right">{formatInteger(machine.assessments)}</TableCell>
                  <TableCell className="tabular text-right">
                    {formatInteger(machine.high_risk_assessments)} / {formatInteger(machine.critical_assessments)}
                  </TableCell>
                  <TableCell className="tabular text-right">{formatPercent(machine.mean_failure_probability)}</TableCell>
                  <TableCell className="tabular text-right">{formatPercent(machine.max_failure_probability)}</TableCell>
                  <TableCell className="tabular text-right">{formatInteger(machine.anomalies)}</TableCell>
                  <TableCell className="tabular pr-4 text-right">{formatInteger(machine.open_tickets)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </Section>
  );
}

function LiveRulAccuracy() {
  const accuracy = useRulAccuracy(undefined);
  const summary = accuracy.data?.summary;
  return (
    <Section title="RUL accuracy on replayed engines" description="Live estimates against the known true RUL">
      {accuracy.isLoading ? (
        <LoadingRows rows={2} />
      ) : accuracy.isError ? (
        <ErrorState error={accuracy.error} onRetry={() => accuracy.refetch()} />
      ) : !summary ? (
        <EmptyState icon={Clock} title="No ground truth yet" description="Replay a C-MAPSS engine with the simulator to measure live RUL accuracy." />
      ) : (
        <dl className="grid grid-cols-2 gap-3 p-4 sm:grid-cols-4">
          {[
            ["Estimates", formatInteger(Number(summary.count))],
            ["MAE", `${formatNumber(Number(summary.mae), 1)} cycles`],
            ["RMSE", `${formatNumber(Number(summary.rmse), 1)} cycles`],
            ["Mean error", `${formatNumber(Number(summary.mean_error), 1)} cycles`],
          ].map(([label, value]) => (
            <div key={label}>
              <dt className="text-xs text-muted-foreground">{label}</dt>
              <dd className="tabular text-sm font-medium">{value}</dd>
            </div>
          ))}
        </dl>
      )}
    </Section>
  );
}

"use client";

import { Activity, BellRing, Cpu, Radar } from "lucide-react";
import { useMemo, useState } from "react";

import { TimeSeriesChart } from "@/components/charts";
import { DeviationExplanation } from "@/components/explanations";
import { ALL, MachineSelect, PeriodSelect, periodStart } from "@/components/filters";
import { PageHeader, Pagination, Section, StatCard, Timestamp } from "@/components/layout";
import { MachineLink, useMachineLookup } from "@/components/models";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { SeverityBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useAnomalyHistory, useDashboardSummary, useEvents } from "@/lib/api/hooks";
import type { AnomalyEvent, EventType } from "@/lib/api/types";
import { formatDateTime, formatInteger, formatNumber, humanize } from "@/lib/format";
import { useLiveEvents } from "@/lib/live";

const EVENT_TYPES: EventType[] = [
  "anomaly_detected",
  "anomaly_cleared",
  "health_changed",
  "risk_threshold_crossed",
  "risk_cleared",
  "critical_failure_predicted",
  "sensor_limit_exceeded",
  "sensor_limit_cleared",
];

export default function AnomaliesPage() {
  const lookup = useMachineLookup();
  const snapshotMachines = [...lookup.values()].filter((m) => m.machine_type.monitoring_profile === "ai4i_snapshot");
  const [machine, setMachine] = useState(ALL);
  const [period, setPeriod] = useState("7d");
  const from = useMemo(() => periodStart(period), [period]);
  const [selected, setSelected] = useState<AnomalyEvent | null>(null);
  const [page, setPage] = useState(1);
  const machineId = machine === ALL ? undefined : machine;

  const summary = useDashboardSummary().data;
  const checks = useAnomalyHistory({ machine_id: machineId, created_from: from, page_size: 1 }).data?.total;
  const detections = useAnomalyHistory({ machine_id: machineId, created_from: from, is_anomaly: true, page, page_size: 15 });
  const recentDetections = useAnomalyHistory({ machine_id: machineId, created_from: from, is_anomaly: true, page_size: 100 });
  const affected = useMemo(() => {
    const latest = new Map<number, AnomalyEvent>();
    for (const item of recentDetections.data?.items ?? []) if (!latest.has(item.machine_id)) latest.set(item.machine_id, item);
    return [...latest.values()];
  }, [recentDetections.data]);

  return (
    <>
      <PageHeader
        title="Anomaly monitoring"
        description="Operating states the Isolation Forest finds unusual compared with normal operation. An anomaly is a warning sign, not a predicted failure."
        actions={
          <>
            <MachineSelect value={machine} onChange={(value) => { setMachine(value); setPage(1); }} machines={snapshotMachines} />
            <PeriodSelect value={period} onChange={(value) => { setPeriod(value); setPage(1); }} />
          </>
        }
      />

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Active now" icon={Radar} accent={summary?.active_anomalies ? "var(--status-warning)" : undefined} value={formatInteger(summary?.active_anomalies)} loading={!summary} footer="Machines whose last check flagged" />
        <StatCard label="Anomalies detected" icon={BellRing} value={formatInteger(detections.data?.total)} loading={detections.isLoading} footer="In the selected period" />
        <StatCard label="Checks run" icon={Activity} value={formatInteger(checks)} loading={checks === undefined} footer={checks && detections.data ? `${formatNumber((detections.data.total / checks) * 100, 1)}% flagged` : undefined} />
        <StatCard label="Machines affected" icon={Cpu} value={formatInteger(affected.length)} loading={recentDetections.isLoading} footer="Among the latest 100 detections" />
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <ScoreTrend machineId={machineId === undefined ? undefined : Number(machineId)} from={from} name={machineId ? lookup.get(Number(machineId))?.asset_tag : undefined} />
        <Section title="Affected machines" description="Latest detection per machine">
          {recentDetections.isLoading ? (
            <LoadingRows rows={4} />
          ) : !affected.length ? (
            <EmptyState icon={Radar} title="No anomalies in this period" />
          ) : (
            <ul className="divide-y divide-border">
              {affected.map((item) => (
                <li key={item.machine_id} className="flex items-center justify-between gap-3 px-4 py-2.5">
                  <MachineLink id={item.machine_id} lookup={lookup} />
                  <span className="tabular text-xs">score {formatNumber(item.anomaly_score, 2)}</span>
                  <Timestamp value={item.created_at} className="text-xs text-muted-foreground" />
                </li>
              ))}
            </ul>
          )}
        </Section>
      </div>

      <Section title="Detected anomalies" description="Select a row to see which inputs were unusual">
        {detections.isLoading ? (
          <LoadingRows rows={6} />
        ) : detections.isError ? (
          <ErrorState error={detections.error} onRetry={() => detections.refetch()} />
        ) : !detections.data?.items.length ? (
          <EmptyState icon={Radar} title="No anomalies detected in this view" />
        ) : (
          <>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Time</TableHead>
                  <TableHead>Machine</TableHead>
                  <TableHead className="text-right">Score</TableHead>
                  <TableHead className="hidden text-right sm:table-cell">Threshold</TableHead>
                  <TableHead className="hidden md:table-cell">Most unusual input</TableHead>
                  <TableHead className="pr-4 text-right">
                    <span className="sr-only">Details</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {detections.data.items.map((item) => {
                  const top = (item.top_deviating_features as Array<{ description?: string }>)[0];
                  return (
                    <TableRow key={item.id}>
                      <TableCell className="pl-4 text-xs">
                        <Timestamp value={item.created_at} />
                      </TableCell>
                      <TableCell>
                        <MachineLink id={item.machine_id} lookup={lookup} />
                      </TableCell>
                      <TableCell className="tabular text-right font-medium">{formatNumber(item.anomaly_score, 3)}</TableCell>
                      <TableCell className="tabular hidden text-right text-muted-foreground sm:table-cell">{formatNumber(item.anomaly_threshold, 3)}</TableCell>
                      <TableCell className="hidden max-w-xs truncate text-xs text-muted-foreground md:table-cell">{top?.description ?? "—"}</TableCell>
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
            <Pagination page={page} pages={detections.data.pages} total={detections.data.total} pageSize={15} onPage={setPage} fetching={detections.isFetching} />
          </>
        )}
      </Section>

      <div className="grid gap-4 xl:grid-cols-2">
        <LiveFeed />
        <EventHistory machineId={machineId} from={from} lookupMachine={(id) => lookup.get(id)?.asset_tag} />
      </div>

      <Sheet open={selected !== null} onOpenChange={(open) => !open && setSelected(null)}>
        <SheetContent className="w-full overflow-y-auto sm:max-w-xl">
          {selected ? (
            <>
              <SheetHeader>
                <SheetTitle>Anomaly #{selected.id}</SheetTitle>
                <SheetDescription>
                  {lookup.get(selected.machine_id)?.asset_tag ?? `Machine ${selected.machine_id}`} · {formatDateTime(selected.created_at)} · score{" "}
                  {formatNumber(selected.anomaly_score, 3)} (threshold {formatNumber(selected.anomaly_threshold, 3)})
                </SheetDescription>
              </SheetHeader>
              <div className="px-4 pb-6">
                <Section title="Unusual inputs">
                  <DeviationExplanation deviations={selected.top_deviating_features} />
                </Section>
              </div>
            </>
          ) : null}
        </SheetContent>
      </Sheet>
    </>
  );
}

function ScoreTrend({ machineId, from, name }: { machineId: number | undefined; from: string | undefined; name?: string }) {
  const scores = useAnomalyHistory({ machine_id: machineId, created_from: from, page_size: 100, sort: "-created_at" });
  if (machineId === undefined) {
    return (
      <Section title="Anomaly score" description="Choose a machine to see its anomaly score over time" className="xl:col-span-2">
        <EmptyState icon={Activity} title="Select a machine" description="Scores of different machines are not comparable on one line, so the chart shows one machine at a time." />
      </Section>
    );
  }
  const items = [...(scores.data?.items ?? [])].reverse();
  return (
    <Section title="Anomaly score over time" description={name ? `${name}, latest 100 checks` : undefined} className="xl:col-span-2" contentClassName="p-3">
      {scores.isLoading ? (
        <LoadingBlock className="h-56" />
      ) : scores.isError ? (
        <ErrorState error={scores.error} onRetry={() => scores.refetch()} />
      ) : !items.length ? (
        <EmptyState icon={Activity} title="No anomaly checks for this machine in the period" />
      ) : (
        <TimeSeriesChart
          ariaLabel="Anomaly score over time"
          data={items.map((item) => ({ t: Date.parse(item.created_at), score: item.anomaly_score }))}
          series={[{ key: "score", label: "Anomaly score" }]}
          digits={2}
          domain={[0, 1]}
          references={[{ y: items[items.length - 1].anomaly_threshold, label: "Threshold", color: "var(--status-warning)" }]}
        />
      )}
    </Section>
  );
}

function LiveFeed() {
  const events = useLiveEvents();
  return (
    <Section title="Live events" description="Arriving on the WebSocket since this page opened">
      {!events.length ? (
        <EmptyState icon={BellRing} title="Waiting for events" description="Events appear here the moment a machine's condition changes." />
      ) : (
        <ul className="max-h-96 divide-y divide-border overflow-y-auto" aria-live="polite">
          {events.map((event) => (
            <li key={event.id} className="space-y-1 px-4 py-2.5">
              <div className="flex items-center justify-between gap-2">
                <SeverityBadge severity={event.severity} />
                <Timestamp value={event.created_at} className="text-xs text-muted-foreground" />
              </div>
              <p className="text-sm font-medium">{event.title}</p>
              <p className="text-xs text-muted-foreground">{event.message}</p>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

function EventHistory({ machineId, from, lookupMachine }: { machineId: string | undefined; from: string | undefined; lookupMachine: (id: number) => string | undefined }) {
  const [type, setType] = useState("anomaly_detected");
  const [severity, setSeverity] = useState(ALL);
  const [page, setPage] = useState(1);
  const events = useEvents({
    machine_id: machineId,
    created_from: from,
    event_type: type === ALL ? undefined : type,
    severity: severity === ALL ? undefined : severity,
    page,
    page_size: 10,
  });
  return (
    <Section
      title="Event history"
      actions={
        <>
          <Select value={type} onValueChange={(value) => { setType(value); setPage(1); }}>
            <SelectTrigger size="sm" className="w-48" aria-label="Event type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>All event types</SelectItem>
              {EVENT_TYPES.map((item) => (
                <SelectItem key={item} value={item}>
                  {humanize(item)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Select value={severity} onValueChange={(value) => { setSeverity(value); setPage(1); }}>
            <SelectTrigger size="sm" className="w-32" aria-label="Severity">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>Any severity</SelectItem>
              <SelectItem value="critical">Critical</SelectItem>
              <SelectItem value="warning">Warning</SelectItem>
              <SelectItem value="info">Info</SelectItem>
            </SelectContent>
          </Select>
        </>
      }
    >
      {events.isLoading ? (
        <LoadingRows rows={5} />
      ) : events.isError ? (
        <ErrorState error={events.error} onRetry={() => events.refetch()} />
      ) : !events.data?.items.length ? (
        <EmptyState icon={BellRing} title="No events match" />
      ) : (
        <>
          <ul className="divide-y divide-border">
            {events.data.items.map((event) => (
              <li key={event.id} className="space-y-1 px-4 py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="flex items-center gap-2">
                    <SeverityBadge severity={event.severity} />
                    <span className="font-mono text-xs text-muted-foreground">{lookupMachine(event.machine.id) ?? event.machine.asset_tag}</span>
                  </span>
                  <Timestamp value={event.created_at} className="text-xs text-muted-foreground" />
                </div>
                <p className="text-sm font-medium">{event.title}</p>
                <p className="text-xs text-muted-foreground">{event.message}</p>
              </li>
            ))}
          </ul>
          <Pagination page={page} pages={events.data.pages} total={events.data.total} pageSize={10} onPage={setPage} fetching={events.isFetching} />
        </>
      )}
    </Section>
  );
}

"use client";

import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  HeartPulse,
  Radar,
  Wrench,
} from "lucide-react";
import Link from "next/link";

import { CategoryBars } from "@/components/charts";
import { PageHeader, Section, StatCard, Timestamp } from "@/components/layout";
import { SimulatorHint } from "@/components/simulator-hint";
import { EmptyState, ErrorState, LoadingRows } from "@/components/states";
import { PriorityBadge, RiskBadge, RISK_TONES, SeverityBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { useDashboardSummary, useEvents, useMachines, useTickets } from "@/lib/api/hooks";
import { formatInteger, formatNumber } from "@/lib/format";

export default function OverviewPage() {
  const summary = useDashboardSummary();
  const data = summary.data;

  if (summary.isError) {
    return (
      <>
        <PageHeader title="Overview" />
        <ErrorState error={summary.error} onRetry={() => summary.refetch()} />
      </>
    );
  }

  const empty = data && data.machines.total === 0 && data.machines.inactive === 0;
  const risk = data?.machines.by_risk;

  return (
    <>
      <PageHeader
        title="Overview"
        description="Fleet health, open risks and maintenance workload. Figures update live as readings and assessments arrive."
        actions={
          data ? (
            <span className="text-xs text-muted-foreground">
              Last assessment <Timestamp value={data.latest_assessment_at} />
            </span>
          ) : null
        }
      />

      {empty ? (
        <Section title="No machines yet">
          <EmptyState
            icon={Cpu}
            title="Nothing is being monitored"
            description="Register a machine on the Machines page, or stream simulated machines into the system. All figures on this page come from stored readings and model predictions, so they stay empty until data arrives."
            action={
              <div className="flex w-full flex-col items-center gap-4">
                <SimulatorHint />
                <Button asChild variant="outline" size="sm">
                  <Link href="/machines">Go to machines</Link>
                </Button>
              </div>
            }
          />
        </Section>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-7">
            <StatCard
              label="Machines"
              icon={Cpu}
              loading={!data}
              value={formatInteger(data?.machines.total)}
              footer={data ? `${formatInteger(data.machines.unassessed)} not assessed yet` : undefined}
            />
            <StatCard label="Healthy" icon={CheckCircle2} accent={RISK_TONES.healthy.color} loading={!data} value={formatInteger(risk?.healthy)} />
            <StatCard label="Warning" icon={AlertTriangle} accent={RISK_TONES.warning.color} loading={!data} value={formatInteger(risk?.warning)} />
            <StatCard
              label="Critical"
              icon={AlertOctagon}
              accent={RISK_TONES.critical.color}
              loading={!data}
              value={formatInteger(risk?.critical)}
              footer={risk ? `${formatInteger(risk.high)} more at high risk` : undefined}
            />
            <StatCard
              label="Fleet health"
              icon={HeartPulse}
              loading={!data}
              value={data?.health_index === null || data?.health_index === undefined ? "—" : `${formatNumber(data.health_index, 0)}/100`}
              hint={data?.health_index_formula}
              footer={data?.health_index === null ? "No assessments yet" : "Derived from risk tiers"}
            />
            <StatCard
              label="Active anomalies"
              icon={Radar}
              accent={data?.active_anomalies ? "var(--status-warning)" : undefined}
              loading={!data}
              value={formatInteger(data?.active_anomalies)}
              footer="Machines in an unusual operating state"
            />
            <StatCard
              label="Pending tickets"
              icon={Wrench}
              loading={!data}
              value={formatInteger(data?.tickets.pending)}
              footer={data ? `${formatInteger(data.tickets.overdue)} overdue · ${formatInteger(data.tickets.unassigned)} unassigned` : undefined}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-5">
            <Section title="Risk distribution" description="Active machines by their latest assessed risk level" className="lg:col-span-2" contentClassName="p-4">
              {data ? (
                <CategoryBars
                  ariaLabel="Machines by risk level"
                  data={(["healthy", "warning", "high", "critical", "unassessed"] as const).map((level) => ({
                    key: level,
                    label: RISK_TONES[level].label,
                    value: level === "unassessed" ? data.machines.unassessed : (data.machines.by_risk[level] ?? 0),
                    color: RISK_TONES[level].color,
                  }))}
                />
              ) : (
                <LoadingRows rows={4} />
              )}
            </Section>
            <RecentAlerts />
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <AttentionMachines />
            <PendingTickets />
          </div>
        </>
      )}
    </>
  );
}

function RecentAlerts() {
  const events = useEvents({ page_size: 8 });
  return (
    <Section
      title="Recent alerts"
      description="Health changes, anomalies, threshold crossings and sensor limits"
      className="lg:col-span-3"
      actions={
        <Button asChild variant="ghost" size="xs">
          <Link href="/anomalies">All events</Link>
        </Button>
      }
    >
      {events.isLoading ? (
        <LoadingRows rows={5} />
      ) : events.isError ? (
        <ErrorState error={events.error} onRetry={() => events.refetch()} />
      ) : !events.data?.items.length ? (
        <EmptyState icon={CheckCircle2} title="No alerts" description="Events appear here when a machine's condition changes." />
      ) : (
        <ul className="divide-y divide-border">
          {events.data.items.map((event) => (
            <li key={event.id} className="flex items-start gap-3 px-4 py-2.5">
              <SeverityBadge severity={event.severity} className="mt-0.5" />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium">{event.title}</p>
                <p className="line-clamp-1 text-xs text-muted-foreground">{event.message}</p>
              </div>
              <Timestamp value={event.created_at} className="shrink-0 text-xs text-muted-foreground" />
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

function AttentionMachines() {
  const critical = useMachines({ risk_level: "critical", page_size: 5, sort: "-last_assessed_at" });
  const high = useMachines({ risk_level: "high", page_size: 5, sort: "-last_assessed_at" });
  const items = [...(critical.data?.items ?? []), ...(high.data?.items ?? [])].slice(0, 6);
  return (
    <Section title="Machines needing attention" description="Critical and high-risk machines, most recently assessed first">
      {critical.isLoading || high.isLoading ? (
        <LoadingRows rows={4} />
      ) : critical.isError ? (
        <ErrorState error={critical.error} onRetry={() => critical.refetch()} />
      ) : items.length === 0 ? (
        <EmptyState icon={CheckCircle2} title="No machine is at high or critical risk" />
      ) : (
        <ul className="divide-y divide-border">
          {items.map((machine) => (
            <li key={machine.id}>
              <Link href={`/machines/${machine.id}`} className="flex items-center gap-3 px-4 py-2.5 hover:bg-muted/40 focus-visible:bg-muted/40 focus-visible:outline-none">
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium">{machine.name}</p>
                  <p className="truncate font-mono text-xs text-muted-foreground">{machine.asset_tag}</p>
                </div>
                <RiskBadge risk={machine.current_risk_level} />
                <Timestamp value={machine.last_assessed_at} className="hidden w-24 text-right text-xs text-muted-foreground sm:block" />
              </Link>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

function PendingTickets() {
  const tickets = useTickets({ active: true, sort: "-priority", page_size: 6 });
  return (
    <Section
      title="Pending maintenance"
      description="Open work, highest priority first"
      actions={
        <Button asChild variant="ghost" size="xs">
          <Link href="/maintenance">All tickets</Link>
        </Button>
      }
    >
      {tickets.isLoading ? (
        <LoadingRows rows={4} />
      ) : tickets.isError ? (
        <ErrorState error={tickets.error} onRetry={() => tickets.refetch()} />
      ) : !tickets.data?.items.length ? (
        <EmptyState icon={Wrench} title="No open tickets" />
      ) : (
        <ul className="divide-y divide-border">
          {tickets.data.items.map((ticket) => (
            <li key={ticket.id}>
              <Link href={`/maintenance/${ticket.id}`} className="flex items-center gap-3 px-4 py-2.5 hover:bg-muted/40 focus-visible:bg-muted/40 focus-visible:outline-none">
                <PriorityBadge priority={ticket.priority} />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium">{ticket.title}</p>
                  <p className="truncate text-xs text-muted-foreground">
                    {ticket.machine.asset_tag} · {ticket.assigned_to ? ticket.assigned_to.full_name : "Unassigned"}
                    {ticket.is_overdue ? " · Overdue" : ""}
                  </p>
                </div>
                <Timestamp value={ticket.created_at} className="hidden text-xs text-muted-foreground sm:block" />
              </Link>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

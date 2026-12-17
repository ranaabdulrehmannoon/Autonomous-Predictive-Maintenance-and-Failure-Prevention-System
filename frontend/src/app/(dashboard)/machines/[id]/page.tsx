"use client";

import { ArrowLeft, Pencil, Power, PowerOff, Wrench } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { toast } from "sonner";

import { ConfirmAction } from "@/components/confirm";
import { HealthPanel } from "@/components/machines/health-panel";
import { EditMachineDialog } from "@/components/machines/machine-form";
import { SensorCharts } from "@/components/machines/sensor-charts";
import { PageHeader, Pagination, Section, SourceTag, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { PriorityBadge, RiskBadge, TicketStatusBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, errorMessage } from "@/lib/api/client";
import { useMachine, useSetMachineActive, useTickets } from "@/lib/api/hooks";
import type { MachineDetail, Page, SensorReading } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatDate, formatInteger, formatSensor, sensorLabel } from "@/lib/format";
import { useLatestReadings } from "@/lib/live";
import { useQuery } from "@tanstack/react-query";

export default function MachineDetailPage() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const machine = useMachine(Number.isFinite(id) ? id : undefined);

  if (!Number.isFinite(id)) return <ErrorState error={new Error("This machine address is not valid.")} />;
  if (machine.isLoading) return <LoadingBlock className="h-40" />;
  if (machine.isError || !machine.data) {
    return (
      <>
        <BackLink />
        <ErrorState error={machine.error} title="Could not load this machine" onRetry={() => machine.refetch()} />
      </>
    );
  }
  return <MachineView machine={machine.data} />;
}

function BackLink() {
  return (
    <Button asChild variant="ghost" size="sm" className="-ml-2 w-fit">
      <Link href="/machines">
        <ArrowLeft aria-hidden /> Machines
      </Link>
    </Button>
  );
}

function MachineView({ machine }: { machine: MachineDetail }) {
  const { hasRole } = useAuth();
  const setActive = useSetMachineActive(machine.id);
  const live = useLatestReadings().get(machine.id);
  const risk = live?.risk_level ?? machine.current_risk_level;
  const engine = machine.machine_type.monitoring_profile === "cmapss_engine";

  async function toggleActive() {
    try {
      await setActive.mutateAsync(!machine.is_active);
      toast.success(machine.is_active ? `${machine.asset_tag} deactivated` : `${machine.asset_tag} reactivated`);
    } catch (error) {
      toast.error("The change failed", { description: errorMessage(error) });
      throw error;
    }
  }

  return (
    <>
      <BackLink />
      <PageHeader
        title={machine.name}
        description={
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="font-mono">{machine.asset_tag}</span>
            <span>{machine.machine_type.name}</span>
            {machine.location ? <span>{machine.location}</span> : null}
          </span>
        }
        actions={
          <>
            <RiskBadge risk={risk} />
            {!machine.is_active ? <span className="text-xs text-muted-foreground">Deactivated</span> : null}
            {hasRole("engineer") ? (
              <EditMachineDialog
                machine={machine}
                trigger={
                  <Button variant="outline" size="sm">
                    <Pencil aria-hidden /> Edit
                  </Button>
                }
              />
            ) : null}
            {hasRole("admin") ? (
              <ConfirmAction
                trigger={
                  <Button variant={machine.is_active ? "destructive" : "outline"} size="sm">
                    {machine.is_active ? <PowerOff aria-hidden /> : <Power aria-hidden />}
                    {machine.is_active ? "Deactivate" : "Reactivate"}
                  </Button>
                }
                title={machine.is_active ? `Deactivate ${machine.asset_tag}?` : `Reactivate ${machine.asset_tag}?`}
                description={
                  machine.is_active
                    ? "The machine will stop accepting readings and predictions. Its history is kept and it can be reactivated later."
                    : "The machine will accept readings and predictions again."
                }
                confirmLabel={machine.is_active ? "Deactivate" : "Reactivate"}
                destructive={machine.is_active}
                onConfirm={toggleActive}
              />
            ) : null}
          </>
        }
      />

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-7">
        <Fact label="Latest risk" value={<RiskBadge risk={risk} size="xs" />} />
        <Fact label="Criticality" value={<span className="capitalize">{machine.criticality}</span>} />
        <Fact label="Last assessed" value={<Timestamp value={live?.inference ? live.recorded_at : machine.last_assessed_at} />} />
        <Fact label="Latest reading" value={<Timestamp value={live?.recorded_at ?? machine.latest_reading_at} />} />
        <Fact label="Stored readings" value={<span className="tabular">{formatInteger(machine.sensor_readings + 0)}</span>} />
        <Fact label="Open tickets" value={<span className="tabular">{formatInteger(machine.open_tickets)}</span>} />
        <Fact label="Installed" value={formatDate(machine.installed_at)} />
      </div>

      <Tabs defaultValue="sensors" className="gap-4">
        <TabsList className="max-w-full overflow-x-auto">
          <TabsTrigger value="sensors">Live sensors</TabsTrigger>
          <TabsTrigger value="health">Health and predictions</TabsTrigger>
          <TabsTrigger value="readings">Readings</TabsTrigger>
          <TabsTrigger value="tickets">Maintenance</TabsTrigger>
        </TabsList>
        <TabsContent value="sensors">
          <SensorCharts machine={machine} />
        </TabsContent>
        <TabsContent value="health">
          <HealthPanel machine={machine} engine={engine} />
        </TabsContent>
        <TabsContent value="readings">
          <ReadingsTable machineId={machine.id} engine={engine} />
        </TabsContent>
        <TabsContent value="tickets">
          <MachineTickets machineId={machine.id} />
        </TabsContent>
      </Tabs>
    </>
  );
}

function Fact({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <Card className="gap-1 px-3 py-3">
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="text-sm font-medium">{value}</span>
    </Card>
  );
}

const SNAPSHOT_COLUMNS = ["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min", "vibration_mm_s", "pressure_bar"];

function ReadingsTable({ machineId, engine }: { machineId: number; engine: boolean }) {
  const [page, setPage] = useState(1);
  const pageSize = 25;
  const readings = useQuery({
    queryKey: ["readings", "list", machineId, page],
    queryFn: ({ signal }) =>
      api<Page<SensorReading>>(`/machines/${machineId}/sensor-readings`, { query: { page, page_size: pageSize, sort: "-recorded_at" }, signal }),
  });
  const columns = engine ? ["op_setting_1", "sensor_2", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"] : SNAPSHOT_COLUMNS;
  return (
    <Section title="Stored readings" description="Newest first. Every reading keeps its source label.">
      {readings.isLoading ? (
        <LoadingRows />
      ) : readings.isError ? (
        <ErrorState error={readings.error} onRetry={() => readings.refetch()} />
      ) : !readings.data?.items.length ? (
        <EmptyState icon={Wrench} title="No stored readings" />
      ) : (
        <>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Recorded</TableHead>
                  {engine ? <TableHead>Cycle</TableHead> : null}
                  {columns.map((column) => (
                    <TableHead key={column} className="text-right whitespace-nowrap">
                      {engine ? column.replace("_", " ") : sensorLabel(column)}
                    </TableHead>
                  ))}
                  <TableHead className="pr-4">Source</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {readings.data.items.map((reading) => (
                  <TableRow key={reading.id}>
                    <TableCell className="pl-4 text-xs">
                      <Timestamp value={reading.recorded_at} />
                    </TableCell>
                    {engine ? <TableCell className="tabular">{reading.cycle}</TableCell> : null}
                    {columns.map((column) => (
                      <TableCell key={column} className="tabular text-right text-xs whitespace-nowrap">
                        {engine ? (typeof reading.values[column] === "number" ? Number(reading.values[column]).toFixed(2) : "—") : formatSensor(column, reading.values[column])}
                      </TableCell>
                    ))}
                    <TableCell className="pr-4">
                      <SourceTag source={reading.source} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <Pagination page={page} pages={readings.data.pages} total={readings.data.total} pageSize={pageSize} onPage={setPage} fetching={readings.isFetching} />
        </>
      )}
    </Section>
  );
}

function MachineTickets({ machineId }: { machineId: number }) {
  const tickets = useTickets({ machine_id: machineId, page_size: 50 });
  return (
    <Section title="Maintenance history" description="Every ticket for this machine, newest first">
      {tickets.isLoading ? (
        <LoadingRows />
      ) : tickets.isError ? (
        <ErrorState error={tickets.error} onRetry={() => tickets.refetch()} />
      ) : !tickets.data?.items.length ? (
        <EmptyState icon={Wrench} title="No maintenance tickets for this machine" />
      ) : (
        <ul className="divide-y divide-border">
          {tickets.data.items.map((ticket) => (
            <li key={ticket.id}>
              <Link href={`/maintenance/${ticket.id}`} className="flex flex-wrap items-center gap-3 px-4 py-2.5 hover:bg-muted/40 focus-visible:bg-muted/40 focus-visible:outline-none">
                <span className="tabular w-12 text-xs text-muted-foreground">#{ticket.id}</span>
                <span className="min-w-0 flex-1 truncate text-sm font-medium">{ticket.title}</span>
                <PriorityBadge priority={ticket.priority} />
                <TicketStatusBadge status={ticket.status} />
                <Timestamp value={ticket.created_at} className="text-xs text-muted-foreground" />
              </Link>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

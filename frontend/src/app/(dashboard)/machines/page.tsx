"use client";

import { Cpu, Plus, Search } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { RegisterMachineDialog } from "@/components/machines/machine-form";
import { PageHeader, Pagination, Section, Timestamp } from "@/components/layout";
import { SimulatorHint } from "@/components/simulator-hint";
import { EmptyState, ErrorState, LoadingRows } from "@/components/states";
import { RiskBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useMachines } from "@/lib/api/hooks";
import type { LiveReading, Machine } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatSensor } from "@/lib/format";
import { useDebounced } from "@/lib/hooks";
import { useLatestReadings } from "@/lib/live";

const ALL = "all";
const PAGE_SIZE = 20;

export default function MachinesPage() {
  const { hasRole } = useAuth();
  const [search, setSearch] = useState("");
  const [profile, setProfile] = useState(ALL);
  const [risk, setRisk] = useState(ALL);
  const [active, setActive] = useState("true");
  const [sort, setSort] = useState("asset_tag");
  const [page, setPage] = useState(1);
  const debouncedSearch = useDebounced(search);

  const machines = useMachines({
    search: debouncedSearch,
    monitoring_profile: profile === ALL ? undefined : profile,
    risk_level: risk === ALL ? undefined : risk,
    is_active: active === ALL ? undefined : active,
    sort,
    page,
    page_size: PAGE_SIZE,
  });
  const latest = useLatestReadings();
  const filtered = Boolean(debouncedSearch) || profile !== ALL || risk !== ALL || active !== "true";

  function change<T>(setter: (value: T) => void) {
    return (value: T) => {
      setter(value);
      setPage(1);
    };
  }

  return (
    <>
      <PageHeader
        title="Machines"
        description="Every monitored asset with its latest assessed risk. Open a machine for live sensor charts and its history."
        actions={
          hasRole("engineer") ? (
            <RegisterMachineDialog
              trigger={
                <Button>
                  <Plus aria-hidden /> Register machine
                </Button>
              }
            />
          ) : null
        }
      />

      <Section
        title="Fleet"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search aria-hidden className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
              <Input
                type="search"
                value={search}
                onChange={(event) => change(setSearch)(event.target.value)}
                placeholder="Search tag, name, location"
                aria-label="Search machines"
                className="h-8 w-56 pl-8"
              />
            </div>
            <Select value={profile} onValueChange={change(setProfile)}>
              <SelectTrigger size="sm" aria-label="Machine kind" className="w-40">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>All kinds</SelectItem>
                <SelectItem value="ai4i_snapshot">CNC machines</SelectItem>
                <SelectItem value="cmapss_engine">Turbofan engines</SelectItem>
              </SelectContent>
            </Select>
            <Select value={risk} onValueChange={change(setRisk)}>
              <SelectTrigger size="sm" aria-label="Risk level" className="w-36">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL}>Any risk</SelectItem>
                <SelectItem value="healthy">Healthy</SelectItem>
                <SelectItem value="warning">Warning</SelectItem>
                <SelectItem value="high">High risk</SelectItem>
                <SelectItem value="critical">Critical</SelectItem>
              </SelectContent>
            </Select>
            <Select value={active} onValueChange={change(setActive)}>
              <SelectTrigger size="sm" aria-label="Status" className="w-32">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="true">Active</SelectItem>
                <SelectItem value="false">Deactivated</SelectItem>
                <SelectItem value={ALL}>All</SelectItem>
              </SelectContent>
            </Select>
            <Select value={sort} onValueChange={change(setSort)}>
              <SelectTrigger size="sm" aria-label="Sort by" className="w-44">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="asset_tag">Asset tag</SelectItem>
                <SelectItem value="name">Name</SelectItem>
                <SelectItem value="-last_assessed_at">Recently assessed</SelectItem>
                <SelectItem value="-created_at">Recently registered</SelectItem>
              </SelectContent>
            </Select>
          </div>
        }
      >
        {machines.isLoading ? (
          <LoadingRows rows={8} />
        ) : machines.isError ? (
          <ErrorState error={machines.error} onRetry={() => machines.refetch()} />
        ) : !machines.data?.items.length ? (
          filtered ? (
            <EmptyState icon={Search} title="No machines match these filters" />
          ) : (
            <EmptyState
              icon={Cpu}
              title="No machines registered"
              description="Register a machine, or stream simulated machines into the system."
              action={<SimulatorHint />}
            />
          )
        ) : (
          <>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Machine</TableHead>
                  <TableHead className="hidden md:table-cell">Type</TableHead>
                  <TableHead className="hidden lg:table-cell">Location</TableHead>
                  <TableHead>Risk</TableHead>
                  <TableHead className="hidden xl:table-cell">Latest live reading</TableHead>
                  <TableHead className="hidden sm:table-cell pr-4 text-right">Last assessed</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {machines.data.items.map((machine) => (
                  <MachineRow key={machine.id} machine={machine} live={latest.get(machine.id)} />
                ))}
              </TableBody>
            </Table>
            <Pagination
              page={machines.data.page}
              pages={machines.data.pages}
              total={machines.data.total}
              pageSize={PAGE_SIZE}
              onPage={setPage}
              fetching={machines.isFetching}
            />
          </>
        )}
      </Section>
    </>
  );
}

function liveSummary(machine: Machine, reading: LiveReading | undefined): string {
  if (!reading) return "—";
  if (machine.machine_type.monitoring_profile === "cmapss_engine") {
    return reading.cycle !== null ? `Cycle ${reading.cycle}` : "—";
  }
  const parts = [formatSensor("process_temperature_k", reading.values.process_temperature_k)];
  if (reading.values.vibration_mm_s !== undefined) parts.push(formatSensor("vibration_mm_s", reading.values.vibration_mm_s));
  return parts.join(" · ");
}

function MachineRow({ machine, live }: { machine: Machine; live: LiveReading | undefined }) {
  const risk = live?.risk_level ?? machine.current_risk_level;
  return (
    <TableRow className={machine.is_active ? "" : "opacity-60"}>
      <TableCell className="pl-4">
        <Link href={`/machines/${machine.id}`} className="group block min-w-0 focus-visible:outline-none">
          <span className="block truncate font-medium group-hover:underline group-focus-visible:underline">{machine.name}</span>
          <span className="block truncate font-mono text-xs text-muted-foreground">
            {machine.asset_tag}
            {machine.is_active ? "" : " · deactivated"}
          </span>
        </Link>
      </TableCell>
      <TableCell className="hidden max-w-56 truncate text-muted-foreground md:table-cell">{machine.machine_type.name}</TableCell>
      <TableCell className="hidden text-muted-foreground lg:table-cell">{machine.location ?? "—"}</TableCell>
      <TableCell>
        <RiskBadge risk={risk} />
      </TableCell>
      <TableCell className="tabular hidden text-xs text-muted-foreground xl:table-cell">{liveSummary(machine, live)}</TableCell>
      <TableCell className="hidden pr-4 text-right text-xs text-muted-foreground sm:table-cell">
        <Timestamp value={live?.inference ? live.recorded_at : machine.last_assessed_at} />
      </TableCell>
    </TableRow>
  );
}

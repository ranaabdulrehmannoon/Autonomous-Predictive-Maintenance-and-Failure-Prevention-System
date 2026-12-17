"use client";

import { CalendarClock, CheckCircle2, Plus, Wrench } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";

import { ConfirmAction } from "@/components/confirm";
import { ALL } from "@/components/filters";
import { CreateScheduleDialog, CreateTicketDialog } from "@/components/maintenance/ticket-forms";
import { PageHeader, Pagination, Section, StatCard, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingRows } from "@/components/states";
import { PriorityBadge, TicketStatusBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { errorMessage } from "@/lib/api/client";
import { useCompleteSchedule, useDashboardSummary, useSchedules, useTickets, useUpdateSchedule } from "@/lib/api/hooks";
import type { Schedule } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatDateTime, formatInteger, humanize } from "@/lib/format";
import { useNow } from "@/lib/hooks";

const PAGE_SIZE = 20;

export default function MaintenancePage() {
  const { hasRole } = useAuth();
  const summary = useDashboardSummary().data;
  return (
    <>
      <PageHeader
        title="Maintenance"
        description="Tickets opened by engineers and automatically by the system when a machine's risk becomes high, plus planned maintenance."
        actions={
          hasRole("engineer") ? (
            <>
              <CreateScheduleDialog
                trigger={
                  <Button variant="outline">
                    <CalendarClock aria-hidden /> Schedule
                  </Button>
                }
              />
              <CreateTicketDialog
                trigger={
                  <Button>
                    <Plus aria-hidden /> New ticket
                  </Button>
                }
              />
            </>
          ) : null
        }
      />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Pending" icon={Wrench} value={formatInteger(summary?.tickets.pending)} loading={!summary} footer="Open, in progress or on hold" />
        <StatCard label="High or critical" value={formatInteger(summary?.tickets.high_or_critical)} loading={!summary} accent="var(--status-serious)" />
        <StatCard label="Overdue" value={formatInteger(summary?.tickets.overdue)} loading={!summary} accent={summary?.tickets.overdue ? "var(--status-critical)" : undefined} />
        <StatCard label="Unassigned" value={formatInteger(summary?.tickets.unassigned)} loading={!summary} />
      </div>
      <Tabs defaultValue="tickets" className="gap-4">
        <TabsList>
          <TabsTrigger value="tickets">Tickets</TabsTrigger>
          <TabsTrigger value="schedules">Schedules</TabsTrigger>
        </TabsList>
        <TabsContent value="tickets">
          <TicketList />
        </TabsContent>
        <TabsContent value="schedules">
          <ScheduleList />
        </TabsContent>
      </Tabs>
    </>
  );
}

function TicketList() {
  const { user } = useAuth();
  const [status, setStatus] = useState("live");
  const [priority, setPriority] = useState(ALL);
  const [source, setSource] = useState(ALL);
  const [assignee, setAssignee] = useState(ALL);
  const [sort, setSort] = useState("-priority");
  const [page, setPage] = useState(1);
  const tickets = useTickets({
    active: status === "live" ? true : undefined,
    overdue: status === "overdue" ? true : undefined,
    status: status === "live" || status === "overdue" || status === ALL ? undefined : status,
    priority: priority === ALL ? undefined : priority,
    source: source === ALL ? undefined : source,
    assigned_to_id: assignee === "me" ? user?.id : undefined,
    unassigned: assignee === "none" ? true : undefined,
    sort,
    page,
    page_size: PAGE_SIZE,
  });

  function change(setter: (value: string) => void) {
    return (value: string) => {
      setter(value);
      setPage(1);
    };
  }

  return (
    <Section
      title="Tickets"
      actions={
        <>
          <Select value={status} onValueChange={change(setStatus)}>
            <SelectTrigger size="sm" className="w-36" aria-label="Status">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="live">Pending</SelectItem>
              <SelectItem value="overdue">Overdue</SelectItem>
              <SelectItem value="open">Open</SelectItem>
              <SelectItem value="in_progress">In progress</SelectItem>
              <SelectItem value="on_hold">On hold</SelectItem>
              <SelectItem value="resolved">Resolved</SelectItem>
              <SelectItem value="closed">Closed</SelectItem>
              <SelectItem value="cancelled">Cancelled</SelectItem>
              <SelectItem value={ALL}>All statuses</SelectItem>
            </SelectContent>
          </Select>
          <Select value={priority} onValueChange={change(setPriority)}>
            <SelectTrigger size="sm" className="w-32" aria-label="Priority">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>Any priority</SelectItem>
              <SelectItem value="critical">Critical</SelectItem>
              <SelectItem value="high">High</SelectItem>
              <SelectItem value="medium">Medium</SelectItem>
              <SelectItem value="low">Low</SelectItem>
            </SelectContent>
          </Select>
          <Select value={source} onValueChange={change(setSource)}>
            <SelectTrigger size="sm" className="w-36" aria-label="Source">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>Any source</SelectItem>
              <SelectItem value="automatic">Automatic</SelectItem>
              <SelectItem value="manual">Manual</SelectItem>
              <SelectItem value="schedule">Schedule</SelectItem>
            </SelectContent>
          </Select>
          <Select value={assignee} onValueChange={change(setAssignee)}>
            <SelectTrigger size="sm" className="w-36" aria-label="Assignee">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>Anyone</SelectItem>
              <SelectItem value="me">Assigned to me</SelectItem>
              <SelectItem value="none">Unassigned</SelectItem>
            </SelectContent>
          </Select>
          <Select value={sort} onValueChange={change(setSort)}>
            <SelectTrigger size="sm" className="w-40" aria-label="Sort by">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="-priority">Highest priority</SelectItem>
              <SelectItem value="due_at">Due soonest</SelectItem>
              <SelectItem value="-created_at">Newest</SelectItem>
              <SelectItem value="-updated_at">Recently updated</SelectItem>
            </SelectContent>
          </Select>
        </>
      }
    >
      {tickets.isLoading ? (
        <LoadingRows rows={8} />
      ) : tickets.isError ? (
        <ErrorState error={tickets.error} onRetry={() => tickets.refetch()} />
      ) : !tickets.data?.items.length ? (
        <EmptyState icon={CheckCircle2} title="No tickets match these filters" />
      ) : (
        <>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Ticket</TableHead>
                  <TableHead>Machine</TableHead>
                  <TableHead>Priority</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="hidden md:table-cell">Assignee</TableHead>
                  <TableHead className="hidden lg:table-cell">Due</TableHead>
                  <TableHead className="hidden pr-4 text-right sm:table-cell">Opened</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {tickets.data.items.map((ticket) => (
                  <TableRow key={ticket.id}>
                    <TableCell className="max-w-sm pl-4">
                      <Link href={`/maintenance/${ticket.id}`} className="group block focus-visible:outline-none">
                        <span className="block truncate font-medium group-hover:underline group-focus-visible:underline">{ticket.title}</span>
                        <span className="text-xs text-muted-foreground">
                          #{ticket.id} · {humanize(ticket.source)}
                        </span>
                      </Link>
                    </TableCell>
                    <TableCell>
                      <Link href={`/machines/${ticket.machine.id}`} className="font-mono text-xs hover:underline">
                        {ticket.machine.asset_tag}
                      </Link>
                    </TableCell>
                    <TableCell>
                      <PriorityBadge priority={ticket.priority} />
                    </TableCell>
                    <TableCell>
                      <TicketStatusBadge status={ticket.status} />
                    </TableCell>
                    <TableCell className="hidden text-sm md:table-cell">{ticket.assigned_to?.full_name ?? <span className="text-muted-foreground">Unassigned</span>}</TableCell>
                    <TableCell className="hidden text-xs lg:table-cell">
                      {ticket.due_at ? (
                        <span className={ticket.is_overdue ? "font-medium" : ""} style={ticket.is_overdue ? { color: "var(--status-critical)" } : undefined}>
                          {ticket.is_overdue ? "Overdue · " : ""}
                          <Timestamp value={ticket.due_at} />
                        </span>
                      ) : (
                        "—"
                      )}
                    </TableCell>
                    <TableCell className="hidden pr-4 text-right text-xs sm:table-cell">
                      <Timestamp value={ticket.created_at} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
          <Pagination page={page} pages={tickets.data.pages} total={tickets.data.total} pageSize={PAGE_SIZE} onPage={setPage} fetching={tickets.isFetching} />
        </>
      )}
    </Section>
  );
}

function ScheduleList() {
  const { hasRole } = useAuth();
  const [active, setActive] = useState("true");
  const [page, setPage] = useState(1);
  const schedules = useSchedules({ is_active: active === ALL ? undefined : active, page, page_size: PAGE_SIZE });
  const complete = useCompleteSchedule();
  const update = useUpdateSchedule();
  const now = useNow();

  async function markDone(schedule: Schedule) {
    try {
      const next = await complete.mutateAsync({ id: schedule.id });
      toast.success(next.is_active ? `Done. Next due ${formatDateTime(next.next_due_at)}` : "Done. One-off schedule retired.");
    } catch (error) {
      toast.error("Could not record completion", { description: errorMessage(error) });
      throw error;
    }
  }

  async function retire(schedule: Schedule) {
    try {
      await update.mutateAsync({ id: schedule.id, is_active: false });
      toast.success("Schedule stopped");
    } catch (error) {
      toast.error("Could not stop the schedule", { description: errorMessage(error) });
      throw error;
    }
  }

  return (
    <Section
      title="Planned maintenance"
      actions={
        <Select value={active} onValueChange={(value) => { setActive(value); setPage(1); }}>
          <SelectTrigger size="sm" className="w-32" aria-label="Schedule status">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="true">Active</SelectItem>
            <SelectItem value="false">Stopped</SelectItem>
            <SelectItem value={ALL}>All</SelectItem>
          </SelectContent>
        </Select>
      }
    >
      {schedules.isLoading ? (
        <LoadingRows />
      ) : schedules.isError ? (
        <ErrorState error={schedules.error} onRetry={() => schedules.refetch()} />
      ) : !schedules.data?.items.length ? (
        <EmptyState icon={CalendarClock} title="No maintenance scheduled" description="Plan recurring inspections, calibrations or overhauls." />
      ) : (
        <>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Schedule</TableHead>
                  <TableHead>Machine</TableHead>
                  <TableHead>Type</TableHead>
                  <TableHead>Repeats</TableHead>
                  <TableHead className="hidden lg:table-cell">Assignee</TableHead>
                  <TableHead>Next due</TableHead>
                  <TableHead className="hidden md:table-cell">Last done</TableHead>
                  <TableHead className="pr-4 text-right">
                    <span className="sr-only">Actions</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {schedules.data.items.map((schedule) => {
                  const due = Date.parse(schedule.next_due_at) < now;
                  return (
                    <TableRow key={schedule.id} className={schedule.is_active ? "" : "opacity-60"}>
                      <TableCell className="pl-4">
                        <span className="block font-medium">{schedule.title}</span>
                        {schedule.origin !== "manual" ? (
                          <span className="text-xs text-muted-foreground">
                            {schedule.origin === "risk_plan" ? "Planned automatically from risk" : "Recommended automatically from risk"}
                          </span>
                        ) : null}
                      </TableCell>
                      <TableCell>
                        <Link href={`/machines/${schedule.machine.id}`} className="font-mono text-xs hover:underline">
                          {schedule.machine.asset_tag}
                        </Link>
                      </TableCell>
                      <TableCell className="text-sm">{humanize(schedule.schedule_type)}</TableCell>
                      <TableCell className="text-sm">{schedule.interval_days ? `Every ${schedule.interval_days} d` : "Once"}</TableCell>
                      <TableCell className="hidden text-sm lg:table-cell">{schedule.assigned_to?.full_name ?? "Unassigned"}</TableCell>
                      <TableCell className="text-xs">
                        <span style={due && schedule.is_active ? { color: "var(--status-critical)" } : undefined}>
                          {due && schedule.is_active ? "Due · " : ""}
                          <Timestamp value={schedule.next_due_at} />
                        </span>
                      </TableCell>
                      <TableCell className="hidden text-xs md:table-cell">
                        <Timestamp value={schedule.last_completed_at} />
                      </TableCell>
                      <TableCell className="pr-4 text-right">
                        {hasRole("engineer") && schedule.is_active ? (
                          <div className="flex justify-end gap-1">
                            <ConfirmAction
                              trigger={<Button variant="outline" size="xs">Mark done</Button>}
                              title={`Record "${schedule.title}" as done?`}
                              description={schedule.interval_days ? `The next due date moves ${schedule.interval_days} days on from now.` : "This one-off schedule will be retired."}
                              confirmLabel="Mark done"
                              onConfirm={() => markDone(schedule)}
                            />
                            <ConfirmAction
                              trigger={<Button variant="ghost" size="xs">Stop</Button>}
                              title={`Stop "${schedule.title}"?`}
                              description="The schedule stays in the history but will no longer come due."
                              confirmLabel="Stop schedule"
                              destructive
                              onConfirm={() => retire(schedule)}
                            />
                          </div>
                        ) : null}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </div>
          <Pagination page={page} pages={schedules.data.pages} total={schedules.data.total} pageSize={PAGE_SIZE} onPage={setPage} fetching={schedules.isFetching} />
        </>
      )}
    </Section>
  );
}

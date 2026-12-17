"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { ArrowLeft, History, Loader2, MessageSquarePlus } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { Controller, useForm } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";

import { isoToLocal, localToIso } from "@/components/maintenance/ticket-forms";
import { PageHeader, Section, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingBlock, LoadingRows } from "@/components/states";
import { PriorityBadge, TicketStatusBadge } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Field, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { errorMessage } from "@/lib/api/client";
import {
  useAddActivity,
  useAssignableUsers,
  useAssignTicket,
  useChangeTicketStatus,
  useTicket,
  useTicketAudit,
  useUpdateTicket,
} from "@/lib/api/hooks";
import type { TicketDetail, TicketPriority, TicketStatus } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatDateTime, humanize } from "@/lib/format";

/** Mirrors the backend's allowed transitions; the server enforces them regardless. */
const TRANSITIONS: Record<TicketStatus, TicketStatus[]> = {
  open: ["in_progress", "on_hold", "resolved", "cancelled"],
  in_progress: ["on_hold", "resolved", "cancelled"],
  on_hold: ["in_progress", "cancelled"],
  resolved: ["closed", "in_progress"],
  closed: [],
  cancelled: [],
};
const LIVE: TicketStatus[] = ["open", "in_progress", "on_hold"];
const UNASSIGNED = "none";

export default function TicketPage() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const ticket = useTicket(Number.isFinite(id) ? id : undefined);

  if (!Number.isFinite(id)) return <ErrorState error={new Error("This ticket address is not valid.")} />;
  if (ticket.isLoading) return <LoadingBlock className="h-40" />;
  if (ticket.isError || !ticket.data) {
    return (
      <>
        <Back />
        <ErrorState error={ticket.error} title="Could not load this ticket" onRetry={() => ticket.refetch()} />
      </>
    );
  }
  return <TicketView ticket={ticket.data} />;
}

function Back() {
  return (
    <Button asChild variant="ghost" size="sm" className="-ml-2 w-fit">
      <Link href="/maintenance">
        <ArrowLeft aria-hidden /> Maintenance
      </Link>
    </Button>
  );
}

function TicketView({ ticket }: { ticket: TicketDetail }) {
  const { hasRole } = useAuth();
  const engineer = hasRole("engineer");
  const live = LIVE.includes(ticket.status);
  return (
    <>
      <Back />
      <PageHeader
        title={ticket.title}
        description={
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>#{ticket.id}</span>
            <Link href={`/machines/${ticket.machine.id}`} className="font-mono hover:underline">
              {ticket.machine.asset_tag}
            </Link>
            <span>{humanize(ticket.source)}{ticket.source === "automatic" ? " (opened by the system)" : ""}</span>
          </span>
        }
        actions={
          <>
            <PriorityBadge priority={ticket.priority} />
            <TicketStatusBadge status={ticket.status} />
          </>
        }
      />

      <div className="grid gap-4 xl:grid-cols-3">
        <div className="space-y-4 xl:col-span-2">
          <Section title="Details" contentClassName="space-y-4 p-4">
            <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
              <Detail label="Assignee" value={ticket.assigned_to?.full_name ?? "Unassigned"} />
              <Detail label="Due" value={ticket.due_at ? <span style={ticket.is_overdue ? { color: "var(--status-critical)" } : undefined}>{formatDateTime(ticket.due_at)}{ticket.is_overdue ? " (overdue)" : ""}</span> : "No due date"} />
              <Detail label="Opened" value={<Timestamp value={ticket.created_at} />} />
              <Detail label="Resolved" value={ticket.resolved_at ? <Timestamp value={ticket.resolved_at} /> : "—"} />
            </dl>
            {ticket.description ? <p className="text-sm whitespace-pre-line text-muted-foreground">{ticket.description}</p> : null}
            {ticket.health_assessment_id ? (
              <p className="text-xs text-muted-foreground">
                Opened from health assessment #{ticket.health_assessment_id}.{" "}
                <Link href={`/machines/${ticket.machine.id}`} className="underline">
                  View the machine&apos;s health history
                </Link>
              </p>
            ) : null}
          </Section>
          <Activities ticket={ticket} canAdd={engineer && !["closed", "cancelled"].includes(ticket.status)} />
          {engineer ? <AuditTrail ticketId={ticket.id} /> : null}
        </div>
        {engineer ? (
          <div className="space-y-4">
            <StatusCard ticket={ticket} />
            {live ? <AssignCard ticket={ticket} /> : null}
            {live ? <EditCard ticket={ticket} /> : null}
          </div>
        ) : null}
      </div>
    </>
  );
}

function Detail({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="space-y-0.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function StatusCard({ ticket }: { ticket: TicketDetail }) {
  const change = useChangeTicketStatus(ticket.id);
  const options = TRANSITIONS[ticket.status];
  const [target, setTarget] = useState<string>("");
  const [note, setNote] = useState("");

  async function submit() {
    if (!target) return;
    try {
      await change.mutateAsync({ status: target as TicketStatus, note: note.trim() || null });
      toast.success(`Ticket is now ${humanize(target).toLowerCase()}`);
      setTarget("");
      setNote("");
    } catch (error) {
      toast.error("Status not changed", { description: errorMessage(error) });
    }
  }

  return (
    <Section title="Status" description={options.length ? "Move the ticket through its workflow" : "This ticket is final"} contentClassName="space-y-3 p-4">
      {options.length ? (
        <>
          <Field>
            <FieldLabel htmlFor="status-target">Change to</FieldLabel>
            <Select value={target} onValueChange={setTarget}>
              <SelectTrigger id="status-target" className="w-full">
                <SelectValue placeholder="Choose a status" />
              </SelectTrigger>
              <SelectContent>
                {options.map((option) => (
                  <SelectItem key={option} value={option}>
                    {humanize(option)}
                    {ticket.status === "resolved" && option === "in_progress" ? " (reopen)" : ""}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field>
            <FieldLabel htmlFor="status-note">Note</FieldLabel>
            <Textarea id="status-note" rows={2} value={note} onChange={(event) => setNote(event.target.value)} placeholder="Optional; recorded with the change" />
          </Field>
          <Button className="w-full" onClick={submit} disabled={!target || change.isPending}>
            {change.isPending ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Update status
          </Button>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">Closed and cancelled tickets cannot change.</p>
      )}
    </Section>
  );
}

function AssignCard({ ticket }: { ticket: TicketDetail }) {
  const users = useAssignableUsers(true);
  const assign = useAssignTicket(ticket.id);
  const current = ticket.assigned_to ? String(ticket.assigned_to.id) : UNASSIGNED;

  async function choose(value: string) {
    if (value === current) return;
    try {
      await assign.mutateAsync({ assigned_to_id: value === UNASSIGNED ? null : Number(value) });
      toast.success(value === UNASSIGNED ? "Ticket unassigned" : "Engineer assigned and notified");
    } catch (error) {
      toast.error("Assignment failed", { description: errorMessage(error) });
    }
  }

  return (
    <Section title="Assignment" contentClassName="p-4">
      <Field>
        <FieldLabel htmlFor="assignee">Engineer</FieldLabel>
        <Select value={current} onValueChange={choose} disabled={assign.isPending}>
          <SelectTrigger id="assignee" className="w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={UNASSIGNED}>Unassigned</SelectItem>
            {users.data?.map((user) => (
              <SelectItem key={user.id} value={String(user.id)}>
                {user.full_name} ({humanize(user.role)})
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
    </Section>
  );
}

const editSchema = z.object({
  priority: z.enum(["low", "medium", "high", "critical"]),
  due_at: z.string(),
});

function EditCard({ ticket }: { ticket: TicketDetail }) {
  const update = useUpdateTicket(ticket.id);
  const form = useForm<z.infer<typeof editSchema>>({
    resolver: zodResolver(editSchema),
    values: { priority: ticket.priority, due_at: isoToLocal(ticket.due_at) },
  });

  async function submit(values: z.infer<typeof editSchema>) {
    try {
      await update.mutateAsync({ priority: values.priority as TicketPriority, due_at: localToIso(values.due_at) });
      toast.success("Ticket updated");
    } catch (error) {
      toast.error("Could not update the ticket", { description: errorMessage(error) });
    }
  }

  return (
    <Section title="Priority and due date" contentClassName="p-4">
      <form onSubmit={form.handleSubmit(submit)} noValidate>
        <FieldGroup className="gap-3">
          <Field>
            <FieldLabel htmlFor="edit-priority">Priority</FieldLabel>
            <Controller
              control={form.control}
              name="priority"
              render={({ field }) => (
                <Select value={field.value} onValueChange={field.onChange}>
                  <SelectTrigger id="edit-priority" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="low">Low</SelectItem>
                    <SelectItem value="medium">Medium</SelectItem>
                    <SelectItem value="high">High</SelectItem>
                    <SelectItem value="critical">Critical</SelectItem>
                  </SelectContent>
                </Select>
              )}
            />
          </Field>
          <Field>
            <FieldLabel htmlFor="edit-due">Due (local time)</FieldLabel>
            <Input id="edit-due" type="datetime-local" {...form.register("due_at")} />
          </Field>
          <Button type="submit" variant="outline" disabled={!form.formState.isDirty || update.isPending}>
            {update.isPending ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Save changes
          </Button>
        </FieldGroup>
      </form>
    </Section>
  );
}

const activitySchema = z.object({
  activity_type: z.enum(["note", "inspection", "repair", "replacement"]),
  description: z.string().trim().min(1, "Describe the work or the note.").max(5000),
});

function Activities({ ticket, canAdd }: { ticket: TicketDetail; canAdd: boolean }) {
  const add = useAddActivity(ticket.id);
  const form = useForm<z.infer<typeof activitySchema>>({
    resolver: zodResolver(activitySchema),
    defaultValues: { activity_type: "note", description: "" },
  });

  async function submit(values: z.infer<typeof activitySchema>) {
    try {
      await add.mutateAsync(values);
      toast.success("Activity recorded");
      form.reset({ activity_type: values.activity_type, description: "" });
    } catch (error) {
      toast.error("Could not record the activity", { description: errorMessage(error) });
    }
  }

  return (
    <Section title="Maintenance history" description="Work done, notes and system entries, in order">
      {ticket.activities.length === 0 ? (
        <EmptyState icon={History} title="Nothing recorded yet" />
      ) : (
        <ol className="space-y-0 px-4 py-3">
          {ticket.activities.map((activity, index) => (
            <li key={activity.id} className="relative flex gap-3 pb-4 last:pb-0">
              {index < ticket.activities.length - 1 ? <span aria-hidden className="absolute top-4 left-[5px] h-full w-px bg-border" /> : null}
              <span aria-hidden className="mt-1.5 size-[11px] shrink-0 rounded-full border-2 border-border bg-card" />
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                  <span className="font-medium text-foreground">{humanize(activity.activity_type)}</span>
                  <Timestamp value={activity.performed_at} />
                  {activity.performed_by_id === null ? <span>· system</span> : null}
                </div>
                <p className="text-sm whitespace-pre-line">{activity.description}</p>
              </div>
            </li>
          ))}
        </ol>
      )}
      {canAdd ? (
        <form onSubmit={form.handleSubmit(submit)} noValidate className="border-t border-border p-4">
          <FieldGroup className="gap-3">
            <div className="grid gap-3 sm:grid-cols-[10rem_1fr]">
              <Field>
                <FieldLabel htmlFor="activity-type">Type</FieldLabel>
                <Controller
                  control={form.control}
                  name="activity_type"
                  render={({ field }) => (
                    <Select value={field.value} onValueChange={field.onChange}>
                      <SelectTrigger id="activity-type" className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="note">Note</SelectItem>
                        <SelectItem value="inspection">Inspection</SelectItem>
                        <SelectItem value="repair">Repair</SelectItem>
                        <SelectItem value="replacement">Replacement</SelectItem>
                      </SelectContent>
                    </Select>
                  )}
                />
              </Field>
              <Field data-invalid={Boolean(form.formState.errors.description)}>
                <FieldLabel htmlFor="activity-description">Description</FieldLabel>
                <Textarea id="activity-description" rows={2} aria-invalid={Boolean(form.formState.errors.description)} {...form.register("description")} />
                <FieldError errors={[form.formState.errors.description]} />
              </Field>
            </div>
            <Button type="submit" size="sm" className="w-fit" disabled={add.isPending}>
              {add.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <MessageSquarePlus aria-hidden />}
              Record activity
            </Button>
          </FieldGroup>
        </form>
      ) : null}
    </Section>
  );
}

function AuditTrail({ ticketId }: { ticketId: number }) {
  const [open, setOpen] = useState(false);
  const audit = useTicketAudit(ticketId, open);
  return (
    <Section
      title="Audit trail"
      description="Every recorded change, who made it and when"
      actions={
        <Button variant="ghost" size="xs" onClick={() => setOpen((value) => !value)} aria-expanded={open}>
          {open ? "Hide" : "Show"}
        </Button>
      }
    >
      {!open ? null : audit.isLoading ? (
        <LoadingRows rows={3} />
      ) : audit.isError ? (
        <ErrorState error={audit.error} onRetry={() => audit.refetch()} />
      ) : (
        <ul className="divide-y divide-border">
          {audit.data?.items.map((entry) => (
            <li key={entry.id} className="space-y-1 px-4 py-2.5 text-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">{humanize(entry.action.replace("ticket.", ""))}</span>
                <span className="text-xs text-muted-foreground">
                  {entry.actor?.full_name ?? "System"} · {formatDateTime(entry.created_at)}
                </span>
              </div>
              {Object.keys(entry.changes).length ? (
                <pre className="overflow-x-auto rounded bg-muted/40 px-2 py-1 font-mono text-[11px] text-muted-foreground">{JSON.stringify(entry.changes, null, 1)}</pre>
              ) : null}
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

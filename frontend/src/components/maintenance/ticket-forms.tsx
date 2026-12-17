"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Loader2 } from "lucide-react";
import { useState } from "react";
import { Controller, useForm } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";

import { useMachineLookup } from "@/components/models";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { errorMessage } from "@/lib/api/client";
import { useAssignableUsers, useCreateSchedule, useCreateTicket } from "@/lib/api/hooks";
import type { TicketPriority } from "@/lib/api/types";

const UNASSIGNED = "none";

/** `<input type="datetime-local">` value -> ISO string in UTC (or null). */
export function localToIso(value: string): string | null {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date.toISOString();
}

/** ISO string -> value for `<input type="datetime-local">`, in local time. */
export function isoToLocal(value: string | null | undefined): string {
  if (!value) return "";
  const date = new Date(value);
  const offset = date.getTimezoneOffset() * 60_000;
  return new Date(date.getTime() - offset).toISOString().slice(0, 16);
}

const ticketSchema = z.object({
  machine_id: z.string().min(1, "Choose a machine."),
  title: z.string().trim().min(3, "At least 3 characters.").max(200),
  description: z.string().trim().max(5000),
  priority: z.enum(["low", "medium", "high", "critical"]),
  due_at: z.string(),
  assigned_to_id: z.string(),
});
type TicketValues = z.infer<typeof ticketSchema>;

export function CreateTicketDialog({ trigger, machineId }: { trigger: React.ReactNode; machineId?: number }) {
  const [open, setOpen] = useState(false);
  const lookup = useMachineLookup();
  const users = useAssignableUsers(open);
  const create = useCreateTicket();
  const form = useForm<TicketValues>({
    resolver: zodResolver(ticketSchema),
    defaultValues: { machine_id: machineId ? String(machineId) : "", title: "", description: "", priority: "medium", due_at: "", assigned_to_id: UNASSIGNED },
  });
  const { errors, isSubmitting } = form.formState;

  async function onSubmit(values: TicketValues) {
    try {
      const ticket = await create.mutateAsync({
        machine_id: Number(values.machine_id),
        title: values.title,
        description: values.description || null,
        priority: values.priority as TicketPriority,
        due_at: localToIso(values.due_at),
        assigned_to_id: values.assigned_to_id === UNASSIGNED ? null : Number(values.assigned_to_id),
      });
      toast.success(`Ticket #${ticket.id} created`);
      form.reset();
      setOpen(false);
    } catch (error) {
      toast.error("Could not create the ticket", { description: errorMessage(error) });
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>{trigger}</DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>New maintenance ticket</DialogTitle>
          <DialogDescription>Assigned engineers are notified.</DialogDescription>
        </DialogHeader>
        <form id="create-ticket" onSubmit={form.handleSubmit(onSubmit)} noValidate>
          <FieldGroup className="gap-4">
            <Field data-invalid={Boolean(errors.machine_id)}>
              <FieldLabel htmlFor="ticket-machine">Machine</FieldLabel>
              <Controller
                control={form.control}
                name="machine_id"
                render={({ field }) => (
                  <Select value={field.value} onValueChange={field.onChange}>
                    <SelectTrigger id="ticket-machine" className="w-full" aria-invalid={Boolean(errors.machine_id)}>
                      <SelectValue placeholder="Choose a machine" />
                    </SelectTrigger>
                    <SelectContent>
                      {[...lookup.values()].map((machine) => (
                        <SelectItem key={machine.id} value={String(machine.id)}>
                          {machine.asset_tag} · {machine.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
              <FieldError errors={[errors.machine_id]} />
            </Field>
            <Field data-invalid={Boolean(errors.title)}>
              <FieldLabel htmlFor="ticket-title">Title</FieldLabel>
              <Input id="ticket-title" aria-invalid={Boolean(errors.title)} {...form.register("title")} />
              <FieldError errors={[errors.title]} />
            </Field>
            <Field>
              <FieldLabel htmlFor="ticket-description">Description</FieldLabel>
              <Textarea id="ticket-description" rows={3} {...form.register("description")} />
            </Field>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field>
                <FieldLabel htmlFor="ticket-priority">Priority</FieldLabel>
                <Controller
                  control={form.control}
                  name="priority"
                  render={({ field }) => (
                    <Select value={field.value} onValueChange={field.onChange}>
                      <SelectTrigger id="ticket-priority" className="w-full">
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
                <FieldLabel htmlFor="ticket-due">Due</FieldLabel>
                <Input id="ticket-due" type="datetime-local" {...form.register("due_at")} />
                <FieldDescription>Local time</FieldDescription>
              </Field>
            </div>
            <Field>
              <FieldLabel htmlFor="ticket-assignee">Assign to</FieldLabel>
              <Controller
                control={form.control}
                name="assigned_to_id"
                render={({ field }) => (
                  <Select value={field.value} onValueChange={field.onChange}>
                    <SelectTrigger id="ticket-assignee" className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value={UNASSIGNED}>Unassigned</SelectItem>
                      {users.data?.map((user) => (
                        <SelectItem key={user.id} value={String(user.id)}>
                          {user.full_name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
            </Field>
          </FieldGroup>
        </form>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button type="submit" form="create-ticket" disabled={isSubmitting}>
            {isSubmitting ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Create ticket
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

const scheduleSchema = z.object({
  machine_id: z.string().min(1, "Choose a machine."),
  title: z.string().trim().min(3, "At least 3 characters.").max(200),
  schedule_type: z.enum(["preventive", "inspection", "calibration", "overhaul"]),
  interval_days: z
    .string()
    .refine((value) => value === "" || (Number.isInteger(Number(value)) && Number(value) >= 1 && Number(value) <= 3650), "Whole days, 1 to 3650."),
  next_due_at: z.string().min(1, "Choose when it is due."),
});
type ScheduleValues = z.infer<typeof scheduleSchema>;

export function CreateScheduleDialog({ trigger }: { trigger: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const lookup = useMachineLookup();
  const create = useCreateSchedule();
  const form = useForm<ScheduleValues>({
    resolver: zodResolver(scheduleSchema),
    defaultValues: { machine_id: "", title: "", schedule_type: "preventive", interval_days: "30", next_due_at: "" },
  });
  const { errors, isSubmitting } = form.formState;

  async function onSubmit(values: ScheduleValues) {
    try {
      await create.mutateAsync({
        machine_id: Number(values.machine_id),
        title: values.title,
        schedule_type: values.schedule_type,
        interval_days: values.interval_days ? Number(values.interval_days) : null,
        next_due_at: localToIso(values.next_due_at)!,
      });
      toast.success("Maintenance scheduled");
      form.reset();
      setOpen(false);
    } catch (error) {
      toast.error("Could not create the schedule", { description: errorMessage(error) });
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>{trigger}</DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Schedule maintenance</DialogTitle>
          <DialogDescription>Recurring schedules move to their next due date when completed.</DialogDescription>
        </DialogHeader>
        <form id="create-schedule" onSubmit={form.handleSubmit(onSubmit)} noValidate>
          <FieldGroup className="gap-4">
            <Field data-invalid={Boolean(errors.machine_id)}>
              <FieldLabel htmlFor="schedule-machine">Machine</FieldLabel>
              <Controller
                control={form.control}
                name="machine_id"
                render={({ field }) => (
                  <Select value={field.value} onValueChange={field.onChange}>
                    <SelectTrigger id="schedule-machine" className="w-full" aria-invalid={Boolean(errors.machine_id)}>
                      <SelectValue placeholder="Choose a machine" />
                    </SelectTrigger>
                    <SelectContent>
                      {[...lookup.values()].map((machine) => (
                        <SelectItem key={machine.id} value={String(machine.id)}>
                          {machine.asset_tag} · {machine.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
              <FieldError errors={[errors.machine_id]} />
            </Field>
            <Field data-invalid={Boolean(errors.title)}>
              <FieldLabel htmlFor="schedule-title">Title</FieldLabel>
              <Input id="schedule-title" aria-invalid={Boolean(errors.title)} {...form.register("title")} />
              <FieldError errors={[errors.title]} />
            </Field>
            <div className="grid gap-4 sm:grid-cols-3">
              <Field>
                <FieldLabel htmlFor="schedule-type">Type</FieldLabel>
                <Controller
                  control={form.control}
                  name="schedule_type"
                  render={({ field }) => (
                    <Select value={field.value} onValueChange={field.onChange}>
                      <SelectTrigger id="schedule-type" className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="preventive">Preventive</SelectItem>
                        <SelectItem value="inspection">Inspection</SelectItem>
                        <SelectItem value="calibration">Calibration</SelectItem>
                        <SelectItem value="overhaul">Overhaul</SelectItem>
                      </SelectContent>
                    </Select>
                  )}
                />
              </Field>
              <Field data-invalid={Boolean(errors.interval_days)}>
                <FieldLabel htmlFor="schedule-interval">Every (days)</FieldLabel>
                <Input id="schedule-interval" inputMode="numeric" placeholder="One-off" aria-invalid={Boolean(errors.interval_days)} {...form.register("interval_days")} />
                <FieldError errors={[errors.interval_days]} />
              </Field>
              <Field data-invalid={Boolean(errors.next_due_at)}>
                <FieldLabel htmlFor="schedule-due">Next due</FieldLabel>
                <Input id="schedule-due" type="datetime-local" aria-invalid={Boolean(errors.next_due_at)} {...form.register("next_due_at")} />
                <FieldError errors={[errors.next_due_at]} />
              </Field>
            </div>
          </FieldGroup>
        </form>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button type="submit" form="create-schedule" disabled={isSubmitting}>
            {isSubmitting ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Schedule
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

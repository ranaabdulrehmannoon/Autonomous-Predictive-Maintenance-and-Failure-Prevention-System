"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Loader2 } from "lucide-react";
import { useState } from "react";
import { Controller, useForm } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";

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
import { ApiError, errorMessage } from "@/lib/api/client";
import { useCreateMachine, useMachineTypes, useUpdateMachine } from "@/lib/api/hooks";
import type { Machine, MachineCriticality } from "@/lib/api/types";

const CRITICALITY_OPTIONS: { value: MachineCriticality; label: string; hint: string }[] = [
  { value: "low", label: "Low", hint: "Maintenance can wait longer (x1.5 planning window)" },
  { value: "medium", label: "Medium", hint: "Standard planning window" },
  { value: "high", label: "High", hint: "Planned sooner (x0.75 window)" },
  { value: "critical", label: "Critical", hint: "Planned soonest (x0.5 window)" },
];
const criticality = z.enum(["low", "medium", "high", "critical"]);

/** How important the machine is to operations; the maintenance planner uses it. */
function CriticalityField({ id, value, onChange }: { id: string; value: MachineCriticality; onChange: (value: MachineCriticality) => void }) {
  return (
    <Field>
      <FieldLabel htmlFor={id}>Criticality</FieldLabel>
      <Select value={value} onValueChange={(next) => onChange(next as MachineCriticality)}>
        <SelectTrigger id={id} className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {CRITICALITY_OPTIONS.map((option) => (
            <SelectItem key={option.value} value={option.value}>
              {option.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <FieldDescription>{CRITICALITY_OPTIONS.find((option) => option.value === value)?.hint}. Used by the risk-based maintenance planner.</FieldDescription>
    </Field>
  );
}

const createSchema = z.object({
  asset_tag: z
    .string()
    .trim()
    .min(1, "Required.")
    .max(64)
    .regex(/^[A-Za-z0-9._-]+$/, "Letters, digits, dot, dash and underscore only."),
  name: z.string().trim().min(1, "Required.").max(200),
  machine_type_id: z.string().min(1, "Choose a machine type."),
  location: z.string().trim().max(200),
  description: z.string().trim().max(2000),
  criticality,
});
type CreateValues = z.infer<typeof createSchema>;

/** Put field errors from the API onto the form. */
function applyServerErrors<T extends Record<string, unknown>>(error: unknown, setError: (name: keyof T & string, value: { message: string }) => void, fields: string[]): boolean {
  if (!(error instanceof ApiError)) return false;
  let applied = false;
  for (const issue of error.fieldIssues) {
    if (fields.includes(issue.field)) {
      setError(issue.field as keyof T & string, { message: issue.message });
      applied = true;
    }
  }
  return applied;
}

export function RegisterMachineDialog({ trigger }: { trigger: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const types = useMachineTypes();
  const create = useCreateMachine();
  const form = useForm<CreateValues>({
    resolver: zodResolver(createSchema),
    defaultValues: { asset_tag: "", name: "", machine_type_id: "", location: "", description: "", criticality: "medium" },
  });
  const { errors, isSubmitting } = form.formState;

  async function onSubmit(values: CreateValues) {
    try {
      const machine = await create.mutateAsync({
        asset_tag: values.asset_tag,
        name: values.name,
        machine_type_id: Number(values.machine_type_id),
        location: values.location || null,
        description: values.description || null,
        criticality: values.criticality,
      });
      toast.success(`Registered ${machine.asset_tag}`);
      form.reset();
      setOpen(false);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        form.setError("asset_tag", { message: error.message });
      } else if (!applyServerErrors<CreateValues>(error, form.setError, Object.keys(createSchema.shape))) {
        toast.error("Could not register the machine", { description: errorMessage(error) });
      }
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>{trigger}</DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Register a machine</DialogTitle>
          <DialogDescription>The machine type decides which sensor data it accepts and which models assess it.</DialogDescription>
        </DialogHeader>
        <form id="register-machine" onSubmit={form.handleSubmit(onSubmit)} noValidate>
          <FieldGroup className="gap-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field data-invalid={Boolean(errors.asset_tag)}>
                <FieldLabel htmlFor="asset_tag">Asset tag</FieldLabel>
                <Input id="asset_tag" placeholder="CNC-014" aria-invalid={Boolean(errors.asset_tag)} {...form.register("asset_tag")} />
                <FieldError errors={[errors.asset_tag]} />
              </Field>
              <Field data-invalid={Boolean(errors.name)}>
                <FieldLabel htmlFor="name">Name</FieldLabel>
                <Input id="name" placeholder="Mill line 3" aria-invalid={Boolean(errors.name)} {...form.register("name")} />
                <FieldError errors={[errors.name]} />
              </Field>
            </div>
            <Field data-invalid={Boolean(errors.machine_type_id)}>
              <FieldLabel htmlFor="machine_type_id">Machine type</FieldLabel>
              <Controller
                control={form.control}
                name="machine_type_id"
                render={({ field }) => (
                  <Select value={field.value} onValueChange={field.onChange}>
                    <SelectTrigger id="machine_type_id" className="w-full" aria-invalid={Boolean(errors.machine_type_id)}>
                      <SelectValue placeholder={types.isLoading ? "Loading…" : "Choose a type"} />
                    </SelectTrigger>
                    <SelectContent>
                      {types.data?.map((type) => (
                        <SelectItem key={type.id} value={String(type.id)}>
                          {type.name}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
              <FieldError errors={[errors.machine_type_id]} />
            </Field>
            <Controller control={form.control} name="criticality" render={({ field }) => <CriticalityField id="criticality" value={field.value} onChange={field.onChange} />} />
            <Field>
              <FieldLabel htmlFor="location">Location</FieldLabel>
              <Input id="location" placeholder="Hall B, bay 4" {...form.register("location")} />
            </Field>
            <Field>
              <FieldLabel htmlFor="description">Description</FieldLabel>
              <Textarea id="description" rows={3} {...form.register("description")} />
              <FieldDescription>Optional notes for engineers.</FieldDescription>
            </Field>
          </FieldGroup>
        </form>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button type="submit" form="register-machine" disabled={isSubmitting}>
            {isSubmitting ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Register
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

const editSchema = z.object({
  name: z.string().trim().min(1, "Required.").max(200),
  location: z.string().trim().max(200),
  description: z.string().trim().max(2000),
  criticality,
});
type EditValues = z.infer<typeof editSchema>;

export function EditMachineDialog({ machine, trigger }: { machine: Machine; trigger: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  const update = useUpdateMachine(machine.id);
  const form = useForm<EditValues>({
    resolver: zodResolver(editSchema),
    values: { name: machine.name, location: machine.location ?? "", description: machine.description ?? "", criticality: machine.criticality },
  });
  const { errors, isSubmitting } = form.formState;

  async function onSubmit(values: EditValues) {
    try {
      await update.mutateAsync({
        name: values.name,
        location: values.location || null,
        description: values.description || null,
        criticality: values.criticality,
      });
      toast.success("Machine updated");
      setOpen(false);
    } catch (error) {
      if (!applyServerErrors<EditValues>(error, form.setError, ["name", "location", "description", "criticality"])) {
        toast.error("Could not update the machine", { description: errorMessage(error) });
      }
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>{trigger}</DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Edit {machine.asset_tag}</DialogTitle>
          <DialogDescription>The asset tag and machine type cannot be changed.</DialogDescription>
        </DialogHeader>
        <form id="edit-machine" onSubmit={form.handleSubmit(onSubmit)} noValidate>
          <FieldGroup className="gap-4">
            <Field data-invalid={Boolean(errors.name)}>
              <FieldLabel htmlFor="edit-name">Name</FieldLabel>
              <Input id="edit-name" aria-invalid={Boolean(errors.name)} {...form.register("name")} />
              <FieldError errors={[errors.name]} />
            </Field>
            <Controller control={form.control} name="criticality" render={({ field }) => <CriticalityField id="edit-criticality" value={field.value} onChange={field.onChange} />} />
            <Field>
              <FieldLabel htmlFor="edit-location">Location</FieldLabel>
              <Input id="edit-location" {...form.register("location")} />
            </Field>
            <Field>
              <FieldLabel htmlFor="edit-description">Description</FieldLabel>
              <Textarea id="edit-description" rows={3} {...form.register("description")} />
            </Field>
          </FieldGroup>
        </form>
        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            Cancel
          </Button>
          <Button type="submit" form="edit-machine" disabled={isSubmitting}>
            {isSubmitting ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Save
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

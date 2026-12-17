"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Boxes, CheckCircle2, Loader2, RefreshCw, Workflow, XCircle } from "lucide-react";
import { useState } from "react";
import { Controller, useForm, useWatch } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";

import { PageHeader, Section, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingRows } from "@/components/states";
import { SEVERITY_TONES } from "@/components/status";
import { Button } from "@/components/ui/button";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { API_URL, ApiError, errorMessage } from "@/lib/api/client";
import {
  useAutomationRuns,
  useAutomationStatus,
  useChangePassword,
  useCreateMachineType,
  useMachineTypes,
  useModels,
  useReadiness,
  useStreamStatus,
  useSyncModels,
  useUpdateProfile,
} from "@/lib/api/hooks";
import type { Severity } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatInteger, humanize } from "@/lib/format";
import { setPreferences, usePreferences } from "@/lib/preferences";

export default function SettingsPage() {
  const { hasRole } = useAuth();
  return (
    <>
      <PageHeader title="Settings" description="Your profile, how you are alerted, machine configuration and the state of the system." />
      <Tabs defaultValue="profile" className="gap-4">
        <TabsList className="max-w-full overflow-x-auto">
          <TabsTrigger value="profile">Profile</TabsTrigger>
          <TabsTrigger value="notifications">Notifications</TabsTrigger>
          <TabsTrigger value="machines">Machine configuration</TabsTrigger>
          <TabsTrigger value="system">System</TabsTrigger>
        </TabsList>
        <TabsContent value="profile" className="grid gap-4 xl:grid-cols-2">
          <ProfileForm />
          <PasswordForm />
        </TabsContent>
        <TabsContent value="notifications">
          <NotificationPreferences />
        </TabsContent>
        <TabsContent value="machines">
          <MachineTypes canCreate={hasRole("admin")} />
        </TabsContent>
        <TabsContent value="system" className="space-y-4">
          <SystemStatus showStream={hasRole("engineer")} canSync={hasRole("admin")} />
          {hasRole("engineer") ? <AutomationStatusSection /> : null}
        </TabsContent>
      </Tabs>
    </>
  );
}

function ProfileForm() {
  const { user, setUser } = useAuth();
  const update = useUpdateProfile();
  const schema = z.object({ full_name: z.string().trim().min(1, "Required.").max(200) });
  const form = useForm<z.infer<typeof schema>>({ resolver: zodResolver(schema), values: { full_name: user?.full_name ?? "" } });

  async function submit(values: z.infer<typeof schema>) {
    try {
      setUser(await update.mutateAsync(values));
      toast.success("Profile updated");
    } catch (error) {
      toast.error("Could not update your profile", { description: errorMessage(error) });
    }
  }
  if (!user) return null;
  return (
    <Section title="Profile" contentClassName="p-4">
      <form onSubmit={form.handleSubmit(submit)} noValidate>
        <FieldGroup className="gap-4">
          <Field data-invalid={Boolean(form.formState.errors.full_name)}>
            <FieldLabel htmlFor="full-name">Full name</FieldLabel>
            <Input id="full-name" autoComplete="name" {...form.register("full_name")} />
            <FieldError errors={[form.formState.errors.full_name]} />
          </Field>
          <dl className="grid grid-cols-2 gap-3 text-sm">
            <div>
              <dt className="text-xs text-muted-foreground">Email</dt>
              <dd>{user.email}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Role</dt>
              <dd>{humanize(user.role)}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Member since</dt>
              <dd>
                <Timestamp value={user.created_at} />
              </dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Last sign-in</dt>
              <dd>
                <Timestamp value={user.last_login_at} />
              </dd>
            </div>
          </dl>
          <p className="text-xs text-muted-foreground">Email and role are managed by an administrator.</p>
          <Button type="submit" className="w-fit" disabled={!form.formState.isDirty || update.isPending}>
            {update.isPending ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Save profile
          </Button>
        </FieldGroup>
      </form>
    </Section>
  );
}

const passwordSchema = z
  .object({
    current_password: z.string().min(1, "Enter your current password."),
    new_password: z
      .string()
      .min(10, "At least 10 characters.")
      .max(128)
      .refine((value) => !/^\d+$/.test(value) && !/^[A-Za-z]+$/.test(value) && new Set(value).size >= 5, "Mix letters with digits or symbols."),
    confirm: z.string(),
  })
  .refine((values) => values.new_password === values.confirm, { path: ["confirm"], message: "The passwords do not match." });

function PasswordForm() {
  const change = useChangePassword();
  const form = useForm<z.infer<typeof passwordSchema>>({
    resolver: zodResolver(passwordSchema),
    defaultValues: { current_password: "", new_password: "", confirm: "" },
  });
  const { errors } = form.formState;

  async function submit(values: z.infer<typeof passwordSchema>) {
    try {
      await change.mutateAsync({ current_password: values.current_password, new_password: values.new_password });
      toast.success("Password changed");
      form.reset();
    } catch (error) {
      const issue = error instanceof ApiError ? error.fieldIssues.find((item) => item.field === "current_password" || item.field === "new_password") : undefined;
      if (issue) form.setError(issue.field as "current_password" | "new_password", { message: error instanceof ApiError ? error.message : issue.message });
      else toast.error("Password not changed", { description: errorMessage(error) });
    }
  }

  return (
    <Section title="Password" contentClassName="p-4">
      <form onSubmit={form.handleSubmit(submit)} noValidate>
        <FieldGroup className="gap-4">
          <Field data-invalid={Boolean(errors.current_password)}>
            <FieldLabel htmlFor="current-password">Current password</FieldLabel>
            <Input id="current-password" type="password" autoComplete="current-password" {...form.register("current_password")} />
            <FieldError errors={[errors.current_password]} />
          </Field>
          <Field data-invalid={Boolean(errors.new_password)}>
            <FieldLabel htmlFor="new-password">New password</FieldLabel>
            <Input id="new-password" type="password" autoComplete="new-password" {...form.register("new_password")} />
            <FieldDescription>At least 10 characters, mixing letters with digits or symbols.</FieldDescription>
            <FieldError errors={[errors.new_password]} />
          </Field>
          <Field data-invalid={Boolean(errors.confirm)}>
            <FieldLabel htmlFor="confirm-password">Confirm new password</FieldLabel>
            <Input id="confirm-password" type="password" autoComplete="new-password" {...form.register("confirm")} />
            <FieldError errors={[errors.confirm]} />
          </Field>
          <Button type="submit" className="w-fit" disabled={change.isPending}>
            {change.isPending ? <Loader2 aria-hidden className="animate-spin" /> : null}
            Change password
          </Button>
        </FieldGroup>
      </form>
    </Section>
  );
}

function NotificationPreferences() {
  const preferences = usePreferences();
  const severities: Severity[] = ["critical", "warning", "info"];
  function toggle(severity: Severity, on: boolean) {
    const next = on ? [...new Set([...preferences.toastSeverities, severity])] : preferences.toastSeverities.filter((item) => item !== severity);
    setPreferences({ ...preferences, toastSeverities: next });
  }
  return (
    <Section
      title="Live alert pop-ups"
      description="Stored in this browser only; the API keeps no per-user preferences. Notifications about tickets assigned to you are always kept in the bell menu."
      contentClassName="divide-y divide-border"
    >
      {severities.map((severity) => {
        const Icon = SEVERITY_TONES[severity].icon;
        return (
          <label key={severity} className="flex cursor-pointer items-center justify-between gap-4 px-4 py-3">
            <span className="flex items-center gap-2 text-sm">
              <Icon aria-hidden className="size-4" style={{ color: SEVERITY_TONES[severity].color }} />
              Show a pop-up for {severity} events
            </span>
            <Switch checked={preferences.toastSeverities.includes(severity)} onCheckedChange={(on) => toggle(severity, on)} />
          </label>
        );
      })}
      <label className="flex cursor-pointer items-center justify-between gap-4 px-4 py-3">
        <span className="space-y-0.5 text-sm">
          <span className="block">Include replayed events</span>
          <span className="block text-xs text-muted-foreground">After a reconnect, the server can resend recent events; off avoids repeated pop-ups.</span>
        </span>
        <Switch checked={preferences.toastReplayed} onCheckedChange={(on) => setPreferences({ ...preferences, toastReplayed: on })} />
      </label>
    </Section>
  );
}

const typeSchema = z
  .object({
    code: z.string().trim().min(2, "At least 2 characters.").max(64).regex(/^[a-z0-9_]+$/, "Lower-case letters, digits and underscores."),
    name: z.string().trim().min(1, "Required.").max(200),
    monitoring_profile: z.enum(["ai4i_snapshot", "cmapss_engine"]),
    cmapss_subset: z.string(),
  })
  .refine((values) => values.monitoring_profile !== "cmapss_engine" || values.cmapss_subset !== "", { path: ["cmapss_subset"], message: "Choose the C-MAPSS subset." });

function MachineTypes({ canCreate }: { canCreate: boolean }) {
  const types = useMachineTypes();
  const create = useCreateMachineType();
  const [adding, setAdding] = useState(false);
  const form = useForm<z.infer<typeof typeSchema>>({
    resolver: zodResolver(typeSchema),
    defaultValues: { code: "", name: "", monitoring_profile: "ai4i_snapshot", cmapss_subset: "" },
  });
  const profile = useWatch({ control: form.control, name: "monitoring_profile" });
  const { errors } = form.formState;

  async function submit(values: z.infer<typeof typeSchema>) {
    try {
      await create.mutateAsync({
        code: values.code,
        name: values.name,
        monitoring_profile: values.monitoring_profile,
        cmapss_subset: values.monitoring_profile === "cmapss_engine" ? values.cmapss_subset : null,
      });
      toast.success(`Machine type ${values.code} created`);
      form.reset();
      setAdding(false);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) form.setError("code", { message: error.message });
      else toast.error("Could not create the machine type", { description: errorMessage(error) });
    }
  }

  return (
    <Section
      title="Machine types"
      description="A type decides which sensor data a machine accepts and which trained model assesses it."
      actions={canCreate ? <Button size="sm" variant="outline" onClick={() => setAdding((value) => !value)}>{adding ? "Cancel" : "Add type"}</Button> : null}
    >
      {adding ? (
        <form onSubmit={form.handleSubmit(submit)} noValidate className="border-b border-border p-4">
          <FieldGroup className="gap-3">
            <div className="grid gap-3 md:grid-cols-4">
              <Field data-invalid={Boolean(errors.code)}>
                <FieldLabel htmlFor="type-code">Code</FieldLabel>
                <Input id="type-code" placeholder="lathe" {...form.register("code")} />
                <FieldError errors={[errors.code]} />
              </Field>
              <Field data-invalid={Boolean(errors.name)}>
                <FieldLabel htmlFor="type-name">Name</FieldLabel>
                <Input id="type-name" {...form.register("name")} />
                <FieldError errors={[errors.name]} />
              </Field>
              <Field>
                <FieldLabel htmlFor="type-profile">Monitoring profile</FieldLabel>
                <Controller
                  control={form.control}
                  name="monitoring_profile"
                  render={({ field }) => (
                    <Select value={field.value} onValueChange={field.onChange}>
                      <SelectTrigger id="type-profile" className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="ai4i_snapshot">Snapshots (AI4I models)</SelectItem>
                        <SelectItem value="cmapss_engine">Engine cycles (C-MAPSS)</SelectItem>
                      </SelectContent>
                    </Select>
                  )}
                />
              </Field>
              {profile === "cmapss_engine" ? (
                <Field data-invalid={Boolean(errors.cmapss_subset)}>
                  <FieldLabel htmlFor="type-subset">C-MAPSS subset</FieldLabel>
                  <Controller
                    control={form.control}
                    name="cmapss_subset"
                    render={({ field }) => (
                      <Select value={field.value} onValueChange={field.onChange}>
                        <SelectTrigger id="type-subset" className="w-full">
                          <SelectValue placeholder="Choose" />
                        </SelectTrigger>
                        <SelectContent>
                          {["FD001", "FD002", "FD003", "FD004"].map((subset) => (
                            <SelectItem key={subset} value={subset}>
                              {subset}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    )}
                  />
                  <FieldError errors={[errors.cmapss_subset]} />
                </Field>
              ) : null}
            </div>
            <Button type="submit" size="sm" className="w-fit" disabled={create.isPending}>
              {create.isPending ? <Loader2 aria-hidden className="animate-spin" /> : null}
              Create type
            </Button>
          </FieldGroup>
        </form>
      ) : null}
      {types.isLoading ? (
        <LoadingRows />
      ) : types.isError ? (
        <ErrorState error={types.error} onRetry={() => types.refetch()} />
      ) : (
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="pl-4">Name</TableHead>
                <TableHead>Code</TableHead>
                <TableHead>Profile</TableHead>
                <TableHead className="pr-4">Model</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {types.data?.map((type) => (
                <TableRow key={type.id}>
                  <TableCell className="pl-4">
                    <span className="block font-medium">{type.name}</span>
                    {type.description ? <span className="block max-w-xl text-xs text-muted-foreground">{type.description}</span> : null}
                  </TableCell>
                  <TableCell className="font-mono text-xs">{type.code}</TableCell>
                  <TableCell className="text-sm">{type.monitoring_profile === "cmapss_engine" ? "Engine cycles" : "Snapshots"}</TableCell>
                  <TableCell className="pr-4 text-sm">{type.cmapss_subset ? `C-MAPSS ${type.cmapss_subset}` : "AI4I classifier and anomaly detector"}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </Section>
  );
}

function SystemStatus({ showStream, canSync }: { showStream: boolean; canSync: boolean }) {
  const ready = useReadiness();
  const stream = useStreamStatus(showStream);
  const models = useModels();
  const sync = useSyncModels();

  async function runSync() {
    try {
      const result = await sync.mutateAsync();
      toast.success(`Model registry synced: ${result.registered} new, ${result.updated} updated`);
      if (result.problems.length) toast.error("Some model artifacts failed verification", { description: result.problems.join("; ") });
    } catch (error) {
      toast.error("Sync failed", { description: errorMessage(error) });
    }
  }

  return (
    <>
      <div className="grid gap-4 xl:grid-cols-2">
        <Section title="Service health" description={`API at ${API_URL}`} contentClassName="space-y-2 p-4">
          {ready.isLoading ? (
            <LoadingRows rows={3} />
          ) : ready.isError || !ready.data ? (
            <ErrorState error={ready.error ?? new Error("No response")} onRetry={() => ready.refetch()} />
          ) : (
            <ul className="space-y-1.5 text-sm">
              <StatusLine ok={ready.data.database} label="Database" />
              {Object.entries(ready.data.models).map(([task, ok]) => (
                <StatusLine key={task} ok={ok} label={`Model ${task}`} />
              ))}
              <li className="pt-1 text-xs text-muted-foreground">API version {ready.data.version}</li>
            </ul>
          )}
        </Section>
        {showStream ? (
          <Section title="Streaming" description="Live counters of the API process" contentClassName="p-4">
            {stream.isLoading ? (
              <LoadingRows rows={3} />
            ) : stream.isError || !stream.data ? (
              <ErrorState error={stream.error} onRetry={() => stream.refetch()} />
            ) : (
              <div className="space-y-4">
                <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
                  {[
                    ["Ingest connections", stream.data.ingest_connections],
                    ["Event subscribers", stream.data.event_subscribers],
                    ["Readings stored", stream.data.readings_stored],
                    ["Model runs", stream.data.inference_runs],
                    ["Messages rejected", stream.data.messages_rejected],
                    ["Duplicates ignored", stream.data.duplicates_ignored],
                    ["Events published", stream.data.events_published],
                    ["Events dropped", stream.data.events_dropped_for_slow_subscribers],
                  ].map(([label, value]) => (
                    <div key={String(label)}>
                      <dt className="text-xs text-muted-foreground">{label}</dt>
                      <dd className="tabular font-medium">{formatInteger(Number(value))}</dd>
                    </div>
                  ))}
                </dl>
                <div className="space-y-1 text-xs text-muted-foreground">
                  <p className="font-medium text-foreground">Inference policy</p>
                  <p>
                    {Object.entries(stream.data.inference_policy)
                      .map(([key, value]) => `${humanize(key)}: ${String(value)}`)
                      .join(" · ")}
                  </p>
                  <p className="pt-1 font-medium text-foreground">Sensor limits (rule-based)</p>
                  {(stream.data.sensor_limits as Array<{ channel: string; direction: string; warning: number; alarm: number }>).map((limit) => (
                    <p key={limit.channel} className="tabular">
                      {limit.channel}: {limit.direction === "high" ? "above" : "below"} {limit.warning} warning, {limit.alarm} alarm
                    </p>
                  ))}
                  <p className="pt-1">Configured with PDM_API_STREAM_* and PDM_API_SENSOR_LIMITS on the server.</p>
                </div>
              </div>
            )}
          </Section>
        ) : null}
      </div>
      <Section
        title="Model registry"
        description="Model versions known to the API. Sync after training new models."
        actions={
          canSync ? (
            <Button size="sm" variant="outline" onClick={runSync} disabled={sync.isPending}>
              {sync.isPending ? <Loader2 aria-hidden className="animate-spin" /> : <RefreshCw aria-hidden />}
              Sync models
            </Button>
          ) : null
        }
      >
        {models.isLoading ? (
          <LoadingRows />
        ) : models.isError ? (
          <ErrorState error={models.error} onRetry={() => models.refetch()} />
        ) : !models.data?.length ? (
          <EmptyState icon={Boxes} title="No models registered" />
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="pl-4">Task</TableHead>
                  <TableHead>Version</TableHead>
                  <TableHead>Model</TableHead>
                  <TableHead>Trained</TableHead>
                  <TableHead>Stage</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="pr-4">Artifacts</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {models.data.map((model) => (
                  <TableRow key={model.id}>
                    <TableCell className="pl-4 font-mono text-xs">{model.task}</TableCell>
                    <TableCell className="font-mono text-xs">{model.version}</TableCell>
                    <TableCell>{humanize(model.selected_model)}</TableCell>
                    <TableCell className="text-xs">
                      <Timestamp value={model.trained_at} />
                    </TableCell>
                    <TableCell className="text-xs">{humanize(model.stage)}</TableCell>
                    <TableCell className="text-xs">{model.is_active ? "Serving" : "Inactive"}</TableCell>
                    <TableCell className="pr-4">
                      <StatusLine ok={model.artifacts_ok} label={model.artifacts_ok ? "Verified" : "Failed verification"} inline />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </Section>
    </>
  );
}

const RUN_TONES: Record<string, string> = {
  succeeded: "var(--status-good)",
  skipped: "var(--muted-foreground)",
  pending: "var(--status-warning)",
  failed: "var(--status-critical)",
};

/** Whether n8n automation is on, its delivery backlog, and its latest decisions. */
function AutomationStatusSection() {
  const status = useAutomationStatus(true);
  const runs = useAutomationRuns(true);
  return (
    <Section
      title="Maintenance automation"
      description="Risk events are delivered to n8n, which opens tickets, recommends inspections, plans maintenance and sends notifications."
    >
      {status.isLoading ? (
        <LoadingRows rows={2} />
      ) : status.isError || !status.data ? (
        <ErrorState error={status.error} onRetry={() => status.refetch()} />
      ) : (
        <div className="space-y-4 p-4">
          <ul className="grid gap-1.5 text-sm sm:grid-cols-2">
            <StatusLine ok={status.data.enabled} label={status.data.enabled ? "Event delivery enabled" : "Event delivery disabled"} />
            <StatusLine ok={status.data.delivery_configured} label={status.data.delivery_configured ? "n8n webhook configured" : "n8n webhook not configured"} />
            <StatusLine ok={status.data.api_key_configured} label={status.data.api_key_configured ? "Automation API key set" : "Automation API key missing"} />
            <StatusLine ok={(status.data.outbox.dead ?? 0) === 0} label={`${formatInteger(status.data.outbox.dead ?? 0)} undeliverable events`} />
          </ul>
          <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <div>
              <dt className="text-xs text-muted-foreground">Tickets opened by</dt>
              <dd className="font-medium">{status.data.ticket_mode === "n8n" ? "n8n workflows" : "the API"}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Waiting for delivery</dt>
              <dd className="tabular font-medium">{formatInteger(status.data.outbox.pending ?? 0)}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Delivered</dt>
              <dd className="tabular font-medium">{formatInteger(status.data.outbox.delivered ?? 0)}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted-foreground">Last delivery</dt>
              <dd className="text-sm">
                <Timestamp value={status.data.last_delivered_at} />
              </dd>
            </div>
          </dl>
        </div>
      )}
      {runs.isLoading ? (
        <LoadingRows rows={3} />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => runs.refetch()} />
      ) : !runs.data?.items.length ? (
        <EmptyState icon={Workflow} title="No automation runs yet" description="Runs appear when n8n acts on an event or a schedule." />
      ) : (
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="pl-4">When</TableHead>
                <TableHead>Workflow</TableHead>
                <TableHead>Action</TableHead>
                <TableHead>Result</TableHead>
                <TableHead className="pr-4">Notified</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {runs.data.items.map((run) => (
                <TableRow key={run.id}>
                  <TableCell className="pl-4 text-xs">
                    <Timestamp value={run.updated_at} />
                  </TableCell>
                  <TableCell className="text-sm">
                    <span className="block">{run.workflow.replace(/^PredMaint - /, "")}</span>
                    <span className="block font-mono text-[11px] text-muted-foreground">{run.idempotency_key}</span>
                  </TableCell>
                  <TableCell className="text-sm">{humanize(run.action ?? "—")}</TableCell>
                  <TableCell className="text-sm">
                    <span className="inline-flex items-center gap-1.5">
                      <span aria-hidden className="size-2 rounded-full" style={{ background: RUN_TONES[run.status] }} />
                      {humanize(run.status)}
                    </span>
                    {run.error ? <span className="block max-w-xs truncate text-xs text-muted-foreground" title={run.error}>{run.error}</span> : null}
                  </TableCell>
                  <TableCell className="pr-4 text-sm">{run.notified ? "Yes" : "—"}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </Section>
  );
}

function StatusLine({ ok, label, inline }: { ok: boolean; label: string; inline?: boolean }) {
  const Icon = ok ? CheckCircle2 : XCircle;
  const content = (
    <span className="inline-flex items-center gap-2 text-sm">
      <Icon aria-hidden className="size-4" style={{ color: ok ? "var(--status-good)" : "var(--status-critical)" }} />
      {label}
      <span className="sr-only">{ok ? "OK" : "problem"}</span>
    </span>
  );
  return inline ? content : <li>{content}</li>;
}

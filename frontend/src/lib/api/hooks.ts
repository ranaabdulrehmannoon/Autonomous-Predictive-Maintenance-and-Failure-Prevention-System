"use client";

/**
 * TanStack Query hooks for every endpoint the dashboard uses.
 *
 * Query keys start with a resource name (`machines`, `tickets`, ...), so live
 * events can invalidate exactly the data they affect (see `lib/live.tsx`).
 */
import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryKey,
} from "@tanstack/react-query";

import { api, API_PREFIX, API_URL, type QueryValue } from "@/lib/api/client";
import type {
  Activity,
  AnalyticsOverview,
  AutomationRun,
  AutomationStatus,
  AnomalyEvent,
  AuditLog,
  BaselineReport,
  DashboardSummary,
  DriftReportBrief,
  DriftReportDetail,
  EvaluationReport,
  ExperimentRun,
  FailurePrediction,
  HealthAssessment,
  LifecycleChange,
  Machine,
  MachineCreate,
  MachineDetail,
  MachineEvent,
  MachineType,
  MachineUpdate,
  MlflowStatus,
  MlopsOverview,
  ModelSync,
  ModelVersion,
  ModelVersionDetail,
  Notification,
  Page,
  PerformanceReport,
  PredictionOutcome,
  Readiness,
  RetrainingRun,
  RulAccuracy,
  RulPrediction,
  Schedule,
  SensorReading,
  StreamStatus,
  TaskLifecycle,
  Ticket,
  TicketDetail,
  TicketPriority,
  TicketStatus,
  User,
  UserBrief,
} from "@/lib/api/types";

export type Filters = Record<string, QueryValue>;

/** Remove empty filters so cache keys stay stable. */
function clean(filters: Filters): Filters {
  return Object.fromEntries(
    Object.entries(filters).filter(([, value]) => value !== undefined && value !== null && value !== ""),
  );
}

function usePage<T>(key: string, path: string, filters: Filters, options: { enabled?: boolean; refetchInterval?: number } = {}) {
  const query = clean(filters);
  return useQuery({
    queryKey: [key, "list", path, query] as QueryKey,
    queryFn: ({ signal }) => api<Page<T>>(path, { query, signal }),
    placeholderData: keepPreviousData,
    ...options,
  });
}

// --- dashboard and analytics -------------------------------------------------------

export function useDashboardSummary() {
  return useQuery({
    queryKey: ["dashboard", "summary"],
    queryFn: ({ signal }) => api<DashboardSummary>("/dashboard/summary", { signal }),
    refetchInterval: 60_000, // safety net; live events refresh it sooner
  });
}

export function useAnalytics(days: number) {
  return useQuery({
    queryKey: ["analytics", days],
    queryFn: ({ signal }) => api<AnalyticsOverview>("/analytics/overview", { query: { days }, signal }),
  });
}

export function useReadiness() {
  return useQuery({
    queryKey: ["system", "ready"],
    // A 503 still carries the readiness body; surface it rather than an error.
    queryFn: async ({ signal }) => {
      const response = await fetch(`${API_URL}${API_PREFIX}/health/ready`, { signal, cache: "no-store" });
      return (await response.json()) as Readiness;
    },
    refetchInterval: 30_000,
  });
}

// --- machines ----------------------------------------------------------------------

export function useMachineTypes() {
  return useQuery({
    queryKey: ["machine-types"],
    queryFn: ({ signal }) => api<MachineType[]>("/machine-types", { signal }),
    staleTime: 5 * 60_000,
  });
}

export function useMachines(filters: Filters) {
  return usePage<Machine>("machines", "/machines", filters);
}

export function useMachine(id: number | undefined) {
  return useQuery({
    queryKey: ["machines", "detail", id],
    queryFn: ({ signal }) => api<MachineDetail>(`/machines/${id}`, { signal }),
    enabled: id !== undefined && Number.isFinite(id),
  });
}

export function useReadingSeries(machineId: number | undefined, limit = 300) {
  return useQuery({
    queryKey: ["readings", "series", machineId, limit],
    queryFn: ({ signal }) =>
      api<SensorReading[]>(`/machines/${machineId}/sensor-readings/series`, { query: { limit }, signal }),
    enabled: machineId !== undefined,
  });
}

export function useHealthHistory(machineId: number | undefined, filters: Filters) {
  return usePage<HealthAssessment>("assessments", `/machines/${machineId}/health-history`, filters, {
    enabled: machineId !== undefined,
  });
}

export function useCreateMachine() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: MachineCreate) => api<Machine>("/machines", { json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["machines"] }),
  });
}

export function useUpdateMachine(id: number) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: MachineUpdate) => api<Machine>(`/machines/${id}`, { method: "PATCH", json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["machines"] }),
  });
}

export function useSetMachineActive(id: number) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (active: boolean) =>
      api<Machine>(`/machines/${id}/${active ? "activate" : "deactivate"}`, { method: "POST" }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["machines"] });
      client.invalidateQueries({ queryKey: ["dashboard"] });
    },
  });
}

export function useCreateMachineType() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { code: string; name: string; description?: string | null; monitoring_profile: string; cmapss_subset?: string | null }) =>
      api<MachineType>("/machine-types", { json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["machine-types"] }),
  });
}

// --- predictions -------------------------------------------------------------------

export function useFailurePredictions(filters: Filters) {
  return usePage<FailurePrediction>("predictions", "/predictions/failure", filters);
}

export function useAnomalyHistory(filters: Filters) {
  return usePage<AnomalyEvent>("predictions", "/predictions/anomaly", filters);
}

export function useRulPredictions(filters: Filters) {
  return usePage<RulPrediction>("predictions", "/predictions/rul", filters);
}

export function useRulAccuracy(machineId: number | undefined) {
  return useQuery({
    queryKey: ["predictions", "rul-accuracy", machineId ?? "all"],
    queryFn: ({ signal }) =>
      api<RulAccuracy>("/predictions/rul/accuracy", { query: { machine_id: machineId, limit: 5000 }, signal }),
  });
}

export function useModels() {
  return useQuery({
    queryKey: ["models"],
    queryFn: ({ signal }) => api<ModelVersion[]>("/models", { signal }),
    staleTime: 5 * 60_000,
  });
}

export function useModel(id: number | undefined) {
  return useQuery({
    queryKey: ["models", id],
    queryFn: ({ signal }) => api<ModelVersionDetail>(`/models/${id}`, { signal }),
    enabled: id !== undefined,
    staleTime: 5 * 60_000,
  });
}

export function useSyncModels() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => api<ModelSync>("/models/sync", { method: "POST" }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["models"] }),
  });
}

// --- events, notifications, audit --------------------------------------------------

export function useEvents(filters: Filters) {
  return usePage<MachineEvent>("events", "/events", filters);
}

export function useNotifications(filters: Filters) {
  return usePage<Notification>("notifications", "/notifications", filters);
}

export function useUnreadCount() {
  return useQuery({
    queryKey: ["notifications", "unread"],
    queryFn: ({ signal }) => api<{ unread: number }>("/notifications/unread-count", { signal }),
    refetchInterval: 60_000,
  });
}

export function useMarkNotificationRead() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => api<Notification>(`/notifications/${id}/read`, { method: "POST" }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["notifications"] }),
  });
}

export function useMarkAllRead() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => api<{ marked_read: number }>("/notifications/read-all", { method: "POST" }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["notifications"] }),
  });
}

export function useStreamStatus(enabled: boolean) {
  return useQuery({
    queryKey: ["system", "stream"],
    queryFn: ({ signal }) => api<StreamStatus>("/stream/status", { signal }),
    enabled,
    refetchInterval: 15_000,
  });
}

export function useAutomationStatus(enabled: boolean) {
  return useQuery({
    queryKey: ["system", "automation"],
    queryFn: ({ signal }) => api<AutomationStatus>("/automation/status", { signal }),
    enabled,
    refetchInterval: 15_000,
  });
}

export function useAutomationRuns(enabled: boolean) {
  return useQuery({
    queryKey: ["system", "automation", "runs"],
    queryFn: ({ signal }) => api<Page<AutomationRun>>("/automation/runs", { query: { page_size: 10 }, signal }),
    enabled,
    refetchInterval: 15_000,
  });
}

// --- maintenance -------------------------------------------------------------------

export function useTickets(filters: Filters) {
  return usePage<Ticket>("tickets", "/maintenance/tickets", filters);
}

export function useTicket(id: number | undefined) {
  return useQuery({
    queryKey: ["tickets", "detail", id],
    queryFn: ({ signal }) => api<TicketDetail>(`/maintenance/tickets/${id}`, { signal }),
    enabled: id !== undefined,
  });
}

export function useTicketAudit(id: number | undefined, enabled: boolean) {
  return useQuery({
    queryKey: ["tickets", "audit", id],
    queryFn: ({ signal }) =>
      api<Page<AuditLog>>(`/maintenance/tickets/${id}/audit-trail`, { query: { page_size: 100 }, signal }),
    enabled: enabled && id !== undefined,
  });
}

export function useAssignableUsers(enabled: boolean) {
  return useQuery({
    queryKey: ["users", "assignable"],
    queryFn: ({ signal }) => api<UserBrief[]>("/users/assignable", { signal }),
    enabled,
    staleTime: 5 * 60_000,
  });
}

function useTicketMutation<TBody, TResult = Ticket>(request: (body: TBody) => Promise<TResult>) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: request,
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["tickets"] });
      client.invalidateQueries({ queryKey: ["dashboard"] });
      client.invalidateQueries({ queryKey: ["machines"] });
    },
  });
}

export function useCreateTicket() {
  return useTicketMutation(
    (body: { machine_id: number; title: string; description?: string | null; priority: TicketPriority; due_at?: string | null; assigned_to_id?: number | null }) =>
      api<Ticket>("/maintenance/tickets", { json: body }),
  );
}

export function useUpdateTicket(id: number) {
  return useTicketMutation((body: { title?: string; description?: string | null; priority?: TicketPriority; due_at?: string | null }) =>
    api<Ticket>(`/maintenance/tickets/${id}`, { method: "PATCH", json: body }),
  );
}

export function useChangeTicketStatus(id: number) {
  return useTicketMutation((body: { status: TicketStatus; note?: string | null }) =>
    api<Ticket>(`/maintenance/tickets/${id}/status`, { json: body }),
  );
}

export function useAssignTicket(id: number) {
  return useTicketMutation((body: { assigned_to_id: number | null }) =>
    api<Ticket>(`/maintenance/tickets/${id}/assign`, { json: body }),
  );
}

export function useAddActivity(id: number) {
  return useTicketMutation((body: { activity_type: string; description: string; performed_at?: string | null }) =>
    api<Activity>(`/maintenance/tickets/${id}/activities`, { json: body }),
  );
}

export function useSchedules(filters: Filters) {
  return usePage<Schedule>("schedules", "/maintenance/schedules", filters);
}

function useScheduleMutation<TBody>(request: (body: TBody) => Promise<Schedule>) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: request,
    onSuccess: () => client.invalidateQueries({ queryKey: ["schedules"] }),
  });
}

export function useCreateSchedule() {
  return useScheduleMutation(
    (body: { machine_id: number; title: string; description?: string | null; schedule_type: string; interval_days?: number | null; next_due_at: string }) =>
      api<Schedule>("/maintenance/schedules", { json: body }),
  );
}

export function useCompleteSchedule() {
  return useScheduleMutation((body: { id: number; note?: string | null }) =>
    api<Schedule>(`/maintenance/schedules/${body.id}/complete`, { json: { note: body.note ?? null } }),
  );
}

export function useUpdateSchedule() {
  return useScheduleMutation((body: { id: number; is_active?: boolean }) =>
    api<Schedule>(`/maintenance/schedules/${body.id}`, { method: "PATCH", json: { is_active: body.is_active } }),
  );
}

// --- account -----------------------------------------------------------------------

export function useUpdateProfile() {
  return useMutation({
    mutationFn: (body: { full_name: string }) => api<User>("/auth/me", { method: "PATCH", json: body }),
  });
}

export function useChangePassword() {
  return useMutation({
    mutationFn: (body: { current_password: string; new_password: string }) =>
      api<void>("/auth/me/password", { json: body }),
  });
}

// --- MLOps & model lifecycle -------------------------------------------------------

export function useMlopsOverview() {
  return useQuery({
    queryKey: ["mlops", "overview"],
    queryFn: ({ signal }) => api<MlopsOverview>("/mlops/overview", { signal }),
    refetchInterval: 30_000,
  });
}

export function useMlflowStatus() {
  return useQuery({
    queryKey: ["mlops", "mlflow", "status"],
    queryFn: ({ signal }) => api<MlflowStatus>("/mlops/mlflow/status", { signal }),
    refetchInterval: 30_000,
  });
}

export function useMlflowExperiments(task: string | undefined, enabled = true) {
  return useQuery({
    queryKey: ["mlops", "mlflow", "experiments", task ?? "all"],
    queryFn: ({ signal }) =>
      api<ExperimentRun[]>("/mlops/mlflow/experiments", {
        query: { task, limit: 50 },
        signal,
      }),
    enabled,
  });
}

export function useTaskLifecycle(task: string | undefined) {
  return useQuery({
    queryKey: ["mlops", "lifecycle", task],
    queryFn: ({ signal }) => api<TaskLifecycle>(`/mlops/tasks/${task}/lifecycle`, { signal }),
    enabled: Boolean(task),
  });
}

export function useTaskEvaluations(task: string | undefined) {
  return useQuery({
    queryKey: ["mlops", "evaluations", task],
    queryFn: ({ signal }) => api<EvaluationReport[]>(`/mlops/tasks/${task}/evaluations`, { signal }),
    enabled: Boolean(task),
  });
}

export function useEvaluateCandidate(task: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { version: string }) =>
      api<EvaluationReport>(`/mlops/tasks/${task}/evaluate`, { method: "POST", json: body }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["mlops"] });
      client.invalidateQueries({ queryKey: ["models"] });
    },
  });
}

export function usePromoteModel(task: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { version: string; reason: string; evaluation_id?: string | null }) =>
      api<LifecycleChange>(`/mlops/tasks/${task}/promote`, { method: "POST", json: body }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["mlops"] });
      client.invalidateQueries({ queryKey: ["models"] });
      client.invalidateQueries({ queryKey: ["system"] });
    },
  });
}

export function useRollbackModel(task: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { to?: string | null; reason: string }) =>
      api<LifecycleChange>(`/mlops/tasks/${task}/rollback`, { method: "POST", json: body }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["mlops"] });
      client.invalidateQueries({ queryKey: ["models"] });
      client.invalidateQueries({ queryKey: ["system"] });
    },
  });
}

export function useDriftHistory(filters: Filters, enabled = true) {
  return usePage<DriftReportBrief>("mlops", "/mlops/drift", filters, { enabled });
}

export function useDriftReport(id: number | undefined) {
  return useQuery({
    queryKey: ["mlops", "drift", id],
    queryFn: ({ signal }) => api<DriftReportDetail>(`/mlops/drift/${id}`, { signal }),
    enabled: id !== undefined,
  });
}

export function useCheckDrift() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { scope?: string | null; window_hours?: number | null; machine_ids?: number[] | null }) =>
      api<DriftReportDetail[]>("/mlops/drift/check", { method: "POST", json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["mlops"] }),
  });
}

export function useCaptureBaseline() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { scope?: "ai4i"; window_hours?: number | null }) =>
      api<BaselineReport>("/mlops/drift/baseline", { method: "POST", json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["mlops"] }),
  });
}

export function useModelPerformance(windowDays?: number, enabled = true) {
  return useQuery({
    queryKey: ["mlops", "performance", windowDays ?? "all"],
    queryFn: ({ signal }) =>
      api<PerformanceReport>("/mlops/performance", {
        query: { window_days: windowDays },
        signal,
      }),
    enabled,
  });
}

export function useOutcomes(filters: Filters, enabled = true) {
  return usePage<PredictionOutcome>("mlops", "/mlops/outcomes", filters, { enabled });
}

export function useRecordOutcome() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: {
      failure_prediction_id: number;
      failure_occurred: boolean;
      failure_mode?: "twf" | "hdf" | "pwf" | "osf" | "rnf" | null;
      notes?: string | null;
    }) => api<PredictionOutcome>("/mlops/outcomes", { method: "POST", json: body }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["mlops"] }),
  });
}

export function useRetrainingRuns(filters: Filters, enabled = true) {
  return usePage<RetrainingRun>("mlops", "/mlops/retraining", filters, {
    enabled,
    refetchInterval: 15_000,
  });
}

export function useRequestRetraining() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: {
      task: string;
      reason: string;
      include_labels?: boolean;
      overrides?: Record<string, Record<string, unknown>>;
      run_now?: boolean;
    }) => api<RetrainingRun>("/mlops/retraining", { method: "POST", json: body }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ["mlops"] });
      client.invalidateQueries({ queryKey: ["models"] });
    },
  });
}


/**
 * Types of the API, derived from the generated OpenAPI schema (`schema.d.ts`).
 * Regenerate with `uv run python scripts/export_openapi.py` (repo root) and
 * `npm run api:types` after an endpoint changes; never edit `schema.d.ts`.
 */
import type { components } from "./schema";

type S = components["schemas"];

export type User = S["UserOut"];
export type UserBrief = S["UserBrief"];
export type UserRole = S["UserRole"];
export type TokenOut = S["TokenOut"];

export type MachineType = S["MachineTypeOut"];
export type Machine = S["MachineOut"];
export type MachineDetail = S["MachineDetail"];
export type MachineCreate = S["MachineCreate"];
export type MachineUpdate = S["MachineUpdate"];
export type MonitoringProfile = S["MonitoringProfile"];
export type RiskLevel = S["RiskLevel"];
export type MachineCriticality = S["MachineCriticality"];

export type SensorReading = S["SensorReadingOut"];
export type HealthAssessment = S["HealthAssessmentOut"];
export type FailurePrediction = S["FailurePredictionOut"];
export type AnomalyEvent = S["AnomalyEventOut"];
export type RulPrediction = S["RulPredictionOut"];
export type RulAccuracy = S["RulAccuracy"];
export type RulAccuracyPoint = S["RulAccuracyPoint"];
export type ModelVersion = S["ModelVersionOut"];
export type ModelVersionDetail = S["ModelVersionDetail"];
export type ModelSync = S["ModelSyncOut"];

export type Ticket = S["TicketOut"];
export type TicketDetail = S["TicketDetail"];
export type TicketStatus = S["TicketStatus"];
export type TicketPriority = S["TicketPriority"];
export type TicketSource = S["TicketSource"];
export type Activity = S["ActivityOut"];
export type Schedule = S["ScheduleOut"];
export type ScheduleType = S["ScheduleType"];
export type ScheduleOrigin = S["ScheduleOrigin"];

export type MachineEvent = S["EventOut"];
export type EventType = S["EventType"];
export type Severity = S["NotificationSeverity"];
export type Notification = S["NotificationOut"];
export type AuditLog = S["AuditLogOut"];

export type DashboardSummary = S["DashboardSummary"];
export type AnalyticsOverview = S["AnalyticsOverview"];
export type DailyAnalytics = S["DailyAnalytics"];
export type MachinePerformance = S["MachinePerformance"];
export type StreamStatus = S["StreamStatusOut"];
export type Readiness = S["HealthOut"];
export type AutomationStatus = S["AutomationStatusOut"];
export type AutomationRun = S["AutomationRunOut"];
export type AutomationRunStatus = S["AutomationRunStatus"];

export type MlopsOverview = S["MlopsOverviewOut"];
export type TaskOverview = S["TaskOverviewOut"];
export type MlflowStatus = S["MlflowStatusOut"];
export type ExperimentRun = S["ExperimentRunOut"];
export type TaskLifecycle = S["TaskLifecycleOut"];
export type ModelVersionStage = S["ModelVersionStageOut"];
export type LifecycleEvent = S["LifecycleEventOut"];
export type LifecycleChange = S["LifecycleChangeOut"];
export type EvaluationSummary = S["EvaluationSummaryOut"];
export type EvaluationReport = S["EvaluationOut"];
export type EvaluationCheck = S["EvaluationCheckOut"];
export type DriftStatus = S["DriftStatus"];
export type DriftReportBrief = S["DriftReportBrief"];
export type DriftReportDetail = S["DriftReportOut"];
export type DriftFeatureBrief = S["DriftFeatureBrief"];
export type BaselineReport = S["BaselineOut"];
export type PredictionOutcome = S["OutcomeOut"];
export type LabelOrigin = S["LabelOrigin"];
export type PerformanceReport = S["PerformanceOut"];
export type ClassificationPerformance = S["ClassificationPerformanceOut"];
export type RulPerformance = S["RulPerformanceOut"];
export type RetrainingRun = S["RetrainingRunOut"];
export type RetrainingStatus = S["RetrainingStatus"];
export type RetrainingOutcome = S["RetrainingOutcome"];
export type RetrainingTrigger = S["RetrainingTrigger"];

/** One page of a list endpoint. */
export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  pages: number;
}

/** A model explanation factor, as stored in `top_factors`. */
export interface FeatureFactor {
  feature: string;
  description: string;
  attribution: number;
  abs_attribution: number;
  direction: string;
  feature_value: number;
}

/** An anomaly deviation, as stored in `top_deviating_features`. */
export interface DeviationFactor {
  feature: string;
  description: string;
  abs_z_score: number;
  signed_z_score: number;
  feature_value: number;
}

/** Messages on the live event WebSocket (`/api/v1/ws/events`). */
export interface LiveEvent {
  type: "event";
  id: number;
  event_type: EventType;
  severity: Severity;
  machine_id: number;
  machine: string;
  title: string;
  message: string;
  payload: Record<string, unknown>;
  health_assessment_id: number | null;
  sensor_reading_id: number | null;
  created_at: string;
  replayed?: boolean;
}

export interface LiveReading {
  type: "reading";
  machine_id: number;
  machine: string;
  reading_id: number;
  recorded_at: string;
  cycle: number | null;
  source: S["ReadingSource"];
  values: Record<string, number | string>;
  risk_level: RiskLevel | null;
  inference: (Record<string, unknown> & { reason: string; risk_level?: RiskLevel }) | null;
}

export type LiveMessage =
  | LiveEvent
  | LiveReading
  | { type: "ready"; machine_ids: number[] | null; readings: boolean }
  | { type: "pong" }
  | { type: "error"; code: string; message: string };

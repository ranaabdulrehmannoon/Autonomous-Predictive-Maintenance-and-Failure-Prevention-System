"use client";

import { Boxes } from "lucide-react";
import Link from "next/link";

import { InfoTip, Section, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingRows } from "@/components/states";
import { useMachines, useModels } from "@/lib/api/hooks";
import type { Machine, ModelVersion } from "@/lib/api/types";
import { formatNumber, formatPercent, humanize } from "@/lib/format";

/** Maps machine ids to machines, for tables of predictions (which carry only the id). */
export function useMachineLookup(): Map<number, Machine> {
  const page = useMachines({ page_size: 100, sort: "asset_tag" }).data;
  return new Map((page?.items ?? []).map((machine) => [machine.id, machine]));
}

export function MachineLink({ id, lookup }: { id: number; lookup: Map<number, Machine> }) {
  const machine = lookup.get(id);
  return (
    <Link href={`/machines/${id}`} className="font-mono text-xs hover:underline focus-visible:underline focus-visible:outline-none">
      {machine?.asset_tag ?? `#${id}`}
    </Link>
  );
}

type Metrics = Record<string, unknown>;

function metric(metrics: Metrics | undefined, key: string): number | undefined {
  const value = metrics?.[key];
  return typeof value === "number" ? value : undefined;
}

function Metric({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="space-y-0.5">
      <dt className="flex items-center gap-1 text-xs text-muted-foreground">
        {label}
        {hint ? <InfoTip>{hint}</InfoTip> : null}
      </dt>
      <dd className="tabular text-sm font-medium">{value}</dd>
    </div>
  );
}

function ClassifierMetrics({ test }: { test: Metrics | undefined }) {
  return (
    <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
      <Metric label="ROC AUC" value={formatNumber(metric(test, "roc_auc"), 3)} hint="Ranking quality across all thresholds; 0.5 is chance, 1 is perfect." />
      <Metric label="PR AUC" value={formatNumber(metric(test, "pr_auc"), 3)} hint="Precision-recall area: the informative measure when failures are rare." />
      <Metric label="Recall" value={formatPercent(metric(test, "recall"))} hint="Share of real failures in the test set that the model flagged." />
      <Metric label="Precision" value={formatPercent(metric(test, "precision"))} hint="Share of flagged cases that were real failures." />
      <Metric label="F1" value={formatNumber(metric(test, "f1"), 3)} />
      <Metric label="Test samples" value={`${metric(test, "samples") ?? "—"} (${metric(test, "positives") ?? "—"} failures)`} />
    </dl>
  );
}

function RegressionMetrics({ test }: { test: Metrics | undefined }) {
  const critical = test?.critical_rul_le_30 as Metrics | undefined;
  return (
    <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
      <Metric label="RMSE" value={`${formatNumber(metric(test, "rmse"), 1)} cycles`} hint="Root-mean-square error on the test engines (true RUL at their last cycle)." />
      <Metric label="MAE" value={`${formatNumber(metric(test, "mae"), 1)} cycles`} />
      <Metric label="R²" value={formatNumber(metric(test, "r2"), 3)} />
      <Metric label="RMSE near failure" value={`${formatNumber(metric(critical, "rmse"), 1)} cycles`} hint="Error on test engines with true RUL of 30 cycles or less, where accuracy matters most." />
      <Metric label="Late predictions" value={formatPercent(metric(test, "late_prediction_share"), 0)} hint="Share of predictions above the true RUL (optimistic, the riskier direction)." />
      <Metric label="Test engines" value={String(metric(test, "samples") ?? "—")} />
    </dl>
  );
}

export function ModelCard({ model }: { model: ModelVersion }) {
  const test = (model.metrics as { test?: Metrics }).test;
  const classifier = model.task === "ai4i";
  return (
    <div className="space-y-3 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-sm font-medium">{classifier ? "Failure classifier and anomaly detector" : `RUL model, C-MAPSS ${model.task.replace("cmapss_", "").toUpperCase()}`}</p>
          <p className="font-mono text-xs text-muted-foreground">
            {model.task} @ {model.version}
          </p>
        </div>
        <span className="rounded-md border border-border px-2 py-0.5 text-xs">{humanize(model.selected_model)}</span>
      </div>
      <p className="text-xs text-muted-foreground">
        Trained <Timestamp value={model.trained_at} /> on the {classifier ? "synthetic AI4I 2020" : "simulated NASA C-MAPSS"} dataset (version{" "}
        <span className="font-mono">{model.dataset_version}</span>).
        {model.artifacts_ok ? "" : " Artifact verification failed."}
      </p>
      {classifier ? <ClassifierMetrics test={test} /> : <RegressionMetrics test={test} />}
      <p className="text-xs text-muted-foreground">Metrics are from the held-out test split at training time, not from live data.</p>
    </div>
  );
}

/** The active model(s) for a task prefix, e.g. "ai4i" or "cmapss". */
export function ActiveModels({ taskPrefix, title }: { taskPrefix: string; title: string }) {
  const models = useModels();
  const active = (models.data ?? []).filter((model) => model.is_active && model.task.startsWith(taskPrefix));
  return (
    <Section title={title} description="The model versions currently serving predictions">
      {models.isLoading ? (
        <LoadingRows rows={3} />
      ) : models.isError ? (
        <ErrorState error={models.error} onRetry={() => models.refetch()} />
      ) : !active.length ? (
        <EmptyState icon={Boxes} title="No trained model is registered" description="Train the models with predmaint-train, then sync them on the Settings page." />
      ) : (
        <div className="divide-y divide-border">
          {active.map((model) => (
            <ModelCard key={model.id} model={model} />
          ))}
        </div>
      )}
    </Section>
  );
}

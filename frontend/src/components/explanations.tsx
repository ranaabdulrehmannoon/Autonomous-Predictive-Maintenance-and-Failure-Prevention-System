"use client";

import { FactorBars } from "@/components/charts";
import type { DeviationFactor, FeatureFactor } from "@/lib/api/types";
import { formatNumber, sensorLabel } from "@/lib/format";

/** The inputs that pushed a model's output up or down most, as returned by the API. */
export function FactorExplanation({ factors, kind }: { factors: unknown; kind: "failure" | "rul" }) {
  const list = (Array.isArray(factors) ? factors : []) as FeatureFactor[];
  if (!list.length) return <p className="p-4 text-sm text-muted-foreground">No explanation was stored with this prediction.</p>;
  return (
    <div className="space-y-2 p-3">
      <FactorBars
        ariaLabel="Contributing factors"
        valueLabel="Attribution"
        factors={list.map((factor) => ({
          label: sensorLabel(factor.feature),
          value: factor.attribution,
          detail: `${factor.description} · value ${formatNumber(factor.feature_value, 2)}`,
        }))}
      />
      <p className="px-1 text-xs leading-relaxed text-muted-foreground">
        {kind === "failure"
          ? "Red bars pushed the failure probability up, blue bars pushed it down."
          : "Red bars pushed the predicted remaining life up, blue bars pushed it down."}{" "}
        Attributions explain the model&apos;s behaviour, not physical cause and effect.
      </p>
    </div>
  );
}

/** How far each input sits from normal operation, for an anomaly score. */
export function DeviationExplanation({ deviations }: { deviations: unknown }) {
  const list = (Array.isArray(deviations) ? deviations : []) as DeviationFactor[];
  if (!list.length) return <p className="p-4 text-sm text-muted-foreground">No deviation details were stored.</p>;
  return (
    <div className="space-y-2 p-3">
      <FactorBars
        ariaLabel="Most deviating inputs"
        valueLabel="Standard deviations from normal"
        factors={list.map((item) => ({
          label: sensorLabel(item.feature),
          value: item.signed_z_score,
          detail: `${item.description} · value ${formatNumber(item.feature_value, 2)}`,
        }))}
      />
      <p className="px-1 text-xs leading-relaxed text-muted-foreground">
        Distance of each input from its typical value in standard deviations (above normal in red, below in blue).
      </p>
    </div>
  );
}

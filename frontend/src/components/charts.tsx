"use client";

/**
 * Chart building blocks on Recharts via shadcn's ChartContainer.
 *
 * Rules applied throughout: one y-axis per chart (series with different units
 * get separate charts), thin 2px lines, recessive solid hairline grid, a
 * legend whenever there are two or more series, a crosshair tooltip on every
 * time series, and categorical colours taken in a fixed order.
 */
import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";

import {
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { formatDateTime, formatNumber, formatShortDay, formatTime } from "@/lib/format";
import { cn } from "@/lib/utils";

export const SERIES_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)"];

const AXIS = { stroke: "var(--chart-axis)", fontSize: 11, tickLine: false, axisLine: false } as const;

export interface SeriesSpec {
  key: string;
  label: string;
  color?: string;
}

export interface ReferenceSpec {
  y: number;
  label: string;
  color: string;
}

export interface TimePoint {
  /** Epoch milliseconds. */
  t: number;
  [series: string]: number | null | undefined;
}

function timeTick(range: number) {
  // Under two days, show clock time; otherwise the day.
  return (value: number) => (range < 2 * 86_400_000 ? formatTime(new Date(value)) : formatShortDay(new Date(value)));
}

export function TimeSeriesChart({
  data,
  series,
  unit,
  digits = 1,
  references = [],
  domain,
  className,
  ariaLabel,
  height = 240,
  xKind = "time",
  xLabel = "Cycle",
}: {
  data: TimePoint[];
  series: SeriesSpec[];
  unit?: string;
  digits?: number;
  references?: ReferenceSpec[];
  domain?: [number | "auto" | "dataMin" | "dataMax", number | "auto" | "dataMin" | "dataMax"];
  className?: string;
  ariaLabel: string;
  height?: number;
  /** "time": `t` is epoch milliseconds. "number": `t` is a count such as an engine cycle. */
  xKind?: "time" | "number";
  xLabel?: string;
}) {
  const config = useMemo<ChartConfig>(
    () =>
      Object.fromEntries(
        series.map((spec, index) => [spec.key, { label: spec.label, color: spec.color ?? SERIES_COLORS[index % SERIES_COLORS.length] }]),
      ),
    [series],
  );
  const range = data.length > 1 ? data[data.length - 1].t - data[0].t : 0;
  const format = (value: number) => `${formatNumber(value, digits)}${unit ? ` ${unit}` : ""}`;

  return (
    <figure aria-label={ariaLabel} className={cn("w-full", className)}>
      <ChartContainer config={config} className="aspect-auto w-full" style={{ height }}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }} accessibilityLayer>
          <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
          <XAxis
            dataKey="t"
            type="number"
            scale={xKind === "time" ? "time" : "linear"}
            domain={["dataMin", "dataMax"]}
            tickFormatter={xKind === "time" ? timeTick(range) : (value: number) => formatNumber(value, 0)}
            minTickGap={48}
            allowDecimals={false}
            {...AXIS}
          />
          <YAxis
            width={52}
            domain={domain ?? ["auto", "auto"]}
            tickFormatter={(value: number) => formatNumber(value, digits)}
            {...AXIS}
          />
          <ChartTooltip
            cursor={{ stroke: "var(--chart-axis)", strokeWidth: 1 }}
            content={
              <ChartTooltipContent
                labelFormatter={(_, payload) => {
                  const x = Number(payload?.[0]?.payload?.t);
                  return xKind === "time" ? formatDateTime(new Date(x)) : `${xLabel} ${formatNumber(x, 0)}`;
                }}
                formatter={(value, name) => (
                  <div className="flex w-full items-center justify-between gap-4">
                    <span className="flex items-center gap-1.5 text-muted-foreground">
                      <span aria-hidden className="size-2 rounded-sm" style={{ backgroundColor: `var(--color-${String(name)})` }} />
                      {config[String(name)]?.label}
                    </span>
                    <span className="tabular font-medium text-foreground">{format(Number(value))}</span>
                  </div>
                )}
              />
            }
          />
          {series.length > 1 ? <ChartLegend content={<ChartLegendContent />} /> : null}
          {references.map((reference) => (
            <ReferenceLine
              key={reference.label}
              y={reference.y}
              stroke={reference.color}
              strokeWidth={1}
              label={{ value: reference.label, position: "insideTopRight", fill: "var(--chart-axis)", fontSize: 10 }}
            />
          ))}
          {series.map((spec) => (
            <Line
              key={spec.key}
              dataKey={spec.key}
              type="monotone"
              stroke={`var(--color-${spec.key})`}
              strokeWidth={2}
              dot={data.length < 40 ? { r: 2.5, strokeWidth: 0, fill: `var(--color-${spec.key})` } : false}
              activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ChartContainer>
    </figure>
  );
}

export interface StackSpec {
  key: string;
  label: string;
  color: string;
}

/** Daily stacked bars, e.g. assessments per day by risk level. */
export function DailyStackedBars({
  data,
  stacks,
  ariaLabel,
  height = 240,
}: {
  data: Array<{ date: string } & Record<string, number | string>>;
  stacks: StackSpec[];
  ariaLabel: string;
  height?: number;
}) {
  const config = useMemo<ChartConfig>(
    () => Object.fromEntries(stacks.map((stack) => [stack.key, { label: stack.label, color: stack.color }])),
    [stacks],
  );
  return (
    <figure aria-label={ariaLabel} className="w-full">
      <ChartContainer config={config} className="aspect-auto w-full" style={{ height }}>
        <BarChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }} accessibilityLayer>
          <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
          <XAxis dataKey="date" tickFormatter={(value: string) => formatShortDay(value)} minTickGap={24} {...AXIS} />
          <YAxis width={40} allowDecimals={false} {...AXIS} />
          <ChartTooltip cursor={{ fill: "var(--muted)", opacity: 0.4 }} content={<ChartTooltipContent labelFormatter={(value) => formatShortDay(String(value))} />} />
          {stacks.length > 1 ? <ChartLegend content={<ChartLegendContent />} /> : null}
          {stacks.map((stack, index) => (
            <Bar
              key={stack.key}
              dataKey={stack.key}
              stackId="stack"
              fill={`var(--color-${stack.key})`}
              stroke="var(--card)"
              strokeWidth={1}
              radius={index === stacks.length - 1 ? [3, 3, 0, 0] : 0}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ChartContainer>
    </figure>
  );
}

/** Signed horizontal bars: which inputs pushed a prediction up or down. */
export function FactorBars({
  factors,
  ariaLabel,
  valueLabel = "Contribution",
}: {
  factors: Array<{ label: string; value: number; detail?: string }>;
  ariaLabel: string;
  valueLabel?: string;
}) {
  const config: ChartConfig = { value: { label: valueLabel, color: "var(--chart-1)" } };
  const data = factors.map((factor) => ({ ...factor }));
  return (
    <figure aria-label={ariaLabel} className="w-full">
      <ChartContainer config={config} className="aspect-auto w-full" style={{ height: Math.max(120, data.length * 34 + 24) }}>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }} accessibilityLayer>
          <CartesianGrid horizontal={false} stroke="var(--chart-grid)" />
          <XAxis type="number" tickFormatter={(value: number) => formatNumber(value, 2)} {...AXIS} />
          <YAxis type="category" dataKey="label" width={150} {...AXIS} />
          <ReferenceLine x={0} stroke="var(--chart-axis)" />
          <ChartTooltip
            cursor={{ fill: "var(--muted)", opacity: 0.4 }}
            content={
              <ChartTooltipContent
                hideIndicator
                formatter={(value, _name, item) => (
                  <div className="space-y-0.5">
                    <p className="tabular font-medium">
                      {valueLabel}: {formatNumber(Number(value), 3)}
                    </p>
                    {item.payload.detail ? <p className="text-muted-foreground">{item.payload.detail}</p> : null}
                  </div>
                )}
              />
            }
          />
          <Bar dataKey="value" radius={3} isAnimationActive={false} barSize={14}>
            {data.map((entry) => (
              // Diverging poles: blue lowers the prediction, red raises it.
              <Cell key={entry.label} fill={entry.value >= 0 ? "var(--status-critical)" : "var(--chart-1)"} />
            ))}
          </Bar>
        </BarChart>
      </ChartContainer>
    </figure>
  );
}

/** Predicted against true values on one axis (RUL against ground truth). */
export function ComparisonChart({
  data,
  ariaLabel,
  xLabel,
  height = 260,
}: {
  data: Array<{ x: number; predicted: number; actual: number }>;
  ariaLabel: string;
  xLabel: string;
  height?: number;
}) {
  const config: ChartConfig = {
    actual: { label: "True RUL (capped)", color: "var(--chart-3)" },
    predicted: { label: "Predicted RUL", color: "var(--chart-1)" },
  };
  return (
    <figure aria-label={ariaLabel} className="w-full">
      <ChartContainer config={config} className="aspect-auto w-full" style={{ height }}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 16, left: 0 }} accessibilityLayer>
          <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
          <XAxis
            dataKey="x"
            type="number"
            domain={["dataMin", "dataMax"]}
            label={{ value: xLabel, position: "insideBottom", offset: -8, fill: "var(--chart-axis)", fontSize: 11 }}
            {...AXIS}
          />
          <YAxis width={44} {...AXIS} />
          <ChartTooltip cursor={{ stroke: "var(--chart-axis)" }} content={<ChartTooltipContent labelFormatter={(_, payload) => `${xLabel} ${payload?.[0]?.payload?.x}`} />} />
          <ChartLegend content={<ChartLegendContent />} />
          <Line dataKey="actual" type="linear" stroke="var(--color-actual)" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="predicted" type="linear" stroke="var(--color-predicted)" strokeWidth={2} dot={{ r: 2, strokeWidth: 0, fill: "var(--color-predicted)" }} isAnimationActive={false} />
        </LineChart>
      </ChartContainer>
    </figure>
  );
}

/** Horizontal bars for a categorical breakdown, one colour per known category. */
export function CategoryBars({
  data,
  ariaLabel,
  height,
}: {
  data: Array<{ key: string; label: string; value: number; color: string }>;
  ariaLabel: string;
  height?: number;
}) {
  const config: ChartConfig = Object.fromEntries(data.map((item) => [item.key, { label: item.label, color: item.color }]));
  return (
    <figure aria-label={ariaLabel} className="w-full">
      <ChartContainer config={config} className="aspect-auto w-full" style={{ height: height ?? data.length * 36 + 16 }}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 32, bottom: 0, left: 4 }} accessibilityLayer>
          <XAxis type="number" hide allowDecimals={false} />
          <YAxis type="category" dataKey="label" width={110} {...AXIS} />
          <ChartTooltip cursor={{ fill: "var(--muted)", opacity: 0.4 }} content={<ChartTooltipContent hideIndicator nameKey="key" />} />
          <Bar
            dataKey="value"
            radius={3}
            barSize={16}
            isAnimationActive={false}
            label={{ position: "right", fill: "var(--foreground)", fontSize: 11 }}
          >
            {data.map((item) => (
              <Cell key={item.key} fill={item.color} />
            ))}
          </Bar>
        </BarChart>
      </ChartContainer>
    </figure>
  );
}

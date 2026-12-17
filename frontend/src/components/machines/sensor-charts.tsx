"use client";

import { Activity } from "lucide-react";
import { useMemo, useState } from "react";

import { TimeSeriesChart, type ReferenceSpec, type SeriesSpec, type TimePoint } from "@/components/charts";
import { Section, SourceTag, Timestamp } from "@/components/layout";
import { EmptyState, ErrorState, LoadingBlock } from "@/components/states";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useStreamStatus } from "@/lib/api/hooks";
import type { Machine } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatInteger, formatSensor, sensorLabel } from "@/lib/format";
import { useMachineReadings, type MergedReading } from "@/lib/hooks";

interface Limit {
  channel: string;
  direction: string;
  warning: number;
  alarm: number;
}

function points(readings: MergedReading[], keys: string[], xKey: "t" | "cycle"): TimePoint[] {
  return readings
    .filter((reading) => xKey === "t" || reading.cycle !== null)
    .map((reading) => {
      const point: TimePoint = { t: xKey === "t" ? reading.t : Number(reading.cycle) };
      for (const key of keys) {
        const value = reading.values[key];
        point[key] = typeof value === "number" ? value : null;
      }
      return point;
    });
}

function limitLines(limits: Limit[] | undefined, channel: string): ReferenceSpec[] {
  const limit = limits?.find((item) => item.channel === channel);
  if (!limit) return [];
  return [
    { y: limit.warning, label: `Warning ${limit.warning}`, color: "var(--status-warning)" },
    { y: limit.alarm, label: `Alarm ${limit.alarm}`, color: "var(--status-critical)" },
  ];
}

const SNAPSHOT_CHARTS: Array<{ title: string; series: string[]; unit: string; digits: number }> = [
  { title: "Temperature", series: ["air_temperature_k", "process_temperature_k"], unit: "K", digits: 1 },
  { title: "Vibration", series: ["vibration_mm_s"], unit: "mm/s", digits: 2 },
  { title: "Torque", series: ["torque_nm"], unit: "N·m", digits: 1 },
  { title: "Rotational speed", series: ["rotational_speed_rpm"], unit: "rpm", digits: 0 },
  { title: "Hydraulic pressure", series: ["pressure_bar"], unit: "bar", digits: 2 },
  { title: "Tool wear", series: ["tool_wear_min"], unit: "min", digits: 0 },
];

/** Engine sensors most related to remaining useful life in the C-MAPSS analysis. */
const ENGINE_DEFAULTS = ["sensor_11", "sensor_4"];

export function SensorCharts({ machine }: { machine: Machine }) {
  const { hasRole } = useAuth();
  const { readings, query, liveCount } = useMachineReadings(machine.id, 400);
  const limits = useStreamStatus(hasRole("engineer")).data?.sensor_limits as Limit[] | undefined;
  const engine = machine.machine_type.monitoring_profile === "cmapss_engine";
  const latest = readings.at(-1);

  const header = (
    <span className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      {latest ? (
        <>
          <SourceTag source={latest.source} />
          Latest <Timestamp value={latest.recordedAt} />
        </>
      ) : null}
      <span className="tabular">· {formatInteger(readings.length)} readings shown{liveCount ? `, ${formatInteger(liveCount)} received live` : ""}</span>
    </span>
  );

  if (query.isLoading) return <LoadingBlock />;
  if (query.isError) return <ErrorState error={query.error} onRetry={() => query.refetch()} />;
  if (readings.length === 0) {
    return (
      <Section title="Sensor readings">
        <EmptyState
          icon={Activity}
          title="No readings yet"
          description={
            engine
              ? "Readings appear here when engine cycles are submitted or streamed (for example by replaying a C-MAPSS engine with the simulator)."
              : "Readings appear here when snapshots are submitted or streamed, for example by the simulator."
          }
        />
      </Section>
    );
  }

  return engine ? (
    <EngineCharts readings={readings} header={header} />
  ) : (
    <div className="space-y-3">
      <div className="flex justify-end">{header}</div>
      <div className="grid gap-4 xl:grid-cols-2">
        {SNAPSHOT_CHARTS.filter((chart) => chart.series.some((key) => latest?.values[key] !== undefined)).map((chart) => {
          const value = latest?.values[chart.series[chart.series.length - 1]];
          return (
            <Section
              key={chart.title}
              title={chart.title}
              actions={<span className="tabular text-sm font-medium">{formatSensor(chart.series[chart.series.length - 1], value)}</span>}
              contentClassName="p-3"
            >
              <TimeSeriesChart
                ariaLabel={`${chart.title} of ${machine.asset_tag} over time`}
                data={points(readings, chart.series, "t")}
                series={chart.series.map((key) => ({ key, label: sensorLabel(key) }))}
                unit={chart.unit}
                digits={chart.digits}
                references={chart.series.length === 1 ? limitLines(limits, chart.series[0]) : []}
                height={200}
              />
            </Section>
          );
        })}
      </div>
    </div>
  );
}

function EngineCharts({ readings, header }: { readings: MergedReading[]; header: React.ReactNode }) {
  const channels = useMemo(() => {
    const last = readings.at(-1);
    const keys = last ? Object.keys(last.values).filter((key) => key.startsWith("sensor_")) : [];
    return keys.sort((a, b) => Number(a.split("_")[1]) - Number(b.split("_")[1]));
  }, [readings]);
  const [selected, setSelected] = useState<string[]>(ENGINE_DEFAULTS);
  const active = selected.filter((key) => channels.includes(key));

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">Engine sensor channels by operating cycle (C-MAPSS layout).</p>
        {header}
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        {[0, 1].map((slot) => {
          const channel = active[slot] ?? channels[slot];
          if (!channel) return null;
          const series: SeriesSpec[] = [{ key: channel, label: sensorLabel(channel) }];
          return (
            <Section
              key={slot}
              title={sensorLabel(channel)}
              actions={
                <Select
                  value={channel}
                  onValueChange={(value) => setSelected((current) => Object.assign([...current], { [slot]: value }))}
                >
                  <SelectTrigger size="sm" className="w-32" aria-label={`Channel for chart ${slot + 1}`}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {channels.map((key) => (
                      <SelectItem key={key} value={key}>
                        {key.replace("_", " ")}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              }
              contentClassName="p-3"
            >
              <CycleChart readings={readings} series={series} />
            </Section>
          );
        })}
      </div>
    </div>
  );
}

function CycleChart({ readings, series }: { readings: MergedReading[]; series: SeriesSpec[] }) {
  const data = points(readings, series.map((item) => item.key), "cycle");
  // The engine history is indexed by cycle, not time; reuse the line chart with a numeric axis.
  return (
    <TimeSeriesChart
      ariaLabel={`${series[0].label} by operating cycle`}
      data={data}
      series={series}
      digits={2}
      height={200}
      xKind="number"
      xLabel="Cycle"
    />
  );
}

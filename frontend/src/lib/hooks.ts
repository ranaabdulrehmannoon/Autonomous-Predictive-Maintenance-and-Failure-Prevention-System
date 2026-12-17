"use client";

import { useEffect, useMemo, useState } from "react";

import { useReadingSeries } from "@/lib/api/hooks";
import type { LiveReading, SensorReading } from "@/lib/api/types";
import { useLiveReadings } from "@/lib/live";

/** The current time, refreshed every `intervalMs`, for time-dependent rendering. */
export function useNow(intervalMs = 30_000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(timer);
  }, [intervalMs]);
  return now;
}

export function useDebounced<T>(value: T, delayMs = 300): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delayMs);
    return () => window.clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}

export interface MergedReading {
  id: number;
  t: number;
  recordedAt: string;
  cycle: number | null;
  source: string;
  values: Record<string, number | string>;
  live: boolean;
}

/**
 * A machine's recent readings: the stored history fetched once, extended by
 * readings arriving on the live WebSocket, deduplicated by reading id.
 */
export function useMachineReadings(machineId: number | undefined, limit = 300) {
  const history = useReadingSeries(machineId, limit);
  const live = useLiveReadings(machineId);
  const readings = useMemo(() => merge(history.data ?? [], live, limit), [history.data, live, limit]);
  return { readings, query: history, liveCount: live.length };
}

function merge(stored: SensorReading[], live: LiveReading[], limit: number): MergedReading[] {
  const byId = new Map<number, MergedReading>();
  for (const reading of stored) {
    byId.set(reading.id, {
      id: reading.id,
      t: Date.parse(reading.recorded_at),
      recordedAt: reading.recorded_at,
      cycle: reading.cycle ?? null,
      source: reading.source,
      values: reading.values as Record<string, number | string>,
      live: false,
    });
  }
  for (const reading of live) {
    if (byId.has(reading.reading_id)) continue;
    byId.set(reading.reading_id, {
      id: reading.reading_id,
      t: Date.parse(reading.recorded_at),
      recordedAt: reading.recorded_at,
      cycle: reading.cycle,
      source: reading.source,
      values: reading.values,
      live: true,
    });
  }
  return [...byId.values()].sort((a, b) => a.t - b.t || a.id - b.id).slice(-limit);
}

import { describe, expect, it } from "vitest";

import {
  formatCompact,
  formatHours,
  formatInteger,
  formatNumber,
  formatPercent,
  formatRelative,
  formatSensor,
  humanize,
  sensorLabel,
  toDate,
} from "@/lib/format";

describe("number formatting", () => {
  it("formats integers, decimals and percentages consistently", () => {
    expect(formatInteger(12345)).toBe("12,345");
    expect(formatNumber(3.14159, 2)).toBe("3.14");
    expect(formatNumber(2, 1)).toBe("2.0");
    expect(formatPercent(0.0234)).toBe("2.3%");
    expect(formatPercent(1, 0)).toBe("100%");
    expect(formatCompact(15300)).toBe("15.3K");
  });

  it("shows a dash for missing values instead of zero", () => {
    for (const format of [formatInteger, formatCompact, (v: null) => formatNumber(v), (v: null) => formatPercent(v)]) {
      expect(format(null)).toBe("—");
    }
    expect(formatNumber(Number.NaN)).toBe("—");
    expect(formatHours(undefined)).toBe("—");
  });

  it("formats sensor values with their units", () => {
    expect(formatSensor("process_temperature_k", 310.237)).toBe("310.2 K");
    expect(formatSensor("rotational_speed_rpm", 1503.6)).toBe("1,504 rpm");
    expect(formatSensor("vibration_mm_s", 2.1)).toBe("2.10 mm/s");
    expect(formatSensor("sensor_11", 47.123)).toBe("47.12");
    expect(formatSensor("type", "M")).toBe("M");
    expect(formatSensor("torque_nm", undefined)).toBe("—");
    expect(sensorLabel("torque_nm")).toBe("Torque");
    expect(sensorLabel("sensor_11")).toBe("sensor 11");
  });

  it("formats durations at a readable scale", () => {
    expect(formatHours(0.25)).toBe("15 min");
    expect(formatHours(5.5)).toBe("5.5 h");
    expect(formatHours(72)).toBe("3.0 d");
  });
});

describe("time formatting", () => {
  const now = Date.parse("2026-11-12T12:00:00Z");

  it("describes times relative to now", () => {
    expect(formatRelative("2026-11-12T11:59:55Z", now)).toBe("just now");
    expect(formatRelative("2026-11-12T11:57:00Z", now)).toBe("3 minutes ago");
    expect(formatRelative("2026-11-12T09:00:00Z", now)).toBe("3 hours ago");
    expect(formatRelative("2026-11-14T12:00:00Z", now)).toBe("in 2 days");
    expect(formatRelative(null, now)).toBe("—");
  });

  it("rejects unparseable timestamps", () => {
    expect(toDate("not a date")).toBeNull();
    expect(toDate("2026-11-12T12:00:00Z")?.toISOString()).toBe("2026-11-12T12:00:00.000Z");
  });

  it("humanizes API enum values", () => {
    expect(humanize("in_progress")).toBe("In progress");
    expect(humanize("critical_failure_predicted")).toBe("Critical failure predicted");
    expect(humanize(null)).toBe("—");
  });
});

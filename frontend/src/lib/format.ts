/** Consistent number and time formatting. All timestamps from the API are UTC. */

const integer = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });

export function formatInteger(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : integer.format(value);
}

export function formatCompact(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : compact.format(value);
}

export function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** 0.0234 -> "2.3%". */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}%`;
}

/** Units for the sensor channels the API reports. */
export const SENSOR_LABELS: Record<string, { label: string; unit: string; digits: number }> = {
  air_temperature_k: { label: "Air temperature", unit: "K", digits: 1 },
  process_temperature_k: { label: "Process temperature", unit: "K", digits: 1 },
  rotational_speed_rpm: { label: "Rotational speed", unit: "rpm", digits: 0 },
  torque_nm: { label: "Torque", unit: "N·m", digits: 1 },
  tool_wear_min: { label: "Tool wear", unit: "min", digits: 0 },
  vibration_mm_s: { label: "Vibration", unit: "mm/s", digits: 2 },
  pressure_bar: { label: "Pressure", unit: "bar", digits: 2 },
  operating_hours: { label: "Operating hours", unit: "h", digits: 1 },
};

export function formatSensor(channel: string, value: unknown): string {
  if (typeof value !== "number") return value === undefined || value === null ? "—" : String(value);
  const meta = SENSOR_LABELS[channel];
  return meta ? `${formatNumber(value, meta.digits)} ${meta.unit}` : formatNumber(value, 2);
}

export function sensorLabel(channel: string): string {
  return SENSOR_LABELS[channel]?.label ?? channel.replace(/_/g, " ");
}

export function toDate(value: string | Date | null | undefined): Date | null {
  if (!value) return null;
  const date = value instanceof Date ? value : new Date(value);
  return Number.isNaN(date.getTime()) ? null : date;
}

const dateTime = new Intl.DateTimeFormat("en-GB", {
  day: "2-digit",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
const dateOnly = new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short", year: "numeric" });
const timeOnly = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
const shortDay = new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short" });

/** Absolute local time, e.g. "12 Nov 2026, 14:03:22". */
export function formatDateTime(value: string | Date | null | undefined): string {
  const date = toDate(value);
  return date ? dateTime.format(date) : "—";
}

export function formatDate(value: string | Date | null | undefined): string {
  const date = toDate(value);
  return date ? dateOnly.format(date) : "—";
}

export function formatTime(value: string | Date | null | undefined): string {
  const date = toDate(value);
  return date ? timeOnly.format(date) : "—";
}

export function formatShortDay(value: string | Date | null | undefined): string {
  const date = toDate(value);
  return date ? shortDay.format(date) : "—";
}

const relative = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
const UNITS: Array<[Intl.RelativeTimeFormatUnit, number]> = [
  ["year", 31_536_000],
  ["month", 2_592_000],
  ["week", 604_800],
  ["day", 86_400],
  ["hour", 3_600],
  ["minute", 60],
  ["second", 1],
];

/** "3 minutes ago", "in 2 days". */
export function formatRelative(value: string | Date | null | undefined, now: number = Date.now()): string {
  const date = toDate(value);
  if (!date) return "—";
  const seconds = Math.round((date.getTime() - now) / 1000);
  if (Math.abs(seconds) < 10) return "just now";
  for (const [unit, size] of UNITS) {
    if (Math.abs(seconds) >= size || unit === "second") {
      return relative.format(Math.round(seconds / size), unit);
    }
  }
  return "—";
}

export function formatHours(hours: number | null | undefined): string {
  if (hours === null || hours === undefined) return "—";
  if (hours < 1) return `${Math.round(hours * 60)} min`;
  if (hours < 48) return `${formatNumber(hours, 1)} h`;
  return `${formatNumber(hours / 24, 1)} d`;
}

/** "in_progress" -> "In progress". */
export function humanize(value: string | null | undefined): string {
  if (!value) return "—";
  const text = value.replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

"use client";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { Machine } from "@/lib/api/types";

export const ALL = "all";

export const PERIODS = [
  { value: "24h", label: "Last 24 hours", hours: 24 },
  { value: "7d", label: "Last 7 days", hours: 24 * 7 },
  { value: "30d", label: "Last 30 days", hours: 24 * 30 },
  { value: ALL, label: "All time", hours: null },
] as const;

/** ISO timestamp for the start of a period, or undefined for all time. */
export function periodStart(value: string): string | undefined {
  const period = PERIODS.find((item) => item.value === value);
  return period?.hours ? new Date(Date.now() - period.hours * 3_600_000).toISOString() : undefined;
}

export function PeriodSelect({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger size="sm" className="w-36" aria-label="Period">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {PERIODS.map((period) => (
          <SelectItem key={period.value} value={period.value}>
            {period.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function MachineSelect({
  value,
  onChange,
  machines,
  label = "Machine",
}: {
  value: string;
  onChange: (value: string) => void;
  machines: Machine[];
  label?: string;
}) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger size="sm" className="w-44" aria-label={label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ALL}>All machines</SelectItem>
        {machines.map((machine) => (
          <SelectItem key={machine.id} value={String(machine.id)}>
            {machine.asset_tag}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function RiskSelect({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger size="sm" className="w-36" aria-label="Risk level">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ALL}>Any risk</SelectItem>
        <SelectItem value="healthy">Healthy</SelectItem>
        <SelectItem value="warning">Warning</SelectItem>
        <SelectItem value="high">High risk</SelectItem>
        <SelectItem value="critical">Critical</SelectItem>
      </SelectContent>
    </Select>
  );
}

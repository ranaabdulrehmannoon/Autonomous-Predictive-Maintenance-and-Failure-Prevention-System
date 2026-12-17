/**
 * Status indicators. Every one pairs colour with an icon and a text label, so
 * meaning never depends on colour alone (colour-vision deficiency, print,
 * forced-colours mode).
 */
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  CircleDashed,
  Info,
  ShieldAlert,
  type LucideIcon,
} from "lucide-react";

import type { RiskLevel, Severity, TicketPriority, TicketStatus } from "@/lib/api/types";
import { humanize } from "@/lib/format";
import { cn } from "@/lib/utils";

interface Tone {
  label: string;
  icon: LucideIcon;
  /** CSS colour variable for the icon and dot. */
  color: string;
}

export const RISK_TONES: Record<RiskLevel | "unassessed", Tone> = {
  healthy: { label: "Healthy", icon: CheckCircle2, color: "var(--status-good)" },
  warning: { label: "Warning", icon: AlertTriangle, color: "var(--status-warning)" },
  high: { label: "High risk", icon: ShieldAlert, color: "var(--status-serious)" },
  critical: { label: "Critical", icon: AlertOctagon, color: "var(--status-critical)" },
  unassessed: { label: "Not assessed", icon: CircleDashed, color: "var(--status-neutral)" },
};

export const SEVERITY_TONES: Record<Severity, Tone> = {
  info: { label: "Info", icon: Info, color: "var(--chart-1)" },
  warning: { label: "Warning", icon: AlertTriangle, color: "var(--status-warning)" },
  critical: { label: "Critical", icon: AlertOctagon, color: "var(--status-critical)" },
};

const PRIORITY_TONES: Record<TicketPriority, Tone> = {
  low: { label: "Low", icon: Info, color: "var(--status-neutral)" },
  medium: { label: "Medium", icon: Info, color: "var(--chart-1)" },
  high: { label: "High", icon: ShieldAlert, color: "var(--status-serious)" },
  critical: { label: "Critical", icon: AlertOctagon, color: "var(--status-critical)" },
};

function Pill({ tone, className, size = "sm" }: { tone: Tone; className?: string; size?: "sm" | "xs" }) {
  const Icon = tone.icon;
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border border-border bg-muted/40 font-medium whitespace-nowrap text-foreground",
        size === "sm" ? "px-2 py-0.5 text-xs" : "px-1.5 py-px text-[11px]",
        className,
      )}
    >
      <Icon aria-hidden className={size === "sm" ? "size-3.5" : "size-3"} style={{ color: tone.color }} />
      {tone.label}
    </span>
  );
}

export function RiskBadge({ risk, className, size }: { risk: RiskLevel | null | undefined; className?: string; size?: "sm" | "xs" }) {
  return <Pill tone={RISK_TONES[risk ?? "unassessed"]} className={className} size={size} />;
}

export function SeverityBadge({ severity, className }: { severity: Severity; className?: string }) {
  return <Pill tone={SEVERITY_TONES[severity]} className={className} />;
}

export function PriorityBadge({ priority }: { priority: TicketPriority }) {
  return <Pill tone={PRIORITY_TONES[priority]} />;
}

const STATUS_COLORS: Record<TicketStatus, string> = {
  open: "var(--chart-1)",
  in_progress: "var(--status-warning)",
  on_hold: "var(--status-neutral)",
  resolved: "var(--status-good)",
  closed: "var(--status-neutral)",
  cancelled: "var(--status-neutral)",
};

export function TicketStatusBadge({ status }: { status: TicketStatus }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border border-border px-2 py-0.5 text-xs font-medium whitespace-nowrap">
      <span aria-hidden className="size-1.5 rounded-full" style={{ backgroundColor: STATUS_COLORS[status] }} />
      {humanize(status)}
    </span>
  );
}

/** A small coloured dot with an accessible label, for dense tables. */
export function RiskDot({ risk }: { risk: RiskLevel | null | undefined }) {
  const tone = RISK_TONES[risk ?? "unassessed"];
  return (
    <span className="inline-flex items-center gap-2">
      <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ backgroundColor: tone.color }} />
      <span>{tone.label}</span>
    </span>
  );
}

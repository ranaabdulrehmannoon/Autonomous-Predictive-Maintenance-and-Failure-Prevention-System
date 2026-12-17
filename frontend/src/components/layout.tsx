"use client";

import { ChevronLeft, ChevronRight, Info, type LucideIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { formatDateTime, formatInteger, formatRelative } from "@/lib/format";
import { useNow } from "@/lib/hooks";
import { cn } from "@/lib/utils";

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string;
  description?: React.ReactNode;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div className="min-w-0 space-y-1">
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {description ? <p className="max-w-3xl text-sm text-muted-foreground">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

/** A card with a title row and optional actions, used for every page section. */
export function Section({
  title,
  description,
  actions,
  children,
  className,
  contentClassName,
}: {
  title: React.ReactNode;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  contentClassName?: string;
}) {
  return (
    <Card className={cn("gap-0 overflow-hidden py-0", className)}>
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-border px-4 py-3">
        <div className="min-w-0">
          <h2 className="text-sm font-medium">{title}</h2>
          {description ? <p className="mt-0.5 text-xs text-muted-foreground">{description}</p> : null}
        </div>
        {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
      </div>
      <div className={cn("min-w-0", contentClassName)}>{children}</div>
    </Card>
  );
}

export function InfoTip({ children, label = "More information" }: { children: React.ReactNode; label?: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button type="button" aria-label={label} className="inline-flex text-muted-foreground hover:text-foreground">
          <Info aria-hidden className="size-3.5" />
        </button>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs text-xs leading-relaxed">{children}</TooltipContent>
    </Tooltip>
  );
}

export function StatCard({
  label,
  value,
  icon: Icon,
  accent,
  hint,
  footer,
  loading,
}: {
  label: string;
  value: React.ReactNode;
  icon?: LucideIcon;
  /** CSS colour for the icon; carries meaning only together with the label. */
  accent?: string;
  hint?: React.ReactNode;
  footer?: React.ReactNode;
  loading?: boolean;
}) {
  return (
    <Card className="gap-2 px-4 py-4" data-testid={`stat-${label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
          {label}
          {hint ? <InfoTip label={`About ${label}`}>{hint}</InfoTip> : null}
        </span>
        {Icon ? <Icon aria-hidden className="size-4" style={{ color: accent ?? "var(--muted-foreground)" }} /> : null}
      </div>
      {loading ? (
        <Skeleton className="h-8 w-20" />
      ) : (
        <div className="tabular text-2xl font-semibold tracking-tight" data-testid="stat-value">
          {value}
        </div>
      )}
      {footer ? <div className="text-xs text-muted-foreground">{footer}</div> : null}
    </Card>
  );
}

/** Relative time with the exact local timestamp on hover and for screen readers. */
export function Timestamp({ value, className }: { value: string | null | undefined; className?: string }) {
  const now = useNow();
  if (!value) return <span className={cn("text-muted-foreground", className)}>—</span>;
  const exact = formatDateTime(value);
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <time dateTime={value} className={cn("tabular whitespace-nowrap", className)} title={exact}>
          {formatRelative(value, now)}
        </time>
      </TooltipTrigger>
      <TooltipContent className="text-xs">{exact} (local time)</TooltipContent>
    </Tooltip>
  );
}

export function Pagination({
  page,
  pages,
  total,
  pageSize,
  onPage,
  fetching,
}: {
  page: number;
  pages: number;
  total: number;
  pageSize: number;
  onPage: (page: number) => void;
  fetching?: boolean;
}) {
  if (total === 0) return null;
  const first = (page - 1) * pageSize + 1;
  const last = Math.min(total, page * pageSize);
  return (
    <nav aria-label="Pagination" className="flex items-center justify-between gap-3 border-t border-border px-4 py-2.5 text-xs text-muted-foreground">
      <span className="tabular" aria-live="polite">
        {formatInteger(first)}–{formatInteger(last)} of {formatInteger(total)}
        {fetching ? " · updating…" : ""}
      </span>
      <div className="flex items-center gap-1">
        <Button variant="ghost" size="icon-sm" onClick={() => onPage(page - 1)} disabled={page <= 1} aria-label="Previous page">
          <ChevronLeft aria-hidden />
        </Button>
        <span className="tabular px-1">
          {page} / {Math.max(pages, 1)}
        </span>
        <Button variant="ghost" size="icon-sm" onClick={() => onPage(page + 1)} disabled={page >= pages} aria-label="Next page">
          <ChevronRight aria-hidden />
        </Button>
      </div>
    </nav>
  );
}

/** Labels a value as simulated / replayed / measured. */
export function SourceTag({ source }: { source: string }) {
  const labels: Record<string, string> = {
    simulated: "Simulated",
    dataset_replay: "Dataset replay",
    sensor: "Sensor",
    manual: "Manual entry",
  };
  return (
    <span className="rounded border border-dashed border-border px-1.5 py-px text-[11px] text-muted-foreground">
      {labels[source] ?? source}
    </span>
  );
}

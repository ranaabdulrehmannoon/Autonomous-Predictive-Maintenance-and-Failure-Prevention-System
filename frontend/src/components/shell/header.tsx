"use client";

import { Bell, CheckCheck, LogOut, Moon, Sun, UserRound } from "lucide-react";
import Link from "next/link";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

import { SeverityBadge } from "@/components/status";
import { Timestamp } from "@/components/layout";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { SidebarTrigger } from "@/components/ui/sidebar";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useMarkAllRead, useMarkNotificationRead, useNotifications, useUnreadCount } from "@/lib/api/hooks";
import { useAuth } from "@/lib/auth";
import { formatDateTime, humanize } from "@/lib/format";
import { useLiveConnection } from "@/lib/live";

const STATUS_TEXT = {
  idle: "Live updates off",
  connecting: "Connecting…",
  open: "Live",
  reconnecting: "Reconnecting…",
  offline: "Offline",
} as const;

const STATUS_COLOR = {
  idle: "var(--status-neutral)",
  connecting: "var(--status-warning)",
  open: "var(--status-good)",
  reconnecting: "var(--status-warning)",
  offline: "var(--status-critical)",
} as const;

function useCountdown(target: number | null): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (target === null) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [target]);
  return target === null ? null : Math.max(0, Math.ceil((target - now) / 1000));
}

export function ConnectionIndicator() {
  const connection = useLiveConnection();
  const seconds = useCountdown(connection.retryAt);
  const label = STATUS_TEXT[connection.status];
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          role="status"
          aria-live="polite"
          className="inline-flex items-center gap-2 rounded-md border border-border px-2 py-1 text-xs font-medium"
          data-testid="live-status"
          data-status={connection.status}
        >
          <span className="relative flex size-2">
            {connection.status === "open" ? (
              <span className="absolute inline-flex size-full animate-ping rounded-full opacity-50 motion-reduce:hidden" style={{ backgroundColor: STATUS_COLOR.open }} />
            ) : null}
            <span className="relative inline-flex size-2 rounded-full" style={{ backgroundColor: STATUS_COLOR[connection.status] }} />
          </span>
          <span className="hidden sm:inline">{label}</span>
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs text-xs leading-relaxed">
        <p className="font-medium">{label}</p>
        {connection.lastMessageAt ? <p>Last message {formatDateTime(new Date(connection.lastMessageAt))}</p> : null}
        {connection.error && connection.status !== "open" ? <p>{connection.error}</p> : null}
        {seconds !== null && connection.status === "reconnecting" ? <p>Next attempt in {seconds} s (attempt {connection.attempts}).</p> : null}
        {connection.status === "open" ? <p>Readings, risk changes and alerts update without reloading.</p> : null}
      </TooltipContent>
    </Tooltip>
  );
}

function NotificationsMenu() {
  const unread = useUnreadCount().data?.unread ?? 0;
  const [open, setOpen] = useState(false);
  const list = useNotifications({ page_size: 15 });
  const markRead = useMarkNotificationRead();
  const markAll = useMarkAllRead();
  const items = open ? list.data?.items ?? [] : [];
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="icon" aria-label={unread ? `Notifications, ${unread} unread` : "Notifications"} className="relative">
          <Bell aria-hidden />
          {unread ? (
            <span className="tabular absolute -top-0.5 -right-0.5 flex h-4 min-w-4 items-center justify-center rounded-full bg-primary px-1 text-[10px] font-semibold text-primary-foreground">
              {unread > 99 ? "99+" : unread}
            </span>
          ) : null}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-[min(24rem,calc(100vw-2rem))] p-0">
        <div className="flex items-center justify-between px-3 py-2">
          <p className="text-sm font-medium">Notifications</p>
          <Button variant="ghost" size="xs" onClick={() => markAll.mutate()} disabled={!unread || markAll.isPending}>
            <CheckCheck aria-hidden /> Mark all read
          </Button>
        </div>
        <Separator />
        <ScrollArea className="max-h-96">
          {list.isLoading ? (
            <p className="p-4 text-sm text-muted-foreground">Loading…</p>
          ) : items.length === 0 ? (
            <p className="p-4 text-sm text-muted-foreground">No notifications yet. You will be told here about tickets assigned to you and risk alerts.</p>
          ) : (
            <ul className="divide-y divide-border">
              {items.map((item) => (
                <li key={item.id} className={item.is_read ? "opacity-70" : ""}>
                  <button
                    type="button"
                    className="w-full space-y-1 px-3 py-2.5 text-left hover:bg-muted/50 focus-visible:bg-muted/50 focus-visible:outline-none"
                    onClick={() => !item.is_read && markRead.mutate(item.id)}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <SeverityBadge severity={item.severity} />
                      <Timestamp value={item.created_at} className="text-xs text-muted-foreground" />
                    </div>
                    <p className="text-sm font-medium">{item.title}</p>
                    <p className="line-clamp-2 text-xs text-muted-foreground">{item.message}</p>
                    {!item.is_read ? <span className="sr-only">Unread. Activate to mark as read.</span> : null}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </ScrollArea>
      </PopoverContent>
    </Popover>
  );
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const dark = resolvedTheme !== "light";
  return (
    <Button variant="ghost" size="icon" onClick={() => setTheme(dark ? "light" : "dark")} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}>
      {dark ? <Sun aria-hidden /> : <Moon aria-hidden />}
    </Button>
  );
}

function UserMenu() {
  const { user, logout } = useAuth();
  if (!user) return null;
  const initials = user.full_name
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() ?? "")
    .join("");
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" className="gap-2 px-1.5" aria-label={`Account menu for ${user.full_name}`}>
          <span className="flex size-6 items-center justify-center rounded-full bg-muted text-[11px] font-semibold">{initials}</span>
          <span className="hidden max-w-32 truncate text-sm md:inline">{user.full_name}</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-56">
        <DropdownMenuLabel className="space-y-0.5">
          <p className="truncate text-sm">{user.full_name}</p>
          <p className="truncate text-xs font-normal text-muted-foreground">{user.email}</p>
          <p className="text-xs font-normal text-muted-foreground">Role: {humanize(user.role)}</p>
        </DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuItem asChild>
          <Link href="/settings">
            <UserRound aria-hidden /> Profile and settings
          </Link>
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => logout()}>
          <LogOut aria-hidden /> Sign out
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export function AppHeader() {
  return (
    <header className="sticky top-0 z-20 flex h-14 items-center gap-2 border-b border-border bg-background/85 px-3 backdrop-blur supports-[backdrop-filter]:bg-background/70 sm:px-4">
      <SidebarTrigger aria-label="Toggle navigation" />
      <Separator orientation="vertical" className="mx-1 h-5" />
      <div className="flex-1" />
      <ConnectionIndicator />
      <NotificationsMenu />
      <ThemeToggle />
      <UserMenu />
    </header>
  );
}

"use client";

/**
 * One WebSocket per session to `/api/v1/ws/events?readings=true`.
 *
 * Reliability:
 * - Reconnects with exponential backoff and jitter, immediately when the
 *   browser comes back online or the tab becomes visible again.
 * - A heartbeat detects stale connections: the client pings every 20 s, and a
 *   connection silent for 45 s is treated as dead and replaced. (A half-open
 *   TCP connection can look open for minutes without this.)
 * - After a reconnect every query is refetched, because anything published
 *   while disconnected was missed.
 * - Close code 4401 (token rejected) ends the session; 4403 stops retrying.
 *
 * Efficiency: incoming messages go to an external store (`live-store.ts`) and
 * cache invalidations are batched, so a burst of events triggers one refetch
 * per affected resource rather than one per message.
 */
import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { createContext, useContext, useEffect, useMemo, useSyncExternalStore } from "react";
import { toast } from "sonner";

import { wsUrl } from "@/lib/api/client";
import type { LiveEvent, LiveMessage, LiveReading } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { LiveStore, type ConnectionState } from "@/lib/live-store";
import { getPreferences } from "@/lib/preferences";

const PING_INTERVAL_MS = 20_000;
const STALE_AFTER_MS = 45_000;
const MAX_BACKOFF_MS = 30_000;
const INVALIDATE_EVERY_MS = 1_500;

const LiveContext = createContext<LiveStore | null>(null);

/** Query key prefixes a message makes stale. */
function affectedKeys(message: LiveEvent | LiveReading): string[] {
  if (message.type === "reading") {
    // Only readings that ran the models change stored predictions and health.
    return message.inference ? ["dashboard", "machines", "predictions", "assessments"] : [];
  }
  const keys = ["dashboard", "events", "machines", "notifications"];
  if (["health_changed", "risk_threshold_crossed", "risk_cleared", "critical_failure_predicted"].includes(message.event_type)) {
    keys.push("assessments", "predictions", "tickets", "analytics");
  }
  if (message.event_type.startsWith("anomaly")) keys.push("predictions");
  if (message.event_type === "sensor_limit_exceeded") keys.push("tickets");
  return keys;
}

class Invalidator {
  private pending = new Set<string>();
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(private client: QueryClient) {}

  add(keys: string[]): void {
    keys.forEach((key) => this.pending.add(key));
    if (this.pending.size && this.timer === null) {
      this.timer = setTimeout(() => this.flush(), INVALIDATE_EVERY_MS);
    }
  }

  flush(): void {
    this.timer = null;
    const keys = [...this.pending];
    this.pending.clear();
    keys.forEach((key) => this.client.invalidateQueries({ queryKey: [key] }));
  }

  cancel(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.pending.clear();
  }
}

function notify(event: LiveEvent): void {
  const preferences = getPreferences();
  if (!preferences.toastSeverities.includes(event.severity)) return;
  if (event.replayed && !preferences.toastReplayed) return;
  const show = event.severity === "critical" ? toast.error : event.severity === "warning" ? toast.warning : toast.info;
  show(event.title, { description: event.message, id: `event-${event.id}` });
}

export function LiveProvider({ children }: { children: React.ReactNode }) {
  const { token, logout } = useAuth();
  const queryClient = useQueryClient();
  const store = useMemo(() => new LiveStore(), []);

  useEffect(() => {
    if (!token) return;
    const invalidator = new Invalidator(queryClient);
    let socket: WebSocket | null = null;
    let pingTimer: ReturnType<typeof setInterval> | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempts = 0;
    let everConnected = false;
    let stopped = false;

    const clearTimers = () => {
      if (pingTimer !== null) clearInterval(pingTimer);
      if (retryTimer !== null) clearTimeout(retryTimer);
      pingTimer = retryTimer = null;
    };

    const scheduleRetry = (reason: string) => {
      if (stopped) return;
      attempts += 1;
      const base = Math.min(MAX_BACKOFF_MS, 1_000 * 2 ** (attempts - 1));
      const delay = Math.round(base / 2 + Math.random() * (base / 2)); // jitter: avoid thundering herds
      store.updateConnection({
        status: navigator.onLine ? "reconnecting" : "offline",
        attempts,
        retryAt: Date.now() + delay,
        error: reason,
      });
      retryTimer = setTimeout(connect, delay);
    };

    const handle = (message: LiveMessage) => {
      if (message.type === "reading") {
        store.addReading(message);
        invalidator.add(affectedKeys(message));
      } else if (message.type === "event") {
        store.addEvent(message);
        invalidator.add(affectedKeys(message));
        notify(message);
      }
    };

    function connect() {
      if (stopped) return;
      clearTimers();
      store.updateConnection({ status: attempts ? "reconnecting" : "connecting", retryAt: null });
      const ws = new WebSocket(`${wsUrl("/ws/events")}?readings=true&token=${encodeURIComponent(token!)}`);
      socket = ws;

      ws.onopen = () => {
        store.updateConnection({ lastMessageAt: Date.now() });
        pingTimer = setInterval(() => {
          const last = store.connection.get().lastMessageAt ?? 0;
          if (Date.now() - last > STALE_AFTER_MS) {
            ws.close(4000, "stale"); // onclose schedules the reconnect
            return;
          }
          if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
        }, PING_INTERVAL_MS);
      };

      ws.onmessage = (frame) => {
        store.updateConnection({ lastMessageAt: Date.now() });
        let message: LiveMessage;
        try {
          message = JSON.parse(String(frame.data)) as LiveMessage;
        } catch {
          return;
        }
        if (message.type === "ready") {
          const reconnected = everConnected;
          everConnected = true;
          attempts = 0;
          store.updateConnection({ status: "open", attempts: 0, error: null, retryAt: null });
          if (reconnected) queryClient.invalidateQueries(); // catch up on what was missed
          return;
        }
        handle(message);
      };

      ws.onclose = (close) => {
        if (socket !== ws) return; // an older socket we already replaced
        clearTimers();
        socket = null;
        if (stopped) return;
        if (close.code === 4401) {
          logout("unauthorized");
          return;
        }
        if (close.code === 4403) {
          store.updateConnection({ status: "offline", error: "Not permitted to receive live events." });
          return;
        }
        scheduleRetry(close.reason || (close.code === 4000 ? "No messages received; reconnecting." : "Connection lost."));
      };

      ws.onerror = () => {
        // The browser follows an error with `close`; reconnecting happens there.
      };
    }

    const reconnectNow = () => {
      if (stopped) return;
      if (socket) {
        // The connection survived the interruption; show it as live again.
        if (socket.readyState === WebSocket.OPEN) store.updateConnection({ status: "open", error: null });
        return;
      }
      attempts = Math.max(0, attempts - 1);
      connect();
    };
    const onVisible = () => {
      if (document.visibilityState === "visible") reconnectNow();
    };
    const onOffline = () => store.updateConnection({ status: "offline", error: "The browser is offline." });

    window.addEventListener("online", reconnectNow);
    window.addEventListener("offline", onOffline);
    document.addEventListener("visibilitychange", onVisible);
    connect();

    return () => {
      stopped = true;
      clearTimers();
      invalidator.cancel();
      window.removeEventListener("online", reconnectNow);
      window.removeEventListener("offline", onOffline);
      document.removeEventListener("visibilitychange", onVisible);
      socket?.close(1000, "session ended");
      socket = null;
      store.clear();
      store.updateConnection({ status: "idle", attempts: 0, retryAt: null, error: null, lastMessageAt: null });
    };
  }, [token, queryClient, store, logout]);

  return <LiveContext.Provider value={store}>{children}</LiveContext.Provider>;
}

function useStore(): LiveStore {
  const store = useContext(LiveContext);
  if (!store) throw new Error("Live hooks must be used inside <LiveProvider>");
  return store;
}

const EMPTY_READINGS: LiveReading[] = [];
const EMPTY_LATEST: ReadonlyMap<number, LiveReading> = new Map();
const IDLE: ConnectionState = { status: "idle", lastMessageAt: null, attempts: 0, retryAt: null, error: null };
const NO_EVENTS: LiveEvent[] = [];

export function useLiveConnection(): ConnectionState {
  const store = useStore();
  return useSyncExternalStore(store.connection.subscribe, store.connection.get, () => IDLE);
}

/** Readings received live for one machine since the page opened, oldest first. */
export function useLiveReadings(machineId: number | undefined): LiveReading[] {
  const store = useStore();
  const channel = machineId === undefined ? null : store.readingsFor(machineId);
  return useSyncExternalStore(
    channel?.subscribe ?? noopSubscribe,
    channel?.get ?? emptyReadings,
    emptyReadings,
  );
}

export function useLatestReadings(): ReadonlyMap<number, LiveReading> {
  const store = useStore();
  return useSyncExternalStore(store.latest.subscribe, store.latest.get, () => EMPTY_LATEST);
}

export function useLiveEvents(): LiveEvent[] {
  const store = useStore();
  return useSyncExternalStore(store.events.subscribe, store.events.get, () => NO_EVENTS);
}

const noopSubscribe = () => () => {};
const emptyReadings = () => EMPTY_READINGS;

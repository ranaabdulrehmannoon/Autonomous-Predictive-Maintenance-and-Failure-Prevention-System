/**
 * In-memory store of live WebSocket data, outside React state.
 *
 * Components subscribe to exactly the slice they show (one machine's readings,
 * the recent events, the connection status) through `useSyncExternalStore`, so
 * a reading for machine A never re-renders a chart of machine B.
 */
import type { LiveEvent, LiveReading } from "@/lib/api/types";

export type ConnectionStatus = "idle" | "connecting" | "open" | "reconnecting" | "offline";

export interface ConnectionState {
  status: ConnectionStatus;
  /** When the last message (of any kind) arrived. */
  lastMessageAt: number | null;
  /** Consecutive failed attempts since the last successful connection. */
  attempts: number;
  /** When the next reconnect attempt is scheduled. */
  retryAt: number | null;
  error: string | null;
}

const MAX_READINGS_PER_MACHINE = 600;
const MAX_EVENTS = 100;

type Listener = () => void;

class Channel<T> {
  private value: T;
  private listeners = new Set<Listener>();

  constructor(initial: T) {
    this.value = initial;
  }

  get = (): T => this.value;

  set(next: T): void {
    this.value = next;
    this.listeners.forEach((listener) => listener());
  }

  subscribe = (listener: Listener): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
}

export class LiveStore {
  readonly connection = new Channel<ConnectionState>({
    status: "idle",
    lastMessageAt: null,
    attempts: 0,
    retryAt: null,
    error: null,
  });
  readonly events = new Channel<LiveEvent[]>([]);
  private readings = new Map<number, Channel<LiveReading[]>>();
  /** Latest reading per machine, for list views. */
  readonly latest = new Channel<ReadonlyMap<number, LiveReading>>(new Map());

  readingsFor(machineId: number): Channel<LiveReading[]> {
    let channel = this.readings.get(machineId);
    if (!channel) {
      channel = new Channel<LiveReading[]>([]);
      this.readings.set(machineId, channel);
    }
    return channel;
  }

  addReading(reading: LiveReading): void {
    const channel = this.readingsFor(reading.machine_id);
    const current = channel.get();
    if (current.length && current[current.length - 1].reading_id === reading.reading_id) return;
    const next = current.length >= MAX_READINGS_PER_MACHINE ? current.slice(-MAX_READINGS_PER_MACHINE + 1) : current.slice();
    next.push(reading);
    channel.set(next);
    const latest = new Map(this.latest.get());
    latest.set(reading.machine_id, reading);
    this.latest.set(latest);
  }

  addEvent(event: LiveEvent): void {
    const current = this.events.get();
    if (current.some((item) => item.id === event.id)) return; // a replay we already have
    this.events.set([event, ...current].slice(0, MAX_EVENTS));
  }

  updateConnection(patch: Partial<ConnectionState>): void {
    this.connection.set({ ...this.connection.get(), ...patch });
  }

  clear(): void {
    this.readings.forEach((channel) => channel.set([]));
    this.events.set([]);
    this.latest.set(new Map());
  }
}

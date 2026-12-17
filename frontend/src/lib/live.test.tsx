import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { LiveEvent, LiveReading } from "@/lib/api/types";

const logout = vi.fn();
vi.mock("@/lib/auth", () => ({ useAuth: () => ({ token: "secret token", logout }) }));
const toast = vi.hoisted(() => ({ error: vi.fn(), warning: vi.fn(), info: vi.fn() }));
vi.mock("sonner", () => ({ toast }));

import { LiveProvider, useLiveConnection, useLiveEvents, useLiveReadings } from "@/lib/live";

class FakeSocket {
  static instances: FakeSocket[] = [];
  static OPEN = 1;
  readyState = 0;
  sent: string[] = [];
  closedWith: { code?: number; reason?: string } | null = null;
  onopen: (() => void) | null = null;
  onmessage: ((frame: { data: string }) => void) | null = null;
  onclose: ((event: { code: number; reason: string }) => void) | null = null;
  onerror: (() => void) | null = null;

  constructor(readonly url: string) {
    FakeSocket.instances.push(this);
  }
  send(data: string) {
    this.sent.push(data);
  }
  close(code?: number, reason?: string) {
    this.closedWith = { code, reason };
    this.serverClose(code ?? 1000, reason ?? "");
  }
  // --- test helpers ---
  open() {
    this.readyState = 1;
    this.onopen?.();
    this.message({ type: "ready", machine_ids: null, readings: true });
  }
  message(data: unknown) {
    this.onmessage?.({ data: JSON.stringify(data) });
  }
  serverClose(code: number, reason = "") {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
  static last(): FakeSocket {
    return FakeSocket.instances[FakeSocket.instances.length - 1];
  }
}

function reading(machine: number, id: number, inference: LiveReading["inference"] = null): LiveReading {
  return {
    type: "reading",
    machine_id: machine,
    machine: `M-${machine}`,
    reading_id: id,
    recorded_at: new Date(1_700_000_000_000 + id * 1000).toISOString(),
    cycle: null,
    source: "simulated",
    values: { torque_nm: 40 + id },
    risk_level: "healthy",
    inference,
  };
}

function event(id: number, severity: LiveEvent["severity"], extra: Partial<LiveEvent> = {}): LiveEvent {
  return {
    type: "event",
    id,
    event_type: "health_changed",
    severity,
    machine_id: 1,
    machine: "M-1",
    title: `Event ${id}`,
    message: "Something changed",
    payload: {},
    health_assessment_id: null,
    sensor_reading_id: null,
    created_at: new Date().toISOString(),
    ...extra,
  };
}

function Probe() {
  const connection = useLiveConnection();
  const readingsOne = useLiveReadings(1);
  const readingsTwo = useLiveReadings(2);
  const events = useLiveEvents();
  return (
    <div>
      <span data-testid="status">{connection.status}</span>
      <span data-testid="attempts">{connection.attempts}</span>
      <span data-testid="one">{readingsOne.map((r) => r.reading_id).join(",")}</span>
      <span data-testid="two">{readingsTwo.map((r) => r.reading_id).join(",")}</span>
      <span data-testid="events">{events.map((e) => e.id).join(",")}</span>
    </div>
  );
}

let client: QueryClient;

function mount() {
  client = new QueryClient();
  vi.spyOn(client, "invalidateQueries");
  return render(
    <QueryClientProvider client={client}>
      <LiveProvider>
        <Probe />
      </LiveProvider>
    </QueryClientProvider>,
  );
}

const text = (id: string) => screen.getByTestId(id).textContent;

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(Math, "random").mockReturnValue(1); // deterministic: jitter at its maximum
  FakeSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeSocket);
  logout.mockReset();
  Object.values(toast).forEach((fn) => fn.mockReset());
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("LiveProvider", () => {
  it("connects with the token and asks for readings", () => {
    mount();
    const socket = FakeSocket.last();
    expect(socket.url).toBe("ws://127.0.0.1:8000/api/v1/ws/events?readings=true&token=secret%20token");
    expect(text("status")).toBe("connecting");
    act(() => socket.open());
    expect(text("status")).toBe("open");
  });

  it("routes readings per machine and keeps events newest first without duplicates", () => {
    mount();
    const socket = FakeSocket.last();
    act(() => {
      socket.open();
      socket.message(reading(1, 10));
      socket.message(reading(2, 11));
      socket.message(reading(1, 12));
      socket.message(reading(1, 12)); // repeated delivery
      socket.message(event(5, "info"));
      socket.message(event(6, "warning"));
      socket.message({ ...event(5, "info"), replayed: true });
    });
    expect(text("one")).toBe("10,12");
    expect(text("two")).toBe("11");
    expect(text("events")).toBe("6,5");
  });

  it("pops up alerts by severity preference and skips replays", () => {
    mount();
    const socket = FakeSocket.last();
    act(() => {
      socket.open();
      socket.message(event(1, "critical"));
      socket.message(event(2, "warning"));
      socket.message(event(3, "info")); // not in the default preferences
      socket.message(event(4, "critical", { replayed: true }));
    });
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(toast.error).toHaveBeenCalledWith("Event 1", expect.objectContaining({ id: "event-1" }));
    expect(toast.warning).toHaveBeenCalledTimes(1);
    expect(toast.info).not.toHaveBeenCalled();
  });

  it("batches cache invalidation for bursts of messages", () => {
    mount();
    const socket = FakeSocket.last();
    act(() => {
      socket.open();
      for (let id = 1; id <= 20; id += 1) socket.message(event(id, "info"));
      socket.message(reading(1, 100)); // no inference: changes no stored data
    });
    expect(client.invalidateQueries).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(1_500));
    const keys = vi.mocked(client.invalidateQueries).mock.calls.map((call) => (call[0] as { queryKey: string[] }).queryKey[0]);
    expect(keys.sort()).toEqual(["assessments", "dashboard", "events", "machines", "notifications", "predictions", "tickets", "analytics"].sort());
  });

  it("reconnects with backoff and refetches everything after reconnecting", () => {
    mount();
    const first = FakeSocket.last();
    act(() => first.open());

    act(() => first.serverClose(1006, ""));
    expect(text("status")).toBe("reconnecting");
    expect(text("attempts")).toBe("1");
    expect(FakeSocket.instances).toHaveLength(1);

    act(() => vi.advanceTimersByTime(999));
    expect(FakeSocket.instances).toHaveLength(1);
    act(() => vi.advanceTimersByTime(1));
    expect(FakeSocket.instances).toHaveLength(2); // retried after 1 s

    act(() => FakeSocket.last().serverClose(1006)); // the retry fails too
    act(() => vi.advanceTimersByTime(1_999));
    expect(FakeSocket.instances).toHaveLength(2);
    act(() => vi.advanceTimersByTime(1));
    expect(FakeSocket.instances).toHaveLength(3); // doubled to 2 s

    vi.mocked(client.invalidateQueries).mockClear();
    act(() => FakeSocket.last().open());
    expect(text("status")).toBe("open");
    expect(text("attempts")).toBe("0");
    expect(client.invalidateQueries).toHaveBeenCalledWith(); // catch up on missed updates
  });

  it("caps the backoff at 30 seconds", () => {
    mount();
    for (let attempt = 0; attempt < 8; attempt += 1) {
      act(() => FakeSocket.last().serverClose(1006));
      act(() => vi.advanceTimersByTime(30_000));
    }
    const count = FakeSocket.instances.length;
    act(() => FakeSocket.last().serverClose(1006));
    act(() => vi.advanceTimersByTime(29_999));
    expect(FakeSocket.instances).toHaveLength(count);
    act(() => vi.advanceTimersByTime(1));
    expect(FakeSocket.instances).toHaveLength(count + 1);
  });

  it("pings regularly and replaces a connection that has gone silent", () => {
    mount();
    const socket = FakeSocket.last();
    act(() => socket.open());

    act(() => vi.advanceTimersByTime(20_000));
    expect(socket.sent).toEqual(['{"type":"ping"}']);
    act(() => socket.message({ type: "pong" })); // the server answered: still alive
    act(() => vi.advanceTimersByTime(20_000));
    expect(socket.closedWith).toBeNull();

    act(() => vi.advanceTimersByTime(40_000)); // nothing for over 45 s
    expect(socket.closedWith).toEqual({ code: 4000, reason: "stale" });
    expect(text("status")).toBe("reconnecting");
    act(() => vi.advanceTimersByTime(1_000));
    expect(FakeSocket.instances).toHaveLength(2);
  });

  it("ends the session when the server rejects the token", () => {
    mount();
    act(() => FakeSocket.last().serverClose(4401, "not_authenticated"));
    expect(logout).toHaveBeenCalledWith("unauthorized");
    act(() => vi.advanceTimersByTime(60_000));
    expect(FakeSocket.instances).toHaveLength(1);
  });

  it("stops retrying when the account may not receive events", () => {
    mount();
    act(() => FakeSocket.last().serverClose(4403, "permission_denied"));
    expect(text("status")).toBe("offline");
    act(() => vi.advanceTimersByTime(60_000));
    expect(FakeSocket.instances).toHaveLength(1);
  });

  it("closes the socket and stops when unmounted", () => {
    const view = mount();
    const socket = FakeSocket.last();
    act(() => socket.open());
    view.unmount();
    expect(socket.closedWith).toEqual({ code: 1000, reason: "session ended" });
    act(() => vi.advanceTimersByTime(60_000));
    expect(FakeSocket.instances).toHaveLength(1);
  });

  it("reconnects at once when the browser comes back online", () => {
    mount();
    act(() => FakeSocket.last().serverClose(1006));
    act(() => window.dispatchEvent(new Event("offline")));
    expect(text("status")).toBe("offline");
    act(() => window.dispatchEvent(new Event("online")));
    expect(FakeSocket.instances).toHaveLength(2); // no waiting for the backoff timer
  });

  it("shows a surviving connection as live again after an offline blip", () => {
    mount();
    act(() => FakeSocket.last().open());
    act(() => window.dispatchEvent(new Event("offline")));
    expect(text("status")).toBe("offline");
    act(() => window.dispatchEvent(new Event("online")));
    expect(text("status")).toBe("open");
    expect(FakeSocket.instances).toHaveLength(1);
  });
});

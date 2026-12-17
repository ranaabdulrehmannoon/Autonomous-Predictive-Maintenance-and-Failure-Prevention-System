/**
 * Real-time behaviour: readings streamed to the API reach an open page without
 * reloading, and the client reconnects after the server drops the socket.
 */
import { expect, test, type WebSocketRoute } from "@playwright/test";

import { ADMIN, API, apiGet, apiLogin, ENGINEER, type Machine, signIn } from "./helpers";

async function ingest(token: string, machineId: number, snapshots: Array<Record<string, number | string>>): Promise<Array<Record<string, unknown>>> {
  // Node's built-in WebSocket client, against the real ingestion endpoint.
  const ws = new WebSocket(`${API.replace(/^http/, "ws")}/api/v1/ws/ingest?token=${token}`);
  const replies: Array<Record<string, unknown>> = [];
  const queue: Array<(value: Record<string, unknown>) => void> = [];
  ws.onmessage = (frame) => queue.shift()?.(JSON.parse(String(frame.data)));
  const next = () => new Promise<Record<string, unknown>>((resolve) => queue.push(resolve));
  const ready = next();
  await new Promise((resolve) => (ws.onopen = resolve));
  expect((await ready).type).toBe("ready");
  for (const [index, snapshot] of snapshots.entries()) {
    const reply = next();
    ws.send(JSON.stringify({ type: "reading", machine_id: machineId, seq: index, source: "simulated", snapshot }));
    replies.push(await reply);
  }
  ws.close();
  return replies;
}

const SNAPSHOT = {
  type: "M",
  air_temperature_k: 299.4,
  process_temperature_k: 309.9,
  rotational_speed_rpm: 1510,
  torque_nm: 41.2,
  tool_wear_min: 30,
  vibration_mm_s: 1.9,
  pressure_bar: 6.0,
};

test("streamed readings update an open machine page without reloading", async ({ page }) => {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const machines = await apiGet<{ items: Machine[] }>(admin.access_token, "/machines?search=SIM-CNC-003");
  const machine = machines.items[0];
  await signIn(page, ENGINEER);
  await page.goto(`/machines/${machine.id}`);
  await expect(page.getByTestId("live-status")).toHaveAttribute("data-status", "open");
  const counter = page.getByText(/readings shown/);
  await expect(counter).toBeVisible();
  await expect(counter).not.toContainText("received live");
  const navigations: string[] = [];
  page.on("framenavigated", (frame) => frame === page.mainFrame() && navigations.push(frame.url()));

  const replies = await ingest(admin.access_token, machine.id, [
    { ...SNAPSHOT, torque_nm: 47.31 },
    { ...SNAPSHOT, torque_nm: 47.32 },
    { ...SNAPSHOT, torque_nm: 47.33 },
  ]);
  expect(replies.every((reply) => reply.type === "ack")).toBe(true);

  await expect(counter).toContainText("3 received live");
  // The torque card header shows the latest live value.
  await expect(page.getByText("47.3 N·m")).toBeVisible();
  expect(navigations).toEqual([]); // no reload happened
});

test("live events appear on the anomalies page as they happen", async ({ page }) => {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const machines = await apiGet<{ items: Machine[] }>(admin.access_token, "/machines?search=SIM-CNC-003");
  await signIn(page, ENGINEER);
  await page.goto("/anomalies");
  await expect(page.getByTestId("live-status")).toHaveAttribute("data-status", "open");
  await expect(page.getByText("Waiting for events")).toBeVisible();

  // Vibration above the alarm limit for the debounce period raises a sensor-limit event.
  await ingest(admin.access_token, machines.items[0].id, Array.from({ length: 4 }, () => ({ ...SNAPSHOT, vibration_mm_s: 9.5 })));
  await expect(page.getByText(/SIM-CNC-003: vibration_mm_s alarm/).first()).toBeVisible();
  // ...and a pop-up, because critical events are shown by default.
  await expect(page.locator("[data-sonner-toast]").filter({ hasText: "vibration_mm_s alarm" }).first()).toBeVisible();

  // Bring the machine back to normal so later runs start from a clean state.
  await ingest(admin.access_token, machines.items[0].id, Array.from({ length: 4 }, () => SNAPSHOT));
});

test("the client reconnects after the server drops the connection", async ({ page }) => {
  let server: WebSocketRoute | null = null;
  let connections = 0;
  await page.routeWebSocket(/\/ws\/events/, (ws) => {
    connections += 1;
    server = ws;
    ws.connectToServer(); // pass everything through to the real API
  });
  await signIn(page, ENGINEER);
  await page.goto("/");
  const status = page.getByTestId("live-status");
  await expect(status).toHaveAttribute("data-status", "open");
  expect(connections).toBe(1);

  await server!.close({ code: 1011, reason: "server restart" });
  await expect(status).toHaveAttribute("data-status", "reconnecting");
  await expect(status).toHaveAttribute("data-status", "open", { timeout: 20_000 });
  expect(connections).toBe(2);
});

test("a rejected token on the live connection ends the session", async ({ page }) => {
  await page.routeWebSocket(/\/ws\/events/, (ws) => {
    ws.close({ code: 4401, reason: "not_authenticated" });
  });
  await signIn(page, ENGINEER);
  await page.goto("/machines");
  await expect(page).toHaveURL(/\/login\?reason=unauthorized&next=%2Fmachines/);
});

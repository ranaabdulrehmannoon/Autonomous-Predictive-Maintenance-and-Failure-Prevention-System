/**
 * Populates the system the way a real deployment would be fed: by running the
 * project's simulator, which registers simulated machines and streams their
 * readings over the ingestion WebSocket. The API runs the real models on them.
 */
import { execFileSync } from "node:child_process";
import path from "node:path";

import { expect, test } from "@playwright/test";

import { ADMIN, apiGet, apiLogin, API, type Machine } from "./helpers";

test("stream simulated machines and a replayed engine into the API", async () => {
  test.setTimeout(10 * 60_000);
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const existing = await apiGet<{ total: number }>(admin.access_token, "/machines?search=SIM-&page_size=1");
  if (existing.total === 0) {
    const repoRoot = path.resolve(__dirname, "..", "..");
    execFileSync(
      "uv",
      [
        "run", "predmaint-api", "simulate",
        "--url", API,
        "--email", ADMIN.email,
        "--machines", "3",
        "--scenario", "bearing_degradation", "--scenario", "thermal_overload", "--scenario", "normal",
        "--engines", "1",
        "--scale", "0.3",
        "--interval", "0",
        "--seed", "7",
        "--quiet",
      ],
      { cwd: repoRoot, env: { ...process.env, PDM_SIM_PASSWORD: ADMIN.password }, stdio: "inherit", timeout: 9 * 60_000 },
    );
  }

  const machines = await apiGet<{ items: Machine[] }>(admin.access_token, "/machines?search=SIM-&page_size=50");
  expect(machines.items.map((m) => m.asset_tag).sort()).toEqual(["SIM-CNC-001", "SIM-CNC-002", "SIM-CNC-003", "SIM-ENG-001"]);
  const summary = await apiGet<{ machines: { unassessed: number } }>(admin.access_token, "/dashboard/summary");
  expect(summary.machines.unassessed).toBe(0); // every machine was assessed by the models
});

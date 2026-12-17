import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests against the real stack: the production frontend build,
 * the FastAPI backend, PostgreSQL and the trained models. Nothing is mocked.
 *
 * Uses the Microsoft Edge already installed on the machine (`channel: msedge`),
 * so no browser download is needed. Start PostgreSQL and the API first:
 *   docker compose up -d --wait
 *   uv run predmaint-api serve
 * then `npm run build && npm run test:e2e`.
 *
 * The suite runs in stages: checks that need an empty database, then a seed
 * step that streams simulated machines, then everything else.
 */
const BASE_URL = process.env.E2E_BASE_URL ?? "http://127.0.0.1:3000";
const edge = { ...devices["Desktop Edge"], channel: "msedge" as const };

export default defineConfig({
  testDir: "./e2e",
  outputDir: "./e2e/.results",
  fullyParallel: false,
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  retries: 0,
  reporter: [["list"], ["html", { outputFolder: "e2e/.report", open: "never" }]],
  use: {
    baseURL: BASE_URL,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "empty", testMatch: /empty\.spec\.ts/, use: edge },
    { name: "seed", testMatch: /seed\.setup\.ts/, dependencies: ["empty"], use: edge },
    { name: "app", testMatch: /app\.spec\.ts/, dependencies: ["seed"], use: edge },
    { name: "live", testMatch: /live\.spec\.ts/, dependencies: ["seed"], use: edge },
    { name: "responsive", testMatch: /responsive\.spec\.ts/, dependencies: ["seed"], use: edge },
  ],
  webServer: {
    command: "node node_modules/next/dist/bin/next start -p 3000 -H 127.0.0.1",
    url: BASE_URL + "/login",
    reuseExistingServer: true,
    timeout: 60_000,
  },
});

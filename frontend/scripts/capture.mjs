// Screenshots and page-load timings of the running dashboard (production build).
//
//   node scripts/capture.mjs            (from frontend/, with the Docker stack running)
//
// Signs in through the API (PDM_SIM_EMAIL / PDM_SIM_PASSWORD from ../.env), visits
// every page in Microsoft Edge at 1440x900, waits until the page's data requests
// have settled, and writes:
//   ../docs/screenshots/<page>.png
//   ../reports/frontend-performance.json   (navigation timing per page, as measured)
import { chromium } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..");
const env = Object.fromEntries(
  readFileSync(join(root, ".env"), "utf8")
    .split(/\r?\n/)
    .filter((line) => line.includes("=") && !line.startsWith("#"))
    .map((line) => [line.slice(0, line.indexOf("=")).trim(), line.slice(line.indexOf("=") + 1).trim()]),
);
const APP = process.env.APP_URL ?? "http://localhost:3000";
const API = process.env.API_URL ?? "http://localhost:8000/api/v1";

const login = await fetch(`${API}/auth/login`, {
  method: "POST",
  headers: { "Content-Type": "application/x-www-form-urlencoded" },
  body: new URLSearchParams({ username: env.PDM_SIM_EMAIL, password: env.PDM_SIM_PASSWORD }),
});
if (!login.ok) throw new Error(`login failed: ${login.status}`);
const session = await login.json();
const auth = { Authorization: `Bearer ${session.access_token}` };
const search = async (term) =>
  (await (await fetch(`${API}/machines?search=${term}&page_size=5`, { headers: auth })).json()).items;
const [cnc] = await search("SHOW-CNC");
const [engine] = await search("SHOW-ENG");

const pages = [
  ["overview", "/"],
  ["machines", "/machines"],
  ["machine-cnc", `/machines/${cnc.id}`],
  ...(engine ? [["machine-engine", `/machines/${engine.id}`]] : []),
  ["predictions", "/predictions"],
  ["rul", "/rul"],
  ["anomalies", "/anomalies"],
  ["maintenance", "/maintenance"],
  ["analytics", "/analytics"],
  ["mlops", "/mlops"],
  ["settings", "/settings"],
];

const shots = join(root, "docs", "screenshots");
mkdirSync(shots, { recursive: true });
const browser = await chromium.launch({ channel: "msedge" });
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
const stored = { token: session.access_token, expiresAt: Date.now() + session.expires_in * 1000, user: session.user };
await context.addInitScript((value) => window.sessionStorage.setItem("predmaint.session", value), JSON.stringify(stored));
const page = await context.newPage();
const results = [];
for (const [name, path] of pages) {
  const started = Date.now();
  await page.goto(`${APP}${path}`, { waitUntil: "load" });
  const loaded = Date.now() - started;
  // Data requests settled (live WebSocket traffic does not count as network activity here).
  await page.waitForLoadState("networkidle", { timeout: 20000 }).catch(() => {});
  const settled = Date.now() - started;
  const timing = await page.evaluate(() => {
    const [nav] = performance.getEntriesByType("navigation");
    const paint = performance.getEntriesByName("first-contentful-paint")[0];
    return {
      ttfb_ms: Math.round(nav.responseStart),
      dom_content_loaded_ms: Math.round(nav.domContentLoadedEventEnd),
      load_ms: Math.round(nav.loadEventEnd),
      first_contentful_paint_ms: paint ? Math.round(paint.startTime) : null,
      transferred_kb: Math.round(
        performance.getEntriesByType("resource").reduce((sum, r) => sum + (r.transferSize || 0), nav.transferSize || 0) / 1024,
      ),
    };
  });
  await page.waitForTimeout(1500); // let charts finish their entry animation
  await page.screenshot({ path: join(shots, `${name}.png`) });
  results.push({ page: path, name, ...timing, data_settled_ms: settled, client_load_ms: loaded });
  console.log(`${name.padEnd(15)} FCP ${timing.first_contentful_paint_ms} ms, data settled ${settled} ms`);
}
await browser.close();
const out = join(root, "reports", "frontend-performance.json");
mkdirSync(dirname(out), { recursive: true });
writeFileSync(
  out,
  JSON.stringify(
    {
      measured_at: new Date().toISOString(),
      conditions: "Docker stack on the development laptop, production Next.js build, Microsoft Edge, 1440x900, cold first visit then client-side cache warm, same host",
      pages: results,
    },
    null,
    2,
  ) + "\n",
);
console.log(`wrote ${out}`);

/**
 * Every page against real data streamed by the simulator: figures match the
 * API, charts draw real series, and the main workflows change the backend.
 */
import { mkdirSync } from "node:fs";
import path from "node:path";

import { expect, test, type Page } from "@playwright/test";

import { ADMIN, apiGet, apiLogin, ENGINEER, type Machine, signIn, VIEWER, watchForErrors } from "./helpers";

const SHOTS = path.resolve(__dirname, "..", "..", "reports", "frontend-screenshots");
mkdirSync(SHOTS, { recursive: true });

async function machineByTag(tag: string): Promise<Machine> {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const page = await apiGet<{ items: Machine[] }>(admin.access_token, `/machines?search=${tag}`);
  return page.items.find((m) => m.asset_tag === tag)!;
}

async function statValue(page: Page, slug: string) {
  return page.getByTestId(`stat-${slug}`).getByTestId("stat-value");
}

/** Charts are SVG; a drawn series is a path with a non-trivial `d`. */
async function expectChartDrawn(page: Page, figureName: string | RegExp) {
  const figure = page.getByRole("figure", { name: figureName }).first();
  await expect(figure).toBeVisible();
  await expect(figure.locator("svg .recharts-line-curve, svg .recharts-bar-rectangle path, svg .recharts-rectangle").first()).toBeAttached();
}

test.describe("navigation and pages", () => {
  const pages: Array<[string, string, string]> = [
    ["/", "Overview", "overview"],
    ["/machines", "Machines", "machines"],
    ["/predictions", "Failure prediction", "failure-prediction"],
    ["/rul", "Remaining useful life", "rul"],
    ["/anomalies", "Anomaly monitoring", "anomalies"],
    ["/maintenance", "Maintenance", "maintenance"],
    ["/analytics", "Analytics", "analytics"],
    ["/settings", "Settings", "settings"],
  ];

  test("every page renders without errors and is reachable from the sidebar", async ({ page }) => {
    const errors = watchForErrors(page);
    await signIn(page, ADMIN);
    await page.goto("/");
    for (const [href, heading, slug] of pages) {
      const link = page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: heading === "Anomaly monitoring" ? "Anomalies" : heading, exact: true });
      if (href !== "/") await link.click();
      await expect(page).toHaveURL(new RegExp(`${href === "/" ? "/$" : href}$`));
      await expect(page.getByRole("heading", { name: heading, level: 1 })).toBeVisible();
      await expect(page.locator('[aria-busy="true"]')).toHaveCount(0, { timeout: 20_000 });
      await expect(page.getByTestId("live-status")).toHaveAttribute("data-status", "open");
      await page.screenshot({ path: path.join(SHOTS, `desktop-${slug}.png`), fullPage: true });
    }
    expect(errors).toEqual([]);
  });
});

test("overview figures equal the API's dashboard summary", async ({ page }) => {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const summary = await apiGet<{ machines: { total: number; by_risk: Record<string, number> }; active_anomalies: number; tickets: { pending: number } }>(admin.access_token, "/dashboard/summary");
  await signIn(page, VIEWER);
  await page.goto("/");
  await expect(await statValue(page, "machines")).toHaveText(String(summary.machines.total));
  await expect(await statValue(page, "healthy")).toHaveText(String(summary.machines.by_risk.healthy));
  await expect(await statValue(page, "critical")).toHaveText(String(summary.machines.by_risk.critical));
  await expect(await statValue(page, "active-anomalies")).toHaveText(String(summary.active_anomalies));
  await expect(await statValue(page, "pending-tickets")).toHaveText(String(summary.tickets.pending));
  await expect(page.getByRole("figure", { name: "Machines by risk level" })).toBeVisible();
  await expect(page.getByText("Recent alerts")).toBeVisible();
});

test("machines can be searched, filtered and opened", async ({ page }) => {
  // Counts are taken against the API, scoped to the seeded simulator fleet
  // (other machines, such as automation demos, may exist in the database).
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const fleet = await apiGet<{ total: number; items: Machine[] }>(admin.access_token, "/machines?search=SIM-&page_size=100");
  const cnc = fleet.items.filter((m) => m.machine_type.monitoring_profile === "ai4i_snapshot").length;
  await signIn(page, VIEWER);
  await page.goto("/machines");
  const rows = page.locator("tbody tr");
  await page.getByLabel("Search machines").fill("SIM-");
  await expect(rows).toHaveCount(fleet.total);

  await page.getByLabel("Search machines").fill("SIM-ENG");
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toContainText("SIM-ENG-001");

  await page.getByLabel("Search machines").fill("SIM-");
  await page.getByLabel("Machine kind").click();
  await page.getByRole("option", { name: "CNC machines" }).click();
  await expect(rows).toHaveCount(cnc);

  await page.getByLabel("Search machines").fill("no-such-machine");
  await expect(page.getByText("No machines match these filters")).toBeVisible();
  // Viewers cannot register machines.
  await expect(page.getByRole("button", { name: "Register machine" })).toHaveCount(0);
});

test("a CNC machine shows live sensor charts, health history and readings", async ({ page }) => {
  const errors = watchForErrors(page);
  const machine = await machineByTag("SIM-CNC-001");
  await signIn(page, ENGINEER);
  await page.goto(`/machines/${machine.id}`);
  await expect(page.getByRole("heading", { name: machine.name, level: 1 })).toBeVisible();
  await expect(page.getByText("Criticality", { exact: true })).toBeVisible();

  await expectChartDrawn(page, /Temperature of SIM-CNC-001/);
  await expectChartDrawn(page, /Vibration of SIM-CNC-001/);
  await expect(page.getByText(/readings shown/)).toBeVisible();
  // Rule-based limit lines from the API's configuration on the vibration chart.
  await expect(page.getByRole("figure", { name: /Vibration of SIM-CNC-001/ }).getByText("Alarm 7.1")).toBeAttached();
  await page.screenshot({ path: path.join(SHOTS, "desktop-machine-cnc.png"), fullPage: true });

  await page.getByRole("tab", { name: "Health and predictions" }).click();
  await expectChartDrawn(page, "Failure probability over time");
  await expect(page.getByText("What drove the latest prediction")).toBeVisible();
  await expect(page.getByRole("figure", { name: "Contributing factors" })).toBeVisible();
  await expect(page.getByText("Operating history")).toBeVisible();

  await page.getByRole("tab", { name: "Readings" }).click();
  await expect(page.getByText("Simulated").first()).toBeVisible(); // source label on every reading

  await page.getByRole("tab", { name: "Maintenance" }).click();
  await expect(page.getByText("Maintenance history")).toBeVisible();
  expect(errors).toEqual([]);
});

test("an engine shows cycle charts and its RUL trend", async ({ page }) => {
  const engine = await machineByTag("SIM-ENG-001");
  await signIn(page, ENGINEER);
  await page.goto(`/machines/${engine.id}`);
  await expectChartDrawn(page, /by operating cycle/);
  await page.getByRole("tab", { name: "Health and predictions" }).click();
  await expectChartDrawn(page, "Predicted remaining useful life over time");
  await page.screenshot({ path: path.join(SHOTS, "desktop-machine-engine.png"), fullPage: true });
});

test("failure prediction history matches the API and explains a prediction", async ({ page }) => {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const all = await apiGet<{ total: number }>(admin.access_token, "/predictions/failure?page_size=1");
  await signIn(page, VIEWER);
  await page.goto("/predictions");
  await page.getByLabel("Period").click();
  await page.getByRole("option", { name: "All time" }).click();
  await expect(await statValue(page, "predictions")).toHaveText(new Intl.NumberFormat("en-US").format(all.total));
  await expect(page.getByText("ROC AUC")).toBeVisible(); // model information from the registry
  await page.getByRole("button", { name: "Details" }).first().click();
  const sheet = page.getByRole("dialog");
  await expect(sheet.getByText("Contributing sensor factors")).toBeVisible();
  await expect(sheet.getByRole("figure", { name: "Contributing factors" })).toBeVisible();
});

test("RUL page compares estimates with the replayed engine's true RUL", async ({ page }) => {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const accuracy = await apiGet<{ summary: { mae: number; count: number } }>(admin.access_token, "/predictions/rul/accuracy");
  expect(accuracy.summary.count).toBeGreaterThan(0);
  await signIn(page, VIEWER);
  await page.goto("/rul");
  await expect(page.getByRole("table").first()).toContainText("SIM-ENG-001");
  await expectChartDrawn(page, "True and predicted remaining useful life by cycle");
  await expect(page.getByText(`MAE ${accuracy.summary.mae.toFixed(1)}`)).toBeVisible();
  await page.getByLabel("Engine").click();
  await page.getByRole("option", { name: "SIM-ENG-001" }).click();
  await expectChartDrawn(page, "Predicted remaining useful life by cycles observed");
});

test("anomaly page lists detections and charts one machine's score", async ({ page }) => {
  await signIn(page, VIEWER);
  await page.goto("/anomalies");
  await page.getByLabel("Period").click();
  await page.getByRole("option", { name: "All time" }).click();
  await expect(page.getByText("Detected anomalies")).toBeVisible();
  await page.getByLabel("Machine").click();
  await page.getByRole("option", { name: "SIM-CNC-002" }).click();
  await expectChartDrawn(page, "Anomaly score over time");
  await expect(page.getByText("Event history")).toBeVisible();
});

test("analytics charts and tables are drawn from real aggregates", async ({ page }) => {
  await signIn(page, VIEWER);
  await page.goto("/analytics");
  await expectChartDrawn(page, "Assessments per day by risk level");
  await expectChartDrawn(page, "Events per day by severity");
  const performance = page.getByRole("table").first();
  for (const tag of ["SIM-CNC-001", "SIM-CNC-002", "SIM-CNC-003", "SIM-ENG-001"]) await expect(performance).toContainText(tag);
  await expect(page.getByText("RUL accuracy on replayed engines")).toBeVisible();
});

test.describe.serial("maintenance workflow", () => {
  let ticketUrl = "";

  test("an engineer creates a ticket", async ({ page }) => {
    await signIn(page, ENGINEER);
    await page.goto("/maintenance");
    await page.getByRole("button", { name: "New ticket" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("button", { name: "Create ticket" }).click();
    await expect(dialog.getByText("Choose a machine.")).toBeVisible(); // client-side validation

    await dialog.getByLabel("Machine").click();
    await page.getByRole("option", { name: /SIM-CNC-003/ }).click();
    await dialog.getByLabel("Title").fill("E2E: inspect spindle bearing");
    await dialog.getByLabel("Priority").click();
    await page.getByRole("option", { name: "High" }).click();
    await dialog.getByRole("button", { name: "Create ticket" }).click();
    const toast = page.getByText(/Ticket #\d+ created/);
    await expect(toast).toBeVisible();
    // Open the ticket just created (earlier runs may have left tickets with this title).
    const id = (await toast.textContent())?.match(/#(\d+)/)?.[1];
    expect(id).toBeTruthy();
    await page.getByRole("link", { name: "E2E: inspect spindle bearing" }).and(page.locator(`[href="/maintenance/${id}"]`)).click();
    await expect(page.getByRole("heading", { name: "E2E: inspect spindle bearing" })).toBeVisible();
    await expect(page).toHaveURL(new RegExp(`/maintenance/${id}$`));
    ticketUrl = page.url();
  });

  test("the ticket is assigned, started and worked on, with an audit trail", async ({ page }) => {
    await signIn(page, ENGINEER);
    await page.goto(ticketUrl);

    await page.getByLabel("Engineer", { exact: true }).click();
    await page.getByRole("option", { name: /Erin Engineer/ }).click();
    await expect(page.getByText("Engineer assigned and notified")).toBeVisible();

    await page.getByLabel("Change to").click();
    await page.getByRole("option", { name: "In progress" }).click();
    await page.getByLabel("Note").fill("Parts ordered");
    await page.getByRole("button", { name: "Update status" }).click();
    await expect(page.getByText("Ticket is now in progress")).toBeVisible();
    await expect(page.getByText("Status changed from open to in_progress. Parts ordered")).toBeVisible();

    await page.getByLabel("Description").last().fill("Replaced the spindle bearing; test run normal.");
    await page.getByRole("button", { name: "Record activity" }).click();
    await expect(page.getByText("Replaced the spindle bearing; test run normal.")).toBeVisible();

    await page.getByRole("button", { name: "Show" }).click();
    await expect(page.locator("main").getByText("Status changed", { exact: true })).toBeVisible();
    await expect(page.locator("main").getByText("Activity recorded", { exact: true })).toBeVisible();
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: path.join(SHOTS, "desktop-ticket.png"), fullPage: true });
  });

  test("a viewer can read the ticket but not change it", async ({ page }) => {
    await signIn(page, VIEWER);
    await page.goto(ticketUrl);
    await expect(page.getByRole("heading", { name: "E2E: inspect spindle bearing" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Update status" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Record activity" })).toHaveCount(0);
  });
});

test("an admin deactivates and reactivates a machine after confirming", async ({ page }) => {
  const machine = await machineByTag("SIM-CNC-003");
  await signIn(page, ADMIN);
  await page.goto(`/machines/${machine.id}`);
  await page.getByRole("button", { name: "Deactivate" }).click();
  const dialog = page.getByRole("alertdialog");
  await expect(dialog).toContainText("Its history is kept");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("button", { name: "Deactivate" })).toBeVisible(); // nothing happened

  await page.getByRole("button", { name: "Deactivate" }).click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Deactivate" }).click();
  await expect(page.getByText("SIM-CNC-003 deactivated")).toBeVisible();
  await page.getByRole("button", { name: "Reactivate" }).click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Reactivate" }).click();
  await expect(page.getByText("SIM-CNC-003 reactivated")).toBeVisible();
});

test("settings: profile, browser notification preferences, and system status", async ({ page }) => {
  await signIn(page, ADMIN);
  await page.goto("/settings");
  const fullName = page.getByLabel("Full name");
  await expect(fullName).not.toHaveValue("");
  await fullName.fill(await fullName.inputValue()); // retyping the same name is not a change
  await expect(page.getByRole("button", { name: "Save profile" })).toBeDisabled();

  await page.getByRole("tab", { name: "Notifications" }).click();
  const info = page.getByRole("switch").nth(2);
  await expect(info).not.toBeChecked();
  await info.click();
  await page.reload();
  await page.getByRole("tab", { name: "Notifications" }).click();
  await expect(page.getByRole("switch").nth(2)).toBeChecked(); // kept in this browser
  await page.getByRole("switch").nth(2).click();

  await page.getByRole("tab", { name: "System" }).click();
  await expect(page.getByText("Database")).toBeVisible();
  await expect(page.getByText("Model cmapss_fd004")).toBeVisible();
  await page.getByRole("button", { name: "Sync models" }).click();
  await expect(page.getByText(/Model registry synced/)).toBeVisible();
  // The automation section reflects the API's real configuration.
  const automation = await apiGet<{ ticket_mode: string; enabled: boolean }>(
    (await apiLogin(ADMIN.email, ADMIN.password)).access_token,
    "/automation/status",
  );
  await expect(page.getByRole("heading", { name: "Maintenance automation" })).toBeVisible();
  await expect(page.getByText(automation.ticket_mode === "n8n" ? "n8n workflows" : "the API", { exact: true })).toBeVisible();
  await expect(page.getByText(automation.enabled ? "Event delivery enabled" : "Event delivery disabled")).toBeVisible();
});

test("loading and error states appear when the API is slow or failing", async ({ page }) => {
  await signIn(page, VIEWER);
  await page.route("**/api/v1/dashboard/summary", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ error: { code: "service_unavailable", message: "The database is unavailable.", details: null, request_id: "e2e-req-1" } }) });
  });
  await page.goto("/");
  await expect(page.locator('[aria-busy="true"]').first()).toBeVisible(); // skeletons while waiting
  await expect(page.getByRole("alert").filter({ hasText: "Could not load" })).toContainText("The database is unavailable.", { timeout: 30_000 });
  await expect(page.getByText("Request e2e-req-1")).toBeVisible();

  await page.unroute("**/api/v1/dashboard/summary");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByTestId("stat-machines")).toBeVisible();
});

/**
 * Runs first, against a database with no machines. Checks authentication,
 * route protection, and that empty states are honest (no invented numbers).
 */
import { expect, test } from "@playwright/test";

import { ADMIN, apiGet, apiLogin, apiPost, ENGINEER, signIn, VIEWER, watchForErrors } from "./helpers";

test.beforeAll(async () => {
  const admin = await apiLogin(ADMIN.email, ADMIN.password);
  const summary = await apiGet<{ machines: { total: number; inactive: number } }>(admin.access_token, "/dashboard/summary");
  test.skip(summary.machines.total + summary.machines.inactive > 0, "These checks need a database without machines.");
  for (const [who, role] of [
    [ENGINEER, "engineer"],
    [VIEWER, "viewer"],
  ] as const) {
    const result = await apiPost(admin.access_token, "/users", { email: who.email, full_name: who.name, password: who.password, role });
    expect([201, 409]).toContain(result.status); // 409: created by an earlier run
  }
});

test("protected pages send signed-out visitors to the login page and back", async ({ page }) => {
  await page.goto("/machines");
  await expect(page).toHaveURL(/\/login\?next=%2Fmachines$/);
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();

  await page.getByLabel("Email").fill(ADMIN.email);
  await page.getByLabel("Password").fill(ADMIN.password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/machines$/);
  await expect(page.getByRole("heading", { name: "Machines", level: 1 })).toBeVisible();
});

test("login validates input and reports wrong credentials", async ({ page }) => {
  await page.goto("/login");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Enter a valid email address.")).toBeVisible();
  await expect(page.getByText("Enter your password.")).toBeVisible();

  await page.getByLabel("Email").fill(ADMIN.email);
  await page.getByLabel("Password").fill("definitely-wrong-1");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Incorrect email or password." })).toBeVisible();
  await expect(page).toHaveURL(/\/login/);
});

test("the login page ignores redirects to other sites", async ({ page }) => {
  await page.goto("/login?next=//evil.example.com");
  await page.getByLabel("Email").fill(ADMIN.email);
  await page.getByLabel("Password").fill(ADMIN.password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL("http://127.0.0.1:3000/");
});

test("an empty system shows honest empty states and the simulator command", async ({ page }) => {
  const errors = watchForErrors(page);
  await signIn(page, ENGINEER);
  await page.goto("/");
  await expect(page.getByText("Nothing is being monitored")).toBeVisible();
  await expect(page.getByText(/uv run predmaint-api simulate --email engineer\.e2e@example\.com/)).toBeVisible();
  // No statistic cards with made-up zeros or health scores.
  await expect(page.getByText("Fleet health", { exact: true })).toHaveCount(0);

  await page.goto("/machines");
  await expect(page.getByText("No machines registered")).toBeVisible();
  await page.goto("/rul");
  await expect(page.getByText("No RUL estimates yet")).toBeVisible();
  await expect(page.getByText("No ground truth for this selection")).toBeVisible();
  await page.goto("/analytics");
  await expect(page.getByText("Nothing to analyse yet")).toBeVisible();
  expect(errors).toEqual([]);
});

test("sign-out ends the session", async ({ page }) => {
  await signIn(page, VIEWER);
  await page.goto("/settings");
  await page.getByRole("button", { name: /Account menu for Val Viewer/ }).click();
  await page.getByRole("menuitem", { name: "Sign out" }).click();
  await expect(page).toHaveURL(/\/login$/);
  // The stored session is gone. (Navigating again would re-run this test's
  // init script, which plants a session, so storage is checked directly.)
  expect(await page.evaluate(() => window.sessionStorage.getItem("predmaint.session"))).toBeNull();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
});

test("an expired session returns the user to login with an explanation", async ({ page }) => {
  await page.addInitScript(() => {
    window.sessionStorage.setItem(
      "predmaint.session",
      JSON.stringify({ token: "not-a-valid-token", expiresAt: Date.now() + 600_000, user: { id: 1, full_name: "Ghost", email: "g@example.com", role: "admin", is_active: true, created_at: "", last_login_at: null } }),
    );
  });
  await page.goto("/machines");
  await expect(page).toHaveURL(/\/login\?reason=unauthorized&next=%2Fmachines$/);
  await expect(page.getByRole("status").filter({ hasText: "no longer valid" })).toBeVisible();
});

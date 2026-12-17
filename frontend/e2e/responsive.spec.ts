/** Layout at tablet and phone widths: no horizontal scroll, navigation in a drawer. */
import path from "node:path";

import { expect, test } from "@playwright/test";

import { expectNoHorizontalScroll, signIn, VIEWER } from "./helpers";

const SHOTS = path.resolve(__dirname, "..", "..", "reports", "frontend-screenshots");
const PAGES = ["/", "/machines", "/predictions", "/rul", "/anomalies", "/maintenance", "/analytics", "/settings"];

for (const [name, viewport] of [
  ["tablet", { width: 820, height: 1180 }],
  ["mobile", { width: 390, height: 844 }],
] as const) {
  test.describe(name, () => {
    test.use({ viewport });

    test(`every page fits the ${name} width`, async ({ page }) => {
      await signIn(page, VIEWER);
      for (const href of PAGES) {
        await page.goto(href);
        await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
        await expect(page.locator('[aria-busy="true"]')).toHaveCount(0, { timeout: 20_000 });
        await expectNoHorizontalScroll(page);
      }
      await page.goto("/");
      await page.screenshot({ path: path.join(SHOTS, `${name}-overview.png`), fullPage: true });
      await page.goto("/machines");
      await page.screenshot({ path: path.join(SHOTS, `${name}-machines.png`), fullPage: true });
    });

    test(`navigation adapts on ${name}`, async ({ page }) => {
      await signIn(page, VIEWER);
      await page.goto("/");
      const toggle = page.getByRole("button", { name: "Toggle navigation" });
      if (name === "tablet") {
        // Wide enough for the sidebar; the toggle collapses it to icons.
        const sidebar = page.locator('[data-slot="sidebar"][data-state]');
        await expect(sidebar).toHaveAttribute("data-state", "expanded");
        await toggle.click();
        await expect(sidebar).toHaveAttribute("data-state", "collapsed");
        await expectNoHorizontalScroll(page);
        await toggle.click();
        await expect(sidebar).toHaveAttribute("data-state", "expanded");
        return;
      }
      await expect(page.getByRole("link", { name: "Machines", exact: true })).toBeHidden();
      await toggle.click();
      const drawer = page.getByRole("dialog");
      await drawer.getByRole("link", { name: "Machines", exact: true }).click();
      await expect(page).toHaveURL(/\/machines$/);
      await expect(drawer).toBeHidden(); // closes after choosing a page
    });
  });
}

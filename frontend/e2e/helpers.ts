import { expect, type Page } from "@playwright/test";

export const API = process.env.E2E_API_URL ?? "http://127.0.0.1:8000";
// An existing admin account in the target database (create one with
// `uv run predmaint-api create-admin`). Never hard-coded: it is a real account.
export const ADMIN = { email: requiredEnv("E2E_ADMIN_EMAIL"), password: requiredEnv("E2E_ADMIN_PASSWORD") };
// Created by the suite itself (empty stage); used only against a local database.
export const ENGINEER = { email: "engineer.e2e@example.com", password: "Engineer-e2e-pass-1", name: "Erin Engineer" };
export const VIEWER = { email: "viewer.e2e@example.com", password: "Viewer-e2e-pass-1", name: "Val Viewer" };

function requiredEnv(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`Set ${name} to run the end-to-end tests (see frontend/README.md).`);
  return value;
}

interface Session {
  access_token: string;
  expires_in: number;
  user: Record<string, unknown>;
}

// One session per user for the whole run: the API allows 10 logins per minute
// per client address, and the suite must pass against those real limits.
const sessions = new Map<string, Session>();

export async function apiLogin(email: string, password: string): Promise<Session> {
  const cached = sessions.get(email);
  if (cached) return cached;
  const session = await freshLogin(email, password);
  sessions.set(email, session);
  return session;
}

async function freshLogin(email: string, password: string): Promise<Session> {
  const response = await fetch(`${API}/api/v1/auth/login`, {
    method: "POST",
    body: new URLSearchParams({ username: email, password }),
  });
  if (!response.ok) throw new Error(`Login failed for ${email}: ${response.status} ${await response.text()}`);
  return (await response.json()) as Session;
}

export async function apiGet<T>(token: string, path: string): Promise<T> {
  const response = await fetch(`${API}/api/v1${path}`, { headers: { Authorization: `Bearer ${token}` } });
  if (!response.ok) throw new Error(`GET ${path}: ${response.status} ${await response.text()}`);
  return (await response.json()) as T;
}

export async function apiPost<T>(token: string, path: string, body: unknown): Promise<{ status: number; data: T }> {
  const response = await fetch(`${API}/api/v1${path}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return { status: response.status, data: (await response.json().catch(() => null)) as T };
}

/** Sign in without the UI: the session is placed where the app reads it before the page loads. */
export async function signIn(page: Page, who: { email: string; password: string }): Promise<Session> {
  const session = await apiLogin(who.email, who.password);
  const stored = { token: session.access_token, expiresAt: Date.now() + session.expires_in * 1000, user: session.user };
  await page.addInitScript((value) => {
    window.sessionStorage.setItem("predmaint.session", value);
  }, JSON.stringify(stored));
  return session;
}

/** Fail the test on uncaught page errors or React errors logged to the console. */
export function watchForErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(`pageerror: ${error.message}`));
  page.on("console", (message) => {
    if (message.type() !== "error") return;
    const text = message.text();
    // Expected: failed requests the test provokes on purpose are reported by the browser.
    if (/Failed to load resource|ERR_|WebSocket connection/.test(text)) return;
    errors.push(`console: ${text}`);
  });
  return errors;
}

export async function expectNoHorizontalScroll(page: Page): Promise<void> {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow, "page should not scroll horizontally").toBeLessThanOrEqual(1);
}

export interface Machine {
  id: number;
  asset_tag: string;
  name: string;
  current_risk_level: string | null;
  machine_type: { code: string; monitoring_profile: string };
}

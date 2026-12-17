"use client";

/**
 * Notification preferences of this browser.
 *
 * The API has no per-user preference storage, so these settings live in
 * `localStorage` and apply to this browser only. The UI says so.
 */
import { useSyncExternalStore } from "react";

import type { Severity } from "@/lib/api/types";

export interface Preferences {
  /** Show a pop-up for live events of these severities. */
  toastSeverities: Severity[];
  /** Include replayed events (sent again after a reconnect) in pop-ups. */
  toastReplayed: boolean;
}

const KEY = "predmaint.preferences";
export const DEFAULT_PREFERENCES: Preferences = {
  toastSeverities: ["critical", "warning"],
  toastReplayed: false,
};

const listeners = new Set<() => void>();
let cache: Preferences | null = null;

function read(): Preferences {
  if (cache) return cache;
  try {
    const raw = window.localStorage.getItem(KEY);
    cache = raw ? { ...DEFAULT_PREFERENCES, ...(JSON.parse(raw) as Partial<Preferences>) } : DEFAULT_PREFERENCES;
  } catch {
    cache = DEFAULT_PREFERENCES;
  }
  return cache;
}

export function getPreferences(): Preferences {
  return typeof window === "undefined" ? DEFAULT_PREFERENCES : read();
}

export function setPreferences(next: Preferences): void {
  cache = next;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Unavailable storage: keep the choice for this page view only.
  }
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function usePreferences(): Preferences {
  return useSyncExternalStore(subscribe, getPreferences, () => DEFAULT_PREFERENCES);
}

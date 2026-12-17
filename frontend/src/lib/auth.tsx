"use client";

/**
 * Authentication state.
 *
 * The access token is kept in memory and mirrored to `sessionStorage`, so it
 * survives a page reload but not closing the tab, and it is never sent to the
 * Next.js server. The token's own expiry is honoured: the session ends at that
 * moment rather than on the next failed request.
 *
 * Trade-off: script running in the page can read the token. A server-side
 * session with an httpOnly cookie would avoid that, but the API also needs the
 * token for its WebSocket, which cannot carry custom headers from a browser.
 */
import { useQueryClient } from "@tanstack/react-query";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  useSyncExternalStore,
} from "react";

import { api, setAuthToken, setUnauthorizedHandler } from "@/lib/api/client";
import type { TokenOut, User, UserRole } from "@/lib/api/types";

const STORAGE_KEY = "predmaint.session";

interface StoredSession {
  token: string;
  expiresAt: number;
  user: User;
}

export type SessionEndReason = "logout" | "expired" | "unauthorized";

interface AuthContextValue {
  user: User | null;
  token: string | null;
  ready: boolean;
  /** Why the last session ended; the route guard uses it to choose where to go. */
  endReason: SessionEndReason | null;
  login: (email: string, password: string) => Promise<User>;
  logout: (reason?: SessionEndReason) => void;
  setUser: (user: User) => void;
  hasRole: (minimum: UserRole) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

const ROLE_RANK: Record<UserRole, number> = { viewer: 0, engineer: 1, admin: 2 };

export function roleAtLeast(role: UserRole | undefined, minimum: UserRole): boolean {
  return role !== undefined && ROLE_RANK[role] >= ROLE_RANK[minimum];
}

function readSession(): StoredSession | null {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const session = JSON.parse(raw) as StoredSession;
    return session.expiresAt > Date.now() ? session : null;
  } catch {
    return null;
  }
}

function writeSession(session: StoredSession | null): void {
  setAuthToken(session?.token ?? null);
  try {
    if (session) window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(session));
    else window.sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    // Storage can be unavailable (private mode); the in-memory session still works.
  }
}

const subscribeNoop = () => () => {};

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const queryClient = useQueryClient();
  // The server render has no session; the client reads it after hydration.
  const hydrated = useSyncExternalStore(subscribeNoop, () => true, () => false);
  const [session, setSession] = useState<StoredSession | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [endReason, setEndReason] = useState<SessionEndReason | null>(null);

  useEffect(() => {
    if (!hydrated || loaded) return;
    const stored = readSession();
    setAuthToken(stored?.token ?? null);
    // eslint-disable-next-line react-hooks/set-state-in-effect -- one-time read of browser storage
    setSession(stored);
    setLoaded(true);
  }, [hydrated, loaded]);

  // Ending a session only clears it. The dashboard's route guard is the one
  // place that navigates, so two redirects can never race each other.
  const logout = useCallback(
    (reason: SessionEndReason = "logout") => {
      writeSession(null);
      setSession(null);
      setEndReason(reason);
      queryClient.clear();
    },
    [queryClient],
  );

  useEffect(() => {
    setUnauthorizedHandler(() => logout("unauthorized"));
  }, [logout]);

  // End the session exactly when the token expires.
  useEffect(() => {
    if (!session) return;
    const timer = window.setTimeout(() => logout("expired"), session.expiresAt - Date.now());
    return () => window.clearTimeout(timer);
  }, [session, logout]);

  const login = useCallback(async (email: string, password: string) => {
    const result = await api<TokenOut>("/auth/login", {
      form: { username: email, password },
      anonymous: true,
    });
    const next: StoredSession = {
      token: result.access_token,
      expiresAt: Date.now() + result.expires_in * 1000,
      user: result.user,
    };
    writeSession(next);
    setSession(next);
    setEndReason(null);
    return result.user;
  }, []);

  const setUser = useCallback((user: User) => {
    setSession((current) => {
      if (!current) return current;
      const next = { ...current, user };
      writeSession(next);
      return next;
    });
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user: session?.user ?? null,
      token: session?.token ?? null,
      ready: loaded,
      endReason,
      login,
      logout,
      setUser,
      hasRole: (minimum) => roleAtLeast(session?.user.role, minimum),
    }),
    [session, loaded, endReason, login, logout, setUser],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used inside <AuthProvider>");
  return context;
}

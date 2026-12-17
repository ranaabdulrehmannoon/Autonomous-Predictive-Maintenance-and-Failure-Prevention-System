/**
 * Thin, typed wrapper around `fetch` for the FastAPI backend.
 *
 * - Adds the bearer token supplied by the auth layer.
 * - Turns the backend's error envelope (`{"error": {code, message, details,
 *   request_id}}`) into an `ApiError` the UI can show.
 * - Reports 401 responses to the auth layer so an expired session ends cleanly.
 */

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(
  /\/$/,
  "",
);
export const API_PREFIX = "/api/v1";

/** WebSocket URL for an API path, e.g. `wsUrl("/ws/events")`. */
export function wsUrl(path: string): string {
  return `${API_URL.replace(/^http/, "ws")}${API_PREFIX}${path}`;
}

export interface FieldIssue {
  field: string;
  message: string;
  type?: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;
  readonly requestId: string | null;

  constructor(status: number, code: string, message: string, details: unknown, requestId: string | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }

  /** Per-field validation messages, when the server sent them. */
  get fieldIssues(): FieldIssue[] {
    return Array.isArray(this.details)
      ? this.details.filter(
          (item): item is FieldIssue =>
            typeof item === "object" && item !== null && "field" in item && "message" in item,
        )
      : [];
  }
}

let currentToken: string | null = null;
let onUnauthorized: () => void = () => {};

/**
 * Set the token sent with requests. Called synchronously whenever the session
 * changes, so no request can run with a stale or missing token.
 */
export function setAuthToken(token: string | null): void {
  currentToken = token;
}

/** Register what happens when the API rejects the token (the session ends). */
export function setUnauthorizedHandler(handler: () => void): void {
  onUnauthorized = handler;
}

export type QueryValue = string | number | boolean | null | undefined | Array<string | number>;

export interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  query?: Record<string, QueryValue>;
  json?: unknown;
  form?: Record<string, string>;
  signal?: AbortSignal;
  /** Skip the token (login). */
  anonymous?: boolean;
}

export function buildQuery(query: Record<string, QueryValue> | undefined): string {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(value)) value.forEach((item) => params.append(key, String(item)));
    else params.set(key, String(value));
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

export async function api<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = options.anonymous ? null : currentToken;
  if (token) headers.Authorization = `Bearer ${token}`;

  let body: BodyInit | undefined;
  if (options.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.json);
  } else if (options.form) {
    body = new URLSearchParams(options.form);
  }

  let response: Response;
  try {
    response = await fetch(`${API_URL}${API_PREFIX}${path}${buildQuery(options.query)}`, {
      method: options.method ?? (body ? "POST" : "GET"),
      headers,
      body,
      signal: options.signal,
      cache: "no-store",
    });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError(
      0,
      "network_error",
      `Cannot reach the API at ${API_URL}. Is the backend running?`,
      null,
      null,
    );
  }

  if (response.status === 204) return undefined as T;
  const text = await response.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    const envelope = (data as { error?: { code?: string; message?: string; details?: unknown; request_id?: string } } | null)?.error;
    const error = new ApiError(
      response.status,
      envelope?.code ?? `http_${response.status}`,
      envelope?.message ?? `Request failed with status ${response.status}.`,
      envelope?.details ?? null,
      envelope?.request_id ?? response.headers.get("X-Request-ID"),
    );
    if (response.status === 401 && token) onUnauthorized();
    throw error;
  }
  return data as T;
}

/** A readable message for any thrown value. */
export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error) return error.message;
  return "Something went wrong.";
}

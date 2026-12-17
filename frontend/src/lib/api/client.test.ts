import { afterEach, describe, expect, it, vi } from "vitest";

import { api, ApiError, buildQuery, setAuthToken, setUnauthorizedHandler, wsUrl } from "@/lib/api/client";

function respond(status: number, body: unknown, headers: Record<string, string> = {}) {
  // A fresh Response per call: a body can only be read once.
  return vi.fn().mockImplementation(
    async () =>
      new Response(body === undefined ? null : JSON.stringify(body), {
        status,
        headers: { "Content-Type": "application/json", ...headers },
      }),
  );
}

afterEach(() => {
  setAuthToken(null);
  setUnauthorizedHandler(() => {});
  vi.unstubAllGlobals();
});

describe("buildQuery", () => {
  it("drops empty values and repeats arrays", () => {
    expect(buildQuery({ a: 1, b: undefined, c: null, d: "", e: false, f: [1, 2] })).toBe("?a=1&e=false&f=1&f=2");
    expect(buildQuery({})).toBe("");
    expect(buildQuery(undefined)).toBe("");
  });
});

describe("api", () => {
  it("sends the bearer token and JSON body, and parses JSON", async () => {
    const fetch = respond(200, { ok: true });
    vi.stubGlobal("fetch", fetch);
    setAuthToken("token-123");

    const result = await api<{ ok: boolean }>("/machines", { json: { name: "x" }, query: { page: 2 } });

    expect(result).toEqual({ ok: true });
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe("http://127.0.0.1:8000/api/v1/machines?page=2");
    expect(init.method).toBe("POST");
    expect(init.headers.Authorization).toBe("Bearer token-123");
    expect(init.headers["Content-Type"]).toBe("application/json");
    expect(init.body).toBe('{"name":"x"}');
  });

  it("sends forms URL-encoded and omits the token for anonymous calls", async () => {
    const fetch = respond(200, {});
    vi.stubGlobal("fetch", fetch);
    setAuthToken("token-123");

    await api("/auth/login", { form: { username: "a@b.c", password: "p w" }, anonymous: true });

    const init = fetch.mock.calls[0][1];
    expect(init.headers.Authorization).toBeUndefined();
    expect(String(init.body)).toBe("username=a%40b.c&password=p+w");
  });

  it("turns the error envelope into an ApiError with field issues", async () => {
    vi.stubGlobal(
      "fetch",
      respond(422, {
        error: {
          code: "validation_error",
          message: "The request is invalid.",
          details: [{ field: "asset_tag", message: "String should match pattern", type: "string_pattern_mismatch" }],
          request_id: "req-9",
        },
      }),
    );

    const error = await api("/machines", { json: {} }).catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(ApiError);
    const apiError = error as ApiError;
    expect(apiError.status).toBe(422);
    expect(apiError.code).toBe("validation_error");
    expect(apiError.requestId).toBe("req-9");
    expect(apiError.fieldIssues).toEqual([{ field: "asset_tag", message: "String should match pattern", type: "string_pattern_mismatch" }]);
  });

  it("ends the session on 401 only when a token was sent", async () => {
    const unauthorized = vi.fn();
    setUnauthorizedHandler(unauthorized);
    vi.stubGlobal("fetch", respond(401, { error: { code: "not_authenticated", message: "Expired." } }));

    await expect(api("/auth/login", { anonymous: true })).rejects.toThrow("Expired.");
    expect(unauthorized).not.toHaveBeenCalled();

    setAuthToken("stale");
    await expect(api("/machines")).rejects.toMatchObject({ status: 401 });
    expect(unauthorized).toHaveBeenCalledTimes(1);
  });

  it("reports an unreachable server as a network error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    await expect(api("/machines")).rejects.toMatchObject({ code: "network_error", status: 0 });
  });

  it("handles 204 and non-JSON error bodies", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
    await expect(api("/auth/me/password", { json: {} })).resolves.toBeUndefined();

    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html>Bad gateway</html>", { status: 502 })));
    await expect(api("/machines")).rejects.toMatchObject({ status: 502, code: "http_502" });
  });
});

describe("wsUrl", () => {
  it("derives the WebSocket URL from the API URL", () => {
    expect(wsUrl("/ws/events")).toBe("ws://127.0.0.1:8000/api/v1/ws/events");
  });
});

import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, checkAccess, getEvaluation, setApiKey, uploadBundle } from "../src/lib/api";

afterEach(() => {
  vi.unstubAllGlobals();
  setApiKey(null);
});

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("LIVE API client", () => {
  it("turns a 422 into the file, row and field", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => json({ detail: { file: "orders.csv", row: 4, field: "quantity", message: "invalid integer" } }, 422)),
    );
    const err = await uploadBundle("https://x.example", new Blob(["zip"])).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.rowError).toEqual({ file: "orders.csv", row: 4, field: "quantity", message: "invalid integer" });
  });

  it("sends no cookies or referrer, refuses redirects, and checks responses", async () => {
    const f = vi.fn(async (_url: string, _init?: RequestInit) => json({ evaluation_id: "zz", state: "done" }));
    vi.stubGlobal("fetch", f);
    await expect(getEvaluation("https://x.example", "a".repeat(32))).rejects.toThrow();
    const init = f.mock.calls[0]?.[1];
    expect(init?.credentials).toBe("omit");
    expect(init?.referrerPolicy).toBe("no-referrer");
    expect(init?.redirect).toBe("error");
  });

  it("never builds a path from a bad id", async () => {
    const f = vi.fn();
    vi.stubGlobal("fetch", f);
    await expect(getEvaluation("https://x.example", "../../admin")).rejects.toThrow(ApiError);
    expect(f).not.toHaveBeenCalled();
  });

  it("refuses an oversize zip before sending it", async () => {
    const f = vi.fn();
    vi.stubGlobal("fetch", f);
    const big = new Blob([new Uint8Array(10 * 1024 * 1024 + 1)]);
    await expect(uploadBundle("https://x.example", big)).rejects.toThrow(/10 MB/);
    expect(f).not.toHaveBeenCalled();
  });

  it("sends X-API-Key only when a key is set", async () => {
    const f = vi.fn(async (_url: string, _init?: RequestInit) => json({ policies: [] }));
    vi.stubGlobal("fetch", f);
    await checkAccess("https://x.example");
    expect(new Headers(f.mock.calls[0]?.[1]?.headers).has("X-API-Key")).toBe(false);
    setApiKey("  s3cret  ");
    await checkAccess("https://x.example");
    expect(new Headers(f.mock.calls[1]?.[1]?.headers).get("X-API-Key")).toBe("s3cret");
  });

  it("explains a 401 from a server that needs a key", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ detail: "Missing or invalid X-API-Key header" }, 401)));
    await expect(checkAccess("https://x.example")).rejects.toThrow(/needs an API key/);
    setApiKey("wrong");
    await expect(checkAccess("https://x.example")).rejects.toThrow(/didn't accept that API key/);
  });
});

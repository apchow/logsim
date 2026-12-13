import { afterEach, describe, expect, it } from "vitest";
import { normalizeServerUrl, ServerUrlError, setAllowLocalHttp } from "../src/lib/server";

describe("LIVE server address", () => {
  it.each([
    ["https://logsim.example.com", "https://logsim.example.com"],
    ["https://logsim.example.com/", "https://logsim.example.com"],
    ["  https://logsim.example.com:8443/api/ ", "https://logsim.example.com:8443/api"],
    ["http://localhost:8000", "http://localhost:8000"],
    ["http://127.0.0.1:8000", "http://127.0.0.1:8000"],
    ["http://[::1]:8000", "http://[::1]:8000"],
  ])("accepts %s", (input, out) => {
    expect(normalizeServerUrl(input)).toBe(out);
  });

  it.each([
    "",
    "logsim.example.com",
    "http://logsim.example.com",
    "http://192.168.1.10:8000",
    "http://localhost.evil.com",
    "ftp://logsim.example.com",
    "javascript:alert(1)",
    "https://user:pass@logsim.example.com",
    "https://logsim.example.com/?token=1",
    "https://logsim.example.com/#x",
  ])("refuses %s", (input) => {
    expect(() => normalizeServerUrl(input)).toThrow(ServerUrlError);
  });
});

describe("inside the Android and iPhone apps", () => {
  afterEach(() => setAllowLocalHttp(true));

  it("accepts https only, even for localhost", () => {
    setAllowLocalHttp(false);
    expect(normalizeServerUrl("https://logsim.example.com")).toBe("https://logsim.example.com");
    expect(() => normalizeServerUrl("http://localhost:8000")).toThrow(ServerUrlError);
    expect(() => normalizeServerUrl("http://127.0.0.1:8000")).toThrow(/must use https/);
  });
});

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import { parseReport } from "../src/lib/report";
import * as storage from "../src/lib/storage";

const report = parseReport(
  JSON.parse(readFileSync(join(__dirname, "../../examples/byod_template/example_report/pilot_report.json"), "utf-8")),
);

describe("history on this device", () => {
  beforeEach(() => localStorage.clear());

  it("keeps the newest reports, at most MAX_HISTORY", async () => {
    for (let i = 0; i < storage.MAX_HISTORY + 3; i++) {
      await storage.addHistory({ id: `r${i}`, savedAt: "", source: "live", server: null, label: `run ${i}`, report, markdown: "# x" });
    }
    const items = await storage.loadHistory();
    expect(items).toHaveLength(storage.MAX_HISTORY);
    expect(items[0]?.id).toBe(`r${storage.MAX_HISTORY + 2}`);
  });

  it("drops tampered entries instead of rendering them", async () => {
    localStorage.setItem("logsim.history", JSON.stringify([{ id: "x", markdown: "", report: { evil: true } }]));
    expect(await storage.loadHistory()).toEqual([]);
    localStorage.setItem("logsim.history", "not json");
    expect(await storage.loadHistory()).toEqual([]);
  });

  it("clearAll forgets the server and the reports", async () => {
    await storage.setServer("https://x.example");
    await storage.setMode("live");
    await storage.clearAll();
    expect(await storage.getServer()).toBeNull();
    expect(await storage.getMode()).toBe("demo");
  });
});

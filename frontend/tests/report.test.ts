import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { parseReport, ReportFormatError, reproduceCommand, scenarioViews } from "../src/lib/report";

const committed = JSON.parse(
  readFileSync(join(__dirname, "../../examples/byod_template/example_report/pilot_report.json"), "utf-8"),
);

describe("pilot report schema", () => {
  it("accepts the committed example report", () => {
    const r = parseReport(committed);
    expect(r.config_hash).toBe(committed.config_hash);
    expect(r.results_sha256).toBe(committed.results_sha256);
    expect(r.bundle.dataset_sha256).toBe(committed.bundle.dataset_sha256);
  });

  it("rejects things that aren't reports, naming the field", () => {
    expect(() => parseReport({})).toThrow(ReportFormatError);
    const bad = structuredClone(committed);
    bad.results_sha256 = "not-a-hash";
    expect(() => parseReport(bad)).toThrow(/results_sha256/);
    expect(() => parseReport("<script>alert(1)</script>")).toThrow(ReportFormatError);
  });
});

describe("dashboard numbers come from the engine, not the app", () => {
  const r = parseReport(committed);
  const views = scenarioViews(r);

  it("one view per evaluated scenario", () => {
    expect(views.map((v) => v.scenario)).toEqual(committed.config.evaluate.scenarios);
  });

  it("recommended policy and cost per return are the impact section's own values", () => {
    for (const v of views) {
      const imp = committed.impact.scenarios.find((s: { scenario_id: string }) => s.scenario_id === v.scenario);
      expect(v.recommended.policy_id).toBe(imp.recommended_policy);
      expect(v.costPerReturnNow).toBe(imp.cost_per_order_now);
      expect(v.costPerReturnAfter).toBe(imp.cost_per_order_after);
      expect(v.baseline.policy_id).toBe(committed.config.evaluate.baseline);
    }
  });

  it("uplift rows are the engine's paired comparisons", () => {
    const v = views.find((x) => x.recommended.policy_id !== x.baseline.policy_id);
    expect(v).toBeDefined();
    const row = committed.comparison.find(
      (c: { scenario_id: string; policy_id: string; metric: string }) =>
        c.scenario_id === v!.scenario && c.policy_id === v!.recommended.policy_id && c.metric === "on_time_delivery_rate",
    );
    expect(v!.onTimeUplift?.uplift_abs).toBe(row.uplift_abs);
    expect(v!.onTimeUplift?.p_value_holm).toBe(row.p_value_holm);
  });

  it("without an impact section the dashboard shows the baseline only", () => {
    const noImpact = structuredClone(committed);
    delete noImpact.impact;
    for (const v of scenarioViews(parseReport(noImpact))) {
      expect(v.recommended.policy_id).toBe(v.baseline.policy_id);
      expect(v.costPerReturnNow).toBeNull();
    }
  });

  it("reproduce command matches the CLI flags", () => {
    const cmd = reproduceCommand(r);
    expect(cmd).toContain("--first-seed 1 --n-seeds 5");
    expect(cmd).toContain("--annual-orders 50000");
    expect(cmd).toContain(`--scenarios ${committed.config.evaluate.scenarios.join(",")}`);
  });
});

describe("parseReport keeps the whole report", () => {
  it("keeps fields the screens don't read, so exports can recompute the hashes", () => {
    const raw = JSON.parse(JSON.stringify(committed)) as Record<string, unknown>;
    const parsed = parseReport(raw) as unknown as Record<string, unknown>;
    expect(parsed).toEqual(raw);
    expect(JSON.stringify(parsed)).toBe(JSON.stringify(raw));
    expect(parsed).toHaveProperty("results_sha256_by_policy");
    expect(parsed).toHaveProperty("config.simulation");
  });
});

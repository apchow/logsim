// The pilot report as written by `logisticsbt evaluate` (pilot_report.json). The app only reads numbers that
// the engine computed; it never recalculates a KPI, an interval or a recommendation.
import { z } from "zod";

const cell = z.object({ mean: z.number(), ci95_half_width: z.number() });
const range = z.object({ mean: z.number(), low: z.number(), high: z.number() });

export const summaryRow = z.object({
  scenario_id: z.string(),
  policy_id: z.string(),
  n_seeds: z.number().int(),
  on_time_delivery_rate: cell,
  total_cost: cell,
  fill_rate: cell,
  constraint_violations: cell,
  empty_miles_km: cell.optional(),
  net_cost_after_recovery: cell.optional(),
});

export const comparisonRow = z.object({
  scenario_id: z.string(),
  policy_id: z.string(),
  metric: z.string(),
  uplift_abs: z.number(),
  uplift_pct: z.number().nullable().optional(),
  ci_95_low: z.number(),
  ci_95_high: z.number(),
  p_value_holm: z.number(),
  statistically_significant: z.boolean().optional(),
});

export const impactScenario = z.object({
  scenario_id: z.string(),
  recommended_policy: z.string(),
  cost_per_order_now: z.number(),
  cost_per_order_after: z.number(),
  cost_saving: range.extend({ p_holm: z.number() }).nullable(),
  extra_on_time_orders: range.extend({ p_holm: z.number() }).nullable(),
  on_time_value: range.nullable(),
  total: range.nullable(),
});

const sha256 = z.string().regex(/^[0-9a-f]{64}$/);

export const pilotReport = z.object({
  config: z.object({
    evaluate: z.object({
      seeds: z.array(z.number().int()).min(1),
      scenarios: z.array(z.string()).min(1),
      policies: z.array(z.string()).min(1),
      baseline: z.string(),
      horizon_minutes: z.number(),
    }),
  }),
  config_hash: z.string().regex(/^[0-9a-f]{16}$/),
  results_sha256: sha256,
  n_runs: z.number().int(),
  bundle: z.object({
    source_dir: z.string(),
    counts: z.record(z.string(), z.number()),
    dataset_sha256: sha256,
    defaults: z.array(z.string()),
    synthetic: z.boolean(),
  }),
  provenance: z.object({
    git_commit: z.string(),
    git_dirty: z.boolean(),
    uv_lock_hash: z.string(),
    python: z.string(),
    numpy: z.string(),
  }),
  summary: z.array(summaryRow).min(1),
  comparison: z.array(comparisonRow),
  scenario_notes: z.array(z.string()),
  impact: z
    .object({
      economics: z.object({
        annual_orders: z.number(),
        currency: z.string(),
        currency_per_cost_unit: z.number(),
        value_per_on_time_order: z.number().nullable(),
        simulated_orders: z.number(),
      }),
      scenarios: z.array(impactScenario),
    })
    .optional(),
});

export type PilotReport = z.infer<typeof pilotReport>;
export type SummaryRow = z.infer<typeof summaryRow>;

export class ReportFormatError extends Error {}

/** Validate untrusted JSON (from a server, a file or storage) before any screen reads it. */
export function parseReport(raw: unknown): PilotReport {
  const res = pilotReport.safeParse(raw);
  if (!res.success) {
    const first = res.error.issues[0];
    throw new ReportFormatError(
      `This isn't a logsim pilot report: ${first ? `${first.path.join(".") || "(root)"}: ${first.message}` : "unknown problem"}`,
    );
  }
  // Return the whole report as received, not the parsed copy: the schema checks the fields the screens read,
  // but zod drops keys it doesn't list, and exports and history must keep every field (config.simulation,
  // scenario_definitions, results_sha256_by_policy, replay_fidelity, ...) so the hashes can be recomputed.
  return raw as PilotReport;
}

export interface ScenarioView {
  scenario: string;
  baseline: SummaryRow;
  recommended: SummaryRow;
  costPerReturnNow: number | null;
  costPerReturnAfter: number | null;
  currency: string;
  onTimeUplift: z.infer<typeof comparisonRow> | null;
  costUplift: z.infer<typeof comparisonRow> | null;
  invalidPolicies: string[];
}

/**
 * One card per scenario. The recommended policy and cost per return come from the report's `impact`
 * section (computed by the engine). Without it the dashboard shows the baseline only and says why.
 */
export function scenarioViews(report: PilotReport): ScenarioView[] {
  const { baseline, scenarios } = report.config.evaluate;
  return scenarios.map((scenario) => {
    const rows = report.summary.filter((r) => r.scenario_id === scenario);
    const base = rows.find((r) => r.policy_id === baseline);
    if (!base) throw new ReportFormatError(`No ${baseline} row for scenario ${scenario}`);
    const imp = report.impact?.scenarios.find((s) => s.scenario_id === scenario);
    const rec = imp ? rows.find((r) => r.policy_id === imp.recommended_policy) ?? base : base;
    const cmp = (metric: string) =>
      rec.policy_id === base.policy_id
        ? null
        : report.comparison.find(
            (c) => c.scenario_id === scenario && c.policy_id === rec.policy_id && c.metric === metric,
          ) ?? null;
    return {
      scenario,
      baseline: base,
      recommended: rec,
      costPerReturnNow: imp?.cost_per_order_now ?? null,
      costPerReturnAfter: imp?.cost_per_order_after ?? null,
      currency: report.impact?.economics.currency ?? "cost units",
      onTimeUplift: cmp("on_time_delivery_rate"),
      costUplift: cmp("total_cost"),
      invalidPolicies: rows.filter((r) => r.constraint_violations.mean > 0.5).map((r) => r.policy_id),
    };
  });
}

/** The CLI command that reproduces this report from the same bundle. */
export function reproduceCommand(report: PilotReport, bundlePath = "your_bundle/"): string {
  const ev = report.config.evaluate;
  const seeds = ev.seeds;
  const contiguous = seeds.every((s, i) => i === 0 || s === (seeds[i - 1] ?? 0) + 1);
  const parts = [
    "uv run logisticsbt evaluate",
    `--bundle ${bundlePath}`,
    contiguous ? `--first-seed ${seeds[0]} --n-seeds ${seeds.length}` : `# seeds ${seeds.join(",")}`,
    `--scenarios ${ev.scenarios.join(",")}`,
    `--policies ${ev.policies.join(",")}`,
  ];
  const e = report.impact?.economics;
  if (e) {
    parts.push(`--annual-orders ${e.annual_orders}`);
    if (e.currency !== "cost units") parts.push(`--currency ${JSON.stringify(e.currency)}`);
    if (e.currency_per_cost_unit !== 1) parts.push(`--currency-per-cost-unit ${e.currency_per_cost_unit}`);
    if (e.value_per_on_time_order !== null) parts.push(`--value-per-on-time-order ${e.value_per_on_time_order}`);
  }
  return parts.join(" ");
}

export const pct = (x: number, digits = 1) => `${(100 * x).toFixed(digits)} %`;
export const num = (x: number, digits = 0) =>
  x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

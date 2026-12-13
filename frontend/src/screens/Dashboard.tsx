import { Button, Card, Notice, Stat } from "../components/ui";
import { num, pct, scenarioViews } from "../lib/report";
import { useApp } from "../state";

export function Dashboard() {
  const { current, go } = useApp();
  if (!current) {
    return (
      <Card title="Dashboard">
        <p className="mb-3 text-sm text-slate-300">Open the example, run an evaluation, or pick one from History.</p>
        <Button onClick={() => go({ name: "home" })}>Go home</Button>
      </Card>
    );
  }
  const { report } = current;
  const ev = report.config.evaluate;
  const views = scenarioViews(report);

  return (
    <div className="flex flex-col gap-4">
      <Card>
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h1 className="text-xl font-bold" data-testid="dashboard-title">
              {current.label}
            </h1>
            <p className="mt-1 text-xs text-slate-400">
              {ev.policies.length} policies × {ev.scenarios.length} scenarios × {ev.seeds.length} seeds = {report.n_runs} runs
              · baseline <span className="font-mono">{ev.baseline}</span>
            </p>
          </div>
          <Button variant="secondary" onClick={() => go({ name: "report" })}>
            Full report
          </Button>
        </div>
        {report.bundle.synthetic ? (
          <div className="mt-3">
            <Notice tone="warn">These numbers come from synthetic example data, not a real network.</Notice>
          </div>
        ) : null}
        {!report.impact ? (
          <div className="mt-3">
            <Notice>
              This run has no yearly impact section, so cost per return and the recommended policy aren't shown. Re-run
              with returns per year set.
            </Notice>
          </div>
        ) : null}
      </Card>

      {views.map((v) => {
        const switching = v.recommended.policy_id !== v.baseline.policy_id;
        const sig = v.onTimeUplift ? v.onTimeUplift.p_value_holm < 0.05 : false;
        return (
          <Card key={v.scenario} title={<span className="font-mono text-sm">{v.scenario}</span>}>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Stat
                label="On time now"
                value={pct(v.baseline.on_time_delivery_rate.mean)}
                sub={`± ${pct(v.baseline.on_time_delivery_rate.ci95_half_width)}`}
              />
              <Stat
                label={switching ? "On time after" : "On time (best)"}
                value={pct(v.recommended.on_time_delivery_rate.mean)}
                sub={`± ${pct(v.recommended.on_time_delivery_rate.ci95_half_width)}`}
              />
              <Stat
                label="Cost per return now"
                value={v.costPerReturnNow === null ? "—" : num(v.costPerReturnNow, 2)}
                sub={v.costPerReturnNow === null ? "needs yearly impact" : v.currency}
              />
              <Stat
                label="Cost per return after"
                value={v.costPerReturnAfter === null ? "—" : num(v.costPerReturnAfter, 2)}
                sub={v.costPerReturnAfter === null ? "needs yearly impact" : v.currency}
              />
            </div>
            <div className="mt-3 text-sm text-slate-300" data-testid={`recommendation-${v.scenario}`}>
              {report.impact ? (
                switching ? (
                  <>
                    Recommended: <span className="font-mono font-semibold text-emerald-300">{v.recommended.policy_id}</span>
                    {v.onTimeUplift ? (
                      <>
                        {" "}
                        ({v.onTimeUplift.uplift_abs >= 0 ? "+" : ""}
                        {(100 * v.onTimeUplift.uplift_abs).toFixed(1)} pp on time, 95 % CI{" "}
                        {(100 * v.onTimeUplift.ci_95_low).toFixed(1)} to {(100 * v.onTimeUplift.ci_95_high).toFixed(1)},{" "}
                        {sig ? "significant" : "not significant"} after Holm correction)
                      </>
                    ) : null}
                    .
                  </>
                ) : (
                  <>Keep the current rule: no policy beats it on on-time rate without serving fewer returns.</>
                )
              ) : (
                <>Baseline only.</>
              )}
            </div>
            {v.invalidPolicies.length ? (
              <p className="mt-2 text-xs text-amber-300">
                Hard-constraint violations, treat as invalid: {v.invalidPolicies.join(", ")}
              </p>
            ) : null}
          </Card>
        );
      })}
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import { Button, Card, Notice } from "../components/ui";
import { ApiError, getEvaluation, getReport, type EvaluationState } from "../lib/api";
import { useApp } from "../state";

export function Progress({ id }: { id: string }) {
  const { server, open, go } = useApp();
  const [state, setState] = useState<EvaluationState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const stopped = useRef(false);

  useEffect(() => {
    if (!server) return;
    stopped.current = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let failures = 0;
    const tick = async () => {
      try {
        const s = await getEvaluation(server, id);
        failures = 0;
        if (stopped.current) return;
        setState(s);
        if (s.state === "done") {
          const { report, markdown } = await getReport(server, id);
          if (stopped.current) return;
          await open({ report, markdown, source: "live", server, label: `Run ${id.slice(0, 8)}`, id });
          go({ name: "dashboard" });
          return;
        }
        if (s.state === "failed") return;
      } catch (e) {
        failures += 1;
        if (failures >= 5 || (e instanceof ApiError && e.status === 404)) {
          setError(e instanceof ApiError ? e.message : "Lost the connection to the server.");
          return;
        }
      }
      timer = setTimeout(() => void tick(), 1000);
    };
    void tick();
    return () => {
      stopped.current = true;
      if (timer) clearTimeout(timer);
    };
  }, [server, id, open, go]);

  const pctDone = state && state.total_runs > 0 ? Math.round((100 * state.done_runs) / state.total_runs) : 0;

  return (
    <Card title="Running the evaluation">
      {state ? (
        <>
          <div className="mb-2 flex justify-between text-sm">
            <span data-testid="eval-state">{state.state}</span>
            <span className="tabular-nums" data-testid="eval-progress">
              {state.done_runs} / {state.total_runs} runs
            </span>
          </div>
          <div
            className="h-3 w-full overflow-hidden rounded-full bg-slate-800"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={pctDone}
          >
            <div className="h-full bg-emerald-500 transition-all" style={{ width: `${pctDone}%` }} />
          </div>
          {state.state === "failed" ? (
            <div className="mt-3 flex flex-col gap-2">
              <Notice tone="error">{state.error ?? "The evaluation failed."}</Notice>
              <Button variant="secondary" onClick={() => go({ name: "new" })}>
                Back to the run settings
              </Button>
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-400">
              Each run is one simulated span for one seed, scenario and policy. You can leave this screen; the server keeps
              going, and you can come back to this address.
            </p>
          )}
        </>
      ) : (
        <p className="text-sm text-slate-400">Contacting the server…</p>
      )}
      {error ? (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      ) : null}
    </Card>
  );
}

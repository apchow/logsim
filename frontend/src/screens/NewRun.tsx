import { useEffect, useState } from "react";
import { Button, Card, Field, Notice, inputClass } from "../components/ui";
import { ApiError, listOptions, MAX_ZIP_BYTES, startEvaluation, uploadBundle, type BundleInfo, type RowError } from "../lib/api";
import { exampleBundleZip } from "../lib/example";
import { useApp } from "../state";

const DEFAULT_SCENARIOS = ["baseline_normal", "peak_surge_breakdown", "storm_tight_sla"];
// Every run is compared against this policy, so it is always included (the server adds it too).
const BASELINE = "current_replay";

export function NewRun() {
  const { server, go, mode, setMode } = useApp();
  const live = mode === "live";
  const [file, setFile] = useState<File | null>(null);
  const [useExample, setUseExample] = useState(true);
  const [firstSeed, setFirstSeed] = useState(1);
  const [nSeeds, setNSeeds] = useState(10);
  const [options, setOptions] = useState<{ policies: string[]; scenarios: string[] } | null>(null);
  const [scenarios, setScenarios] = useState<string[]>(DEFAULT_SCENARIOS);
  const [policies, setPolicies] = useState<string[] | null>(null);
  const [annualOrders, setAnnualOrders] = useState("");
  const [currency, setCurrency] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<{ message: string; row: RowError | null } | null>(null);
  const [bundle, setBundle] = useState<BundleInfo | null>(null);

  useEffect(() => {
    // DEMO mode sends nothing anywhere, even when a server address is still saved.
    if (!live || !server) return;
    listOptions(server)
      .then((o) => {
        setOptions(o);
        setPolicies(o.policies);
      })
      .catch(() => setOptions(null));
  }, [live, server]);

  if (!live) {
    return (
      <Card title="New run">
        <p className="mb-3 text-sm text-slate-300">
          You're in DEMO mode, which sends nothing anywhere. Runs on your own data need LIVE mode and your logsim
          server.
        </p>
        <Button onClick={() => void setMode("live")}>Switch to LIVE mode</Button>
      </Card>
    );
  }

  if (!server) {
    return (
      <Card title="New run">
        <p className="mb-3 text-sm text-slate-300">Runs happen on your own logsim server. Connect it first.</p>
        <Button onClick={() => go({ name: "server" })}>Connect your server</Button>
      </Card>
    );
  }

  const toggle = (list: string[], v: string) => (list.includes(v) ? list.filter((x) => x !== v) : [...list, v]);

  const run = async () => {
    setError(null);
    const zip = useExample ? exampleBundleZip() : file;
    if (!zip) {
      setError({ message: "Choose your bundle zip, or use the example.", row: null });
      return;
    }
    if (zip.size > MAX_ZIP_BYTES) {
      setError({ message: "The zip is larger than 10 MB.", row: null });
      return;
    }
    if (scenarios.length === 0 || (policies && new Set([BASELINE, ...policies]).size < 2)) {
      setError({ message: "Pick at least one scenario and one policy to compare with the baseline.", row: null });
      return;
    }
    const annual = annualOrders.trim() ? Number(annualOrders) : undefined;
    if (annual !== undefined && (!Number.isInteger(annual) || annual < 1)) {
      setError({ message: "Yearly returns must be a whole number above 0.", row: null });
      return;
    }
    try {
      setBusy("Uploading and checking your bundle…");
      const info = await uploadBundle(server, zip);
      setBundle(info);
      setBusy("Starting the evaluation…");
      const allPolicies = options?.policies ?? [];
      const withBaseline = policies && allPolicies.includes(BASELINE) && !policies.includes(BASELINE) ? [BASELINE, ...policies] : policies;
      const chosenPolicies = withBaseline && withBaseline.length !== allPolicies.length ? withBaseline : undefined;
      const job = await startEvaluation(server, {
        bundle_id: info.bundle_id,
        first_seed: firstSeed,
        n_seeds: nSeeds,
        scenarios,
        ...(chosenPolicies ? { policies: chosenPolicies } : {}),
        ...(annual !== undefined ? { annual_orders: annual } : {}),
        ...(annual !== undefined && currency.trim() ? { currency: currency.trim() } : {}),
      });
      go({ name: "progress", id: job.evaluation_id });
    } catch (e) {
      if (e instanceof ApiError) setError({ message: e.message, row: e.rowError });
      else setError({ message: "Something went wrong.", row: null });
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      <Card title="Your data">
        <div className="flex flex-col gap-3 text-sm">
          <label className="flex min-h-11 items-center gap-2">
            <input type="radio" name="src" checked={useExample} onChange={() => setUseExample(true)} />
            Use the example bundle (synthetic network, 40 orders)
          </label>
          <label className="flex min-h-11 items-center gap-2">
            <input type="radio" name="src" checked={!useExample} onChange={() => setUseExample(false)} />
            Upload my bundle (.zip of the CSV or Parquet tables, up to 10 MB)
          </label>
          {!useExample ? (
            <input
              aria-label="Bundle zip"
              type="file"
              accept=".zip,application/zip"
              className="text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-slate-700 file:px-3 file:py-2 file:text-slate-100"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          ) : null}
          <p className="text-xs text-slate-400">
            Table format: see Templates. The tables must sit at the top of the zip or in one folder.
          </p>
        </div>
      </Card>

      <Card title="Seeds">
        <div className="grid grid-cols-2 gap-3">
          <Field label="First seed">
            <input
              className={inputClass}
              type="number"
              min={0}
              value={firstSeed}
              onChange={(e) => setFirstSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))}
              aria-label="First seed"
            />
          </Field>
          <Field label="Number of seeds" hint="2 to 20. More seeds, tighter intervals.">
            <input
              className={inputClass}
              type="number"
              min={2}
              max={20}
              value={nSeeds}
              onChange={(e) => setNSeeds(Math.min(20, Math.max(2, Math.floor(Number(e.target.value) || 2))))}
              aria-label="Number of seeds"
            />
          </Field>
        </div>
      </Card>

      <Card title="Scenarios and policies">
        <fieldset className="mb-3">
          <legend className="mb-1 text-sm font-medium">Scenarios</legend>
          <div className="flex flex-wrap gap-2">
            {(options?.scenarios ?? DEFAULT_SCENARIOS).map((s) => (
              <label key={s} className="flex min-h-9 items-center gap-1.5 rounded-lg bg-slate-950 px-2 text-xs">
                <input type="checkbox" checked={scenarios.includes(s)} onChange={() => setScenarios(toggle(scenarios, s))} />
                {s}
              </label>
            ))}
          </div>
        </fieldset>
        <fieldset>
          <legend className="mb-1 text-sm font-medium">Policies</legend>
          {options && policies ? (
            <div className="flex flex-wrap gap-2">
              {options.policies.map((p) => (
                <label key={p} className="flex min-h-9 items-center gap-1.5 rounded-lg bg-slate-950 px-2 text-xs">
                  <input
                    type="checkbox"
                    checked={p === BASELINE || policies.includes(p)}
                    disabled={p === BASELINE}
                    onChange={() => setPolicies(toggle(policies, p))}
                  />
                  {p}
                  {p === BASELINE ? <span className="text-slate-400">(baseline, always run)</span> : null}
                </label>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-400">All policies except ppo_agent (it needs training on your data first).</p>
          )}
        </fieldset>
      </Card>

      <Card title="Yearly impact (optional)">
        <div className="grid grid-cols-2 gap-3">
          <Field label="Returns per year">
            <input
              className={inputClass}
              inputMode="numeric"
              placeholder="e.g. 50000"
              value={annualOrders}
              onChange={(e) => setAnnualOrders(e.target.value.replace(/[^0-9]/g, ""))}
              aria-label="Returns per year"
            />
          </Field>
          <Field label="Currency label">
            <input
              className={inputClass}
              maxLength={24}
              placeholder="cost units"
              value={currency}
              onChange={(e) => setCurrency(e.target.value)}
              aria-label="Currency label"
            />
          </Field>
        </div>
        <p className="mt-2 text-xs text-slate-400">
          With yearly returns set, the report adds cost per return and the recommended policy for each scenario.
        </p>
      </Card>

      {error ? (
        <Notice tone="error">
          {error.row?.file ? (
            <span className="font-mono">
              {error.row.file}
              {error.row.row ? ` row ${error.row.row}` : ""}
              {error.row.field ? ` [${error.row.field}]` : ""}:{" "}
            </span>
          ) : null}
          {error.message}
        </Notice>
      ) : null}
      {bundle && !error ? (
        <Notice tone="ok">
          Bundle accepted: {Object.entries(bundle.counts).map(([k, v]) => `${v} ${k}`).join(", ")}.
        </Notice>
      ) : null}
      <Button onClick={() => void run()} disabled={busy !== null}>
        {busy ?? "Run the evaluation"}
      </Button>
    </div>
  );
}

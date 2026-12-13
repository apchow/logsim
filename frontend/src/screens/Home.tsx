import { Button, Card, Notice } from "../components/ui";
import { exampleMarkdown, exampleReport } from "../lib/example";
import { useApp } from "../state";

export function Home() {
  const { mode, setMode, server, go, open } = useApp();

  const openDemo = async () => {
    await open(
      {
        report: exampleReport,
        markdown: exampleMarkdown,
        source: "demo",
        server: null,
        label: "Example network (demo)",
        id: `demo-${exampleReport.results_sha256.slice(0, 12)}`,
      },
      false,
    );
    go({ name: "dashboard" });
  };

  return (
    <div className="flex flex-col gap-4">
      <Card>
        <h1 className="text-2xl font-bold tracking-tight">Test dispatch rules on your returns network</h1>
        <p className="mt-2 text-sm text-slate-300">
          logsim runs every dispatch policy on your own locations, vehicles and orders across many simulated days, and
          reports on-time rate and cost with 95 % confidence intervals. Every number comes from the engine and carries
          hashes, so anyone can reproduce it.
        </p>
      </Card>

      <Card title="Mode">
        <div role="radiogroup" aria-label="Mode" className="grid grid-cols-2 gap-2">
          {(["demo", "live"] as const).map((m) => (
            <button
              key={m}
              type="button"
              role="radio"
              aria-checked={mode === m}
              onClick={() => setMode(m)}
              className={`min-h-11 rounded-xl border px-3 py-2 text-left text-sm ${
                mode === m ? "border-emerald-500 bg-emerald-950/50" : "border-slate-700 bg-slate-950"
              }`}
            >
              <div className="font-semibold">{m === "demo" ? "DEMO" : "LIVE"}</div>
              <div className="text-xs text-slate-400">
                {m === "demo" ? "The example report, offline" : "Your data on your server"}
              </div>
            </button>
          ))}
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          {mode === "demo" ? (
            <Button onClick={openDemo}>Open the example report</Button>
          ) : server ? (
            <>
              <Button onClick={() => go({ name: "new" })}>Start a run</Button>
              <Button variant="secondary" onClick={() => go({ name: "server" })}>
                Server settings
              </Button>
            </>
          ) : (
            <Button onClick={() => go({ name: "server" })}>Connect your server</Button>
          )}
        </div>
        {mode === "live" && server ? (
          <p className="mt-3 break-all text-xs text-slate-400">
            Connected to <span className="font-mono">{server}</span>
          </p>
        ) : null}
      </Card>

      {mode === "demo" ? (
        <Notice>
          DEMO shows the committed example report for a synthetic network. It works with no connection and sends nothing
          anywhere.
        </Notice>
      ) : null}
    </div>
  );
}

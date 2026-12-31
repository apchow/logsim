import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Button, Card, Hash } from "../components/ui";
import { safeName, saveFile } from "../lib/files";
import { isNative } from "../platform";
import { reproduceCommand } from "../lib/report";
import { useApp } from "../state";

// Links in the report may only go to the web over https; everything else is rendered as plain text.
const safeUrl = (url: string) => (/^https:\/\//i.test(url) ? url : "");

export function Report() {
  const { current, go } = useApp();
  if (!current) {
    return (
      <Card title="Report">
        <Button onClick={() => go({ name: "home" })}>Go home</Button>
      </Card>
    );
  }
  const { report, markdown } = current;
  const stem = safeName(`logsim_${current.label}_${report.config_hash}`);
  const prov = report.provenance;

  return (
    <div className="flex flex-col gap-4">
      <div className="no-print flex flex-wrap gap-2">
        <Button
          variant="secondary"
          onClick={() =>
            void saveFile(`${stem}.json`, new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }))
          }
        >
          Export JSON
        </Button>
        <Button
          variant="secondary"
          onClick={() => void saveFile(`${stem}.md`, new Blob([markdown], { type: "text/markdown" }))}
        >
          Export Markdown
        </Button>
        {!isNative && (
          // Phones have no print dialog inside the app; there the JSON and Markdown go to the share sheet.
          <Button variant="secondary" onClick={() => window.print()}>
            Export PDF
          </Button>
        )}
      </div>

      <Card title="Reproducibility">
        <dl>
          <Hash label="config_hash" value={report.config_hash} />
          <Hash label="results_sha256" value={report.results_sha256} />
          <Hash label="dataset_sha256" value={report.bundle.dataset_sha256} />
          <Hash label="seeds" value={report.config.evaluate.seeds.join(", ")} />
          <Hash label="code" value={`git ${prov.git_commit}${prov.git_dirty ? " (dirty tree)" : ""}, uv.lock ${prov.uv_lock_hash}`} />
          <Hash label="runtime" value={`python ${prov.python}, numpy ${prov.numpy}`} />
        </dl>
        <p className="mt-3 text-xs text-slate-400">Reproduce from the same bundle:</p>
        <pre className="mt-1 overflow-x-auto rounded-lg bg-slate-950 p-2 text-xs text-slate-200">
          <code>{reproduceCommand(report)}</code>
        </pre>
        <p className="mt-1 text-xs text-slate-400">
          Add <span className="font-mono">--verify --out folder_with_this_json</span> to check that every hash matches.
        </p>
      </Card>

      <Card>
        <article className="report-md">
          <Markdown remarkPlugins={[remarkGfm]} skipHtml urlTransform={safeUrl}>
            {markdown}
          </Markdown>
        </article>
      </Card>
    </div>
  );
}

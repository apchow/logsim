import { useEffect, useState } from "react";
import { Button, Card, Notice } from "../components/ui";
import { blankTemplate, blankTemplateZip, exampleBundleZip } from "../lib/example";
import { saveFile } from "../lib/files";
import * as storage from "../lib/storage";
import { useApp } from "../state";

export function History() {
  const { open, go } = useApp();
  const [items, setItems] = useState<storage.HistoryEntry[] | null>(null);
  const reload = () => void storage.loadHistory().then(setItems);
  useEffect(reload, []);

  return (
    <Card title="History">
      <p className="mb-3 text-xs text-slate-400">Your last {storage.MAX_HISTORY} reports, kept only on this device.</p>
      {items === null ? null : items.length === 0 ? (
        <p className="text-sm text-slate-300">No saved reports yet.</p>
      ) : (
        <ul className="flex flex-col divide-y divide-slate-800">
          {items.map((e) => (
            <li key={e.id} className="flex items-center justify-between gap-2 py-2">
              <button
                type="button"
                className="min-h-11 flex-1 text-left"
                onClick={() => {
                  void open({ ...e }, false).then(() => go({ name: "dashboard" }));
                }}
              >
                <div className="text-sm font-medium">{e.label}</div>
                <div className="text-xs text-slate-400">
                  {new Date(e.savedAt).toLocaleString()} · {e.source.toUpperCase()} ·{" "}
                  <span className="font-mono">{e.report.config_hash}</span>
                </div>
              </button>
              <Button
                variant="secondary"
                aria-label={`Delete ${e.label}`}
                onClick={() => void storage.removeHistory(e.id).then(reload)}
              >
                Delete
              </Button>
            </li>
          ))}
        </ul>
      )}
      <div className="mt-4">
        <Button
          variant="danger"
          onClick={() => {
            if (window.confirm("Delete all reports and the server address from this device?")) {
              void storage.clearAll().then(() => window.location.reload());
            }
          }}
        >
          Clear everything on this device
        </Button>
      </div>
    </Card>
  );
}

export function Templates() {
  return (
    <div className="flex flex-col gap-4">
      <Card title="Bring your own data">
        <p className="text-sm text-slate-300">
          A bundle is a folder of tables named as below, zipped. <span className="font-mono">locations</span>,{" "}
          <span className="font-mono">vehicles</span>, <span className="font-mono">skus</span> and{" "}
          <span className="font-mono">orders</span> are required; the others get named defaults that the report lists. Add a{" "}
          <span className="font-mono">dispatch_log</span> table to compare against a replay of your own decisions.
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          <Button onClick={() => void saveFile("logsim_blank_template.zip", blankTemplateZip())}>Download blank template</Button>
          <Button variant="secondary" onClick={() => void saveFile("logsim_example_bundle.zip", exampleBundleZip())}>
            Download the example bundle
          </Button>
        </div>
      </Card>
      <Card title="Columns">
        <ul className="flex flex-col gap-3">
          {blankTemplate.map((t) => (
            <li key={t.name}>
              <div className="font-mono text-sm font-semibold">{t.name}</div>
              <div className="break-words font-mono text-xs text-slate-400">{t.header.split(",").join(", ")}</div>
            </li>
          ))}
        </ul>
        <p className="mt-3 text-xs text-slate-400">
          Full field reference: docs/bring-your-own-data.md in the logsim repository.
        </p>
      </Card>
    </div>
  );
}

export function About() {
  return (
    <div className="flex flex-col gap-4">
      <Card title="About logsim">
        <p className="text-sm text-slate-300">
          A research-grade discrete-event simulator for testing reverse-logistics dispatch policies. Source:{" "}
          <a className="text-emerald-300 underline" href="https://github.com/apchow/logsim" target="_blank" rel="noreferrer noopener">
            github.com/apchow/logsim
          </a>
          .
        </p>
      </Card>
      <Card title="License">
        <p className="text-sm text-slate-300">
          logsim and this app are free software under the GNU Affero General Public License v3.0 or later (AGPL-3.0). If
          you run a modified version as a network service, you must offer its source to its users.
        </p>
        <p className="mt-2 text-sm text-slate-300">
          A commercial license is available for use without the AGPL's obligations; see COMMERCIAL-LICENSE.md in the
          repository.
        </p>
      </Card>
      <Notice>This build is unofficial and not published in any app store.</Notice>
    </div>
  );
}

// The repo's example bundle and its committed report, shipped inside the app (copied by scripts/sync-example.mjs).
import { zipSync, strToU8 } from "fflate";
import reportJson from "../data/example_report/pilot_report.json";
import reportMd from "../data/example_report/pilot_report.md?raw";
import { parseReport, type PilotReport } from "./report";

const bundleFiles = import.meta.glob("../data/example_bundle/*", { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;
const blankFiles = import.meta.glob("../data/blank_template/*.csv", { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;

const base = (p: string) => p.slice(p.lastIndexOf("/") + 1);

export const exampleReport: PilotReport = parseReport(reportJson);
export const exampleMarkdown: string = reportMd;

/** The example bundle as a zip, exactly the files in examples/byod_template/example. */
export function exampleBundleZip(): Blob {
  return zipFiles(bundleFiles);
}

/** The blank template (headers only) as a zip. */
export function blankTemplateZip(): Blob {
  return zipFiles(blankFiles);
}

export const blankTemplate: { name: string; header: string }[] = Object.entries(blankFiles)
  .map(([p, text]) => ({ name: base(p), header: text.split(/\r?\n/)[0] ?? "" }))
  .sort((a, b) => a.name.localeCompare(b.name));

function zipFiles(files: Record<string, string>): Blob {
  const entries: Record<string, Uint8Array> = {};
  for (const [p, text] of Object.entries(files)) entries[base(p)] = strToU8(text);
  const bytes = zipSync(entries, { level: 6, mtime: new Date("2026-01-01T00:00:00Z") });
  return new Blob([bytes as BlobPart], { type: "application/zip" });
}

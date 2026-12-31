// Everything the app keeps stays on this device: the chosen mode, the LIVE server address and past reports.
// Nothing is sent anywhere except to the LIVE server the user typed in.
import { parseReport, type PilotReport } from "./report";

export interface KeyValueStore {
  get(key: string): Promise<string | null>;
  set(key: string, value: string): Promise<void>;
  remove(key: string): Promise<void>;
}

export const browserStore: KeyValueStore = {
  async get(key) {
    return globalThis.localStorage?.getItem(key) ?? null;
  },
  async set(key, value) {
    globalThis.localStorage?.setItem(key, value);
  },
  async remove(key) {
    globalThis.localStorage?.removeItem(key);
  },
};

let store: KeyValueStore = browserStore;
/** The Android and iPhone shells swap in native storage here. */
export function setStore(s: KeyValueStore): void {
  store = s;
}

const PREFIX = "logsim.";
export type Mode = "demo" | "live";

export interface HistoryEntry {
  id: string;
  savedAt: string;
  source: "demo" | "live";
  server: string | null;
  label: string;
  report: PilotReport;
  markdown: string;
}

export const MAX_HISTORY = 10;

export async function getMode(): Promise<Mode> {
  return (await store.get(PREFIX + "mode")) === "live" ? "live" : "demo";
}
export async function setMode(mode: Mode): Promise<void> {
  await store.set(PREFIX + "mode", mode);
}
export async function getServer(): Promise<string | null> {
  return store.get(PREFIX + "server");
}
export async function setServer(url: string | null): Promise<void> {
  if (url === null) await store.remove(PREFIX + "server");
  else await store.set(PREFIX + "server", url);
}

export async function loadHistory(): Promise<HistoryEntry[]> {
  const raw = await store.get(PREFIX + "history");
  if (!raw) return [];
  try {
    const items = JSON.parse(raw) as unknown[];
    const out: HistoryEntry[] = [];
    for (const it of Array.isArray(items) ? items : []) {
      const e = it as Partial<HistoryEntry>;
      try {
        if (typeof e.id !== "string" || typeof e.markdown !== "string") continue;
        out.push({
          id: e.id,
          savedAt: String(e.savedAt ?? ""),
          source: e.source === "live" ? "live" : "demo",
          server: typeof e.server === "string" ? e.server : null,
          label: String(e.label ?? ""),
          report: parseReport(e.report),
          markdown: e.markdown,
        });
      } catch {
        /* skip anything that no longer parses */
      }
    }
    return out;
  } catch {
    return [];
  }
}

export async function addHistory(entry: HistoryEntry): Promise<void> {
  const items = (await loadHistory()).filter((e) => e.id !== entry.id);
  items.unshift(entry);
  await store.set(PREFIX + "history", JSON.stringify(items.slice(0, MAX_HISTORY)));
}

export async function removeHistory(id: string): Promise<void> {
  const items = (await loadHistory()).filter((e) => e.id !== id);
  await store.set(PREFIX + "history", JSON.stringify(items));
}

export async function clearAll(): Promise<void> {
  for (const k of ["mode", "server", "history"]) await store.remove(PREFIX + k);
}

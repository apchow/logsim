import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { PilotReport } from "./lib/report";
import * as storage from "./lib/storage";

export type Route =
  | { name: "home" }
  | { name: "server" }
  | { name: "new" }
  | { name: "progress"; id: string }
  | { name: "dashboard" }
  | { name: "report" }
  | { name: "history" }
  | { name: "templates" }
  | { name: "about" };

export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  switch (parts[0]) {
    case "server":
    case "new":
    case "dashboard":
    case "report":
    case "history":
    case "templates":
    case "about":
      return { name: parts[0] };
    case "progress":
      return parts[1] && /^[0-9a-f]{32}$/.test(parts[1]) ? { name: "progress", id: parts[1] } : { name: "new" };
    default:
      return { name: "home" };
  }
}

export function hrefFor(r: Route): string {
  return r.name === "home" ? "#/" : r.name === "progress" ? `#/progress/${r.id}` : `#/${r.name}`;
}

export interface Current {
  report: PilotReport;
  markdown: string;
  source: "demo" | "live";
  server: string | null;
  label: string;
  id: string;
}

interface AppState {
  route: Route;
  go: (r: Route) => void;
  mode: storage.Mode;
  setMode: (m: storage.Mode) => void;
  server: string | null;
  setServer: (s: string | null) => void;
  current: Current | null;
  open: (c: Current, save?: boolean) => Promise<void>;
  ready: boolean;
}

const Ctx = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  const [mode, setModeState] = useState<storage.Mode>("demo");
  const [server, setServerState] = useState<string | null>(null);
  const [current, setCurrent] = useState<Current | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const onHash = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    void Promise.all([storage.getMode(), storage.getServer()]).then(([m, s]) => {
      setModeState(m);
      setServerState(s);
      setReady(true);
    });
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = useCallback((r: Route) => {
    window.location.hash = hrefFor(r);
    setRoute(r);
    window.scrollTo(0, 0);
  }, []);
  const setMode = useCallback((m: storage.Mode) => {
    setModeState(m);
    void storage.setMode(m);
  }, []);
  const setServer = useCallback((s: string | null) => {
    setServerState(s);
    void storage.setServer(s);
  }, []);
  const open = useCallback(async (c: Current, save = true) => {
    setCurrent(c);
    if (save) {
      await storage.addHistory({
        id: c.id,
        savedAt: new Date().toISOString(),
        source: c.source,
        server: c.server,
        label: c.label,
        report: c.report,
        markdown: c.markdown,
      });
    }
  }, []);

  const value = useMemo(
    () => ({ route, go, mode, setMode, server, setServer, current, open, ready }),
    [route, go, mode, setMode, server, setServer, current, open, ready],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside AppProvider");
  return v;
}

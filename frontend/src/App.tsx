import { lazy, Suspense } from "react";
import { About, History, Templates } from "./screens/Other";
import { Dashboard } from "./screens/Dashboard";
import { Home } from "./screens/Home";
import { NewRun } from "./screens/NewRun";
import { Progress } from "./screens/Progress";
import { Server } from "./screens/Server";
import { hrefFor, useApp, type Route } from "./state";

// The report screen carries the Markdown renderer; load it only when a report is opened.
const Report = lazy(() => import("./screens/Report").then((m) => ({ default: m.Report })));

const NAV: { route: Route; label: string }[] = [
  { route: { name: "home" }, label: "Home" },
  { route: { name: "new" }, label: "New run" },
  { route: { name: "dashboard" }, label: "Dashboard" },
  { route: { name: "history" }, label: "History" },
  { route: { name: "templates" }, label: "Templates" },
  { route: { name: "about" }, label: "About" },
];

function Screen() {
  const { route } = useApp();
  switch (route.name) {
    case "home":
      return <Home />;
    case "server":
      return <Server />;
    case "new":
      return <NewRun />;
    case "progress":
      return <Progress id={route.id} />;
    case "dashboard":
      return <Dashboard />;
    case "report":
      return (
        <Suspense fallback={<p className="p-4 text-sm text-slate-400">Loading the report…</p>}>
          <Report />
        </Suspense>
      );
    case "history":
      return <History />;
    case "templates":
      return <Templates />;
    case "about":
      return <About />;
  }
}

export function App() {
  const { route, mode, ready } = useApp();
  return (
    <div className="mx-auto flex min-h-dvh max-w-3xl flex-col px-3 pb-24 pt-[max(env(safe-area-inset-top),0.75rem)] sm:px-6">
      <header className="no-print mb-4 flex items-center justify-between">
        <a href="#/" className="text-lg font-bold tracking-tight">
          logsim
        </a>
        <span
          data-testid="mode-badge"
          className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
            mode === "live" ? "bg-emerald-900 text-emerald-200" : "bg-slate-800 text-slate-300"
          }`}
        >
          {mode === "live" ? "LIVE" : "DEMO"}
        </span>
      </header>
      <main className="flex-1">{ready ? <Screen /> : null}</main>
      <nav
        aria-label="Main"
        className="no-print fixed inset-x-0 bottom-0 border-t border-slate-800 bg-slate-950/95 pb-[env(safe-area-inset-bottom)] backdrop-blur"
      >
        <ul className="mx-auto flex max-w-3xl justify-between overflow-x-auto px-2">
          {NAV.map((n) => (
            <li key={n.label}>
              <a
                href={hrefFor(n.route)}
                aria-current={route.name === n.route.name ? "page" : undefined}
                className={`flex min-h-12 items-center px-2 text-xs sm:px-3 sm:text-sm ${
                  route.name === n.route.name ? "font-semibold text-emerald-300" : "text-slate-400"
                }`}
              >
                {n.label}
              </a>
            </li>
          ))}
        </ul>
      </nav>
    </div>
  );
}

import { useState } from "react";
import { Button, Card, Field, Notice, inputClass } from "../components/ui";
import { ApiError, checkAccess, hasApiKey, health, setApiKey } from "../lib/api";
import { normalizeServerUrl, ServerUrlError } from "../lib/server";
import { useApp } from "../state";

export function Server() {
  const { server, setServer, setMode, go } = useApp();
  const [value, setValue] = useState(server ?? "");
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const connect = async () => {
    setError(null);
    let url: string;
    try {
      url = normalizeServerUrl(value);
    } catch (e) {
      setError(e instanceof ServerUrlError ? e.message : "That address isn't valid.");
      return;
    }
    setBusy(true);
    try {
      setApiKey(key || null);
      await health(url);
      await checkAccess(url);
      setKey("");
      setServer(url);
      setMode("live");
      go({ name: "new" });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Couldn't connect.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      <Card title="Your logsim server">
        <form
          className="flex flex-col gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            void connect();
          }}
        >
          <Field label="Server address" hint="https:// only. http:// is allowed for localhost while you test.">
            <input
              className={inputClass}
              type="url"
              inputMode="url"
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              placeholder="https://logsim.your-company.com"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              aria-label="Server address"
            />
          </Field>
          <Field
            label="API key (optional)"
            hint={
              hasApiKey()
                ? "A key is set for this session. Enter a new one to replace it."
                : "Only if the server was started with LOGSIM_API_KEY. Kept in memory only, never saved on this device."
            }
          >
            <input
              className={inputClass}
              type="password"
              autoComplete="off"
              autoCapitalize="off"
              spellCheck={false}
              value={key}
              onChange={(e) => setKey(e.target.value)}
              aria-label="API key"
            />
          </Field>
          {error ? <Notice tone="error">{error}</Notice> : null}
          <div className="flex flex-wrap gap-2">
            <Button type="submit" disabled={busy}>
              {busy ? "Checking…" : "Connect"}
            </Button>
            {server ? (
              <Button
                variant="secondary"
                onClick={() => {
                  setServer(null);
                  setApiKey(null);
                  setValue("");
                }}
              >
                Forget this server
              </Button>
            ) : null}
          </div>
        </form>
      </Card>
      <Card title="Privacy">
        <ul className="list-disc space-y-1 pl-5 text-sm text-slate-300">
          <li>Your bundle and reports go only to the server above, which you run. This app has no other backend.</li>
          <li>The app keeps the server address and your last 10 reports on this device. Clear them in History.</li>
          <li>No analytics, no trackers, no cookies. The connection must be encrypted (https).</li>
          <li>
            Start the server with <code className="font-mono">LOGSIM_CORS_ORIGINS</code> set to this app's address so the
            browser lets the app reach it.
          </li>
        </ul>
      </Card>
    </div>
  );
}

// Client for the pilot endpoints of a LIVE logsim server (see docs/api.md). Every response is checked
// before use; nothing from the server is rendered as HTML.
import { z } from "zod";
import { parseReport, type PilotReport } from "./report";

export const MAX_ZIP_BYTES = 10 * 1024 * 1024;

const bundleInfo = z.object({
  bundle_id: z.string().regex(/^[0-9a-f]{32}$/),
  files: z.array(z.string()),
  counts: z.record(z.string(), z.number()),
  defaults: z.array(z.string()),
  dataset_sha256: z.string(),
  synthetic: z.boolean(),
  has_dispatch_log: z.boolean(),
});
export type BundleInfo = z.infer<typeof bundleInfo>;

const evaluationState = z.object({
  evaluation_id: z.string().regex(/^[0-9a-f]{32}$/),
  state: z.enum(["queued", "running", "done", "failed"]),
  done_runs: z.number().int(),
  total_runs: z.number().int(),
  error: z.string().nullable(),
});
export type EvaluationState = z.infer<typeof evaluationState>;

const rowError = z.object({
  file: z.string().nullable(),
  row: z.number().nullable(),
  field: z.string().nullable(),
  message: z.string(),
});
export type RowError = z.infer<typeof rowError>;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly rowError: RowError | null = null,
  ) {
    super(message);
  }
}

export interface EvaluationRequest {
  bundle_id: string;
  first_seed: number;
  n_seeds: number;
  scenarios?: string[];
  policies?: string[];
  annual_orders?: number;
  currency?: string;
  currency_per_cost_unit?: number;
  value_per_on_time_order?: number;
}

const TIMEOUT_MS = 30_000;

// Optional API key for servers started with LOGSIM_API_KEY. Held in memory only: it is never written to
// device storage, so it has to be entered again after the app restarts.
let apiKey: string | null = null;
export function setApiKey(key: string | null): void {
  const k = key?.trim() ?? "";
  apiKey = k ? k : null;
}
export function hasApiKey(): boolean {
  return apiKey !== null;
}

async function call(base: string, path: string, init: RequestInit = {}): Promise<Response> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    // credentials omitted: the server never gets cookies from this app; no-referrer: it never learns where we were.
    const target = new URL(path, base.endsWith("/") ? base : `${base}/`);
    if (target.protocol !== "http:" && target.protocol !== "https:") {
      throw new ApiError("Server address must start with http:// or https://.", 0);
    }
    const headers = new Headers(init.headers);
    if (apiKey) headers.set("X-API-Key", apiKey);
    const res = await fetch(target.toString(), {
      ...init,
      headers,
      signal: ctrl.signal,
      credentials: "omit",
      referrerPolicy: "no-referrer",
      redirect: "error",
      cache: "no-store",
    });
    if (!res.ok) throw await toError(res);
    return res;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if (e instanceof DOMException && e.name === "AbortError") throw new ApiError("The server didn't answer in time.", 0);
    throw new ApiError(
      "Couldn't reach the server. Check the address, that it's running, and that it allows this app (LOGSIM_CORS_ORIGINS).",
      0,
    );
  } finally {
    clearTimeout(timer);
  }
}

async function toError(res: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* not JSON */
  }
  const detail = (body as { detail?: unknown } | null)?.detail;
  const parsed = rowError.safeParse(detail);
  if (parsed.success) return new ApiError(parsed.data.message, res.status, parsed.data);
  if (typeof detail === "string") return new ApiError(detail, res.status);
  if (Array.isArray(detail)) {
    const first = detail[0] as { loc?: unknown[]; msg?: string } | undefined;
    return new ApiError(`${first?.loc?.slice(1).join(".") ?? "request"}: ${first?.msg ?? "invalid"}`, res.status);
  }
  return new ApiError(`The server answered ${res.status}.`, res.status);
}

export async function health(base: string): Promise<void> {
  const res = await call(base, "/health");
  const body = z.object({ status: z.literal("ok") }).safeParse(await res.json());
  if (!body.success) throw new ApiError("That address answered, but it isn't a logsim server.", 200);
}

/** Checks the key on an endpoint that needs it (/health never does). */
export async function checkAccess(base: string): Promise<void> {
  try {
    await call(base, "/policies");
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) {
      throw new ApiError(
        apiKey ? "The server didn't accept that API key." : "This server needs an API key (LOGSIM_API_KEY).",
        401,
      );
    }
    throw e;
  }
}

export async function listOptions(base: string): Promise<{ policies: string[]; scenarios: string[] }> {
  const [p, s] = await Promise.all([call(base, "/policies"), call(base, "/scenarios")]);
  const policies = z.object({ policies: z.array(z.string()) }).parse(await p.json()).policies;
  const scenarios = z.array(z.object({ scenario_id: z.string() })).parse(await s.json()).map((x) => x.scenario_id);
  return { policies: policies.filter((x) => x !== "ppo_agent"), scenarios };
}

export async function uploadBundle(base: string, zip: Blob): Promise<BundleInfo> {
  if (zip.size > MAX_ZIP_BYTES) throw new ApiError("The zip is larger than 10 MB.", 413);
  const res = await call(base, "/bundles", { method: "POST", body: zip, headers: { "Content-Type": "application/zip" } });
  return bundleInfo.parse(await res.json());
}

export async function startEvaluation(base: string, req: EvaluationRequest): Promise<EvaluationState> {
  const res = await call(base, "/evaluations", {
    method: "POST",
    body: JSON.stringify(req),
    headers: { "Content-Type": "application/json" },
  });
  return evaluationState.parse(await res.json());
}

export async function getEvaluation(base: string, id: string): Promise<EvaluationState> {
  if (!/^[0-9a-f]{32}$/.test(id)) throw new ApiError("Bad evaluation id.", 0);
  return evaluationState.parse(await (await call(base, `/evaluations/${id}`)).json());
}

export async function getReport(base: string, id: string): Promise<{ report: PilotReport; markdown: string }> {
  if (!/^[0-9a-f]{32}$/.test(id)) throw new ApiError("Bad evaluation id.", 0);
  const [j, m] = await Promise.all([call(base, `/evaluations/${id}/report.json`), call(base, `/evaluations/${id}/report.md`)]);
  return { report: parseReport(await j.json()), markdown: await m.text() };
}

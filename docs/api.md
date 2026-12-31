# API Reference (`FastAPI` & Internal MCP Server)

Start the API server locally:

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Access and input limits

- **API key.** Set `LOGSIM_API_KEY` to require an `X-API-Key` header on every endpoint except `/health`. Unset, the API has no authentication and is meant for local or trusted-network use only. The web and phone apps take the key on the server screen in LIVE mode and send it as `X-API-Key`. They keep it in memory only, so it is entered again after the app restarts. Serve the API over https so the key never crosses a network in clear text.
- **File paths.** `dataset_path` and `output_dir` must resolve (symlinks followed) inside an allowed root: `data/`, `examples/` and `artifacts/` under the working directory, or the `os.pathsep`-separated list in `LOGSIM_DATA_ROOTS`. Anything else returns `403`. The CLI and the local MCP stdio server are not restricted.
- **Names.** `scenario_id`, `experiment_name` and `dataset_id` must match `^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$` and must not contain `..`, because they become file and directory names.
- **Work size.** At most 50 seeds, 10 scenarios and 12 policies per backtest, 5,000 orders per day, a 30-day horizon, a 30 s solver limit, 500 points per route or optimize request, and `limit <= 5000` on `/runs` and `/runs/{run_id}/events`. Requests over a limit return `422`.
- **Errors** never echo file contents back; validation details are redacted and capped at 300 characters.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health check and active domain metadata |
| `GET` | `/policies` | List all registered policy IDs (`current_replay`, `fifo_edf`, `nearest_resource`, `fixed_batch`, `greedy_cost`, `ortools_optimizer`, `ml_risk_scorer`, `ppo_agent`, `do_nothing`) |
| `GET` | `/scenarios` | List versioned scenario definitions loaded from `configs/scenarios.yaml` and `configs/scenarios/*.yaml` |
| `POST` | `/scenarios` | Validate and persist a new versioned scenario overlay YAML under `configs/scenarios/` |
| `POST` | `/datasets/synthetic` | Generate, validate, and persist a deterministic synthetic reverse-logistics snapshot (supports optional `routing_provider`) |
| `POST` | `/datasets/validate` | Validate a dataset snapshot, SHA-256 manifest, multi-table `examples/demo` bundle, or CSV/Parquet orders file |
| `POST` | `/simulate` | Run a single `(policy_id, scenario_id, seed)` episode (supporting `dataset_path` & `routing_provider`) and store results in DuckDB + Parquet |
| `POST` | `/backtest` | Execute a multi-seed paired backtest grid and return summary, statistical uplift, and CSV/Parquet/HTML/PDF paths |
| `GET` | `/runs` | Query recorded experiment runs from DuckDB |
| `GET` | `/runs/{run_id}/events` | Retrieve the NaN-safe immutable time-ordered event stream for a run |
| `GET` | `/runs/{run_id}/explain` | Retrieve cost/bottleneck attribution and causal `observation_hash` decision trace for a recorded run |
| `GET` | `/experiments/{experiment_name}/compare` | Return paired statistical comparison, Holm-Bonferroni adjusted p-values, 95% CIs, and Cohen's d |
| `POST` | `/optimize/routes` | Solve constrained dispatch assignment using Google OR-Tools CP-SAT over candidate orders & vehicles |
| `POST` | `/analyze` | Generate on-demand Gemini API (model from `GEMINI_MODEL`, default `gemini-2.5-flash`) executive comparison summary with 8s timeout & deterministic fallback |
| `POST` | `/routing/matrix` | Compute or replay a deterministic cached OSRM / GraphHopper / Planar route matrix |
| `GET` | `/game/failures` | List loop-breaker game failure kinds (with terminal flag), workaround kinds, default ladder, and presets |
| `POST` | `/game/run` | Run one game from a `preset` or a raw `spec` (`kind:entity:minute[:severity]`); returns the report and, with `ai: true` on a breaking loop, reasoner suggestions. `422` on an unknown preset/kind, `404` on a missing `dataset_path` |
| `POST` | `/game/batch` | Run `presets` across `seeds` and return breaking-loop counts and resolution rate per failure kind |
| `POST` | `/bundles` | Upload a bring-your-own-data bundle as a raw `application/zip` body; returns row counts and the dataset hash, or a 422 `{file, row, field, message}` |
| `POST` | `/evaluations` | Start `evaluate` on an uploaded bundle (or `"example"`) in one background worker; returns an evaluation id |
| `GET` | `/evaluations/{evaluation_id}` | Evaluation state (`queued`, `running`, `done`, `failed`) and finished runs out of the total |
| `GET` | `/evaluations/{evaluation_id}/report.json` | The pilot report with every number and the config, results and dataset hashes |
| `GET` | `/evaluations/{evaluation_id}/report.md` | The human-readable pilot report (`text/markdown`) |

## Pilot endpoints (used by the web and mobile apps)

These run exactly the same evaluation as `logisticsbt evaluate`, so the same bundle and seeds give the same
`config_hash` and `results_sha256`. Limits, because the zip comes from whoever can reach the server:

- the zip is at most 10 MB, unpacks to at most 60 MB and 32 entries;
- it may only hold the bundle's table files (`locations`, `vehicles`, `skus`, `orders`, `lanes`, `drivers`,
  `calendars`, `inventory`, `dispatch_log` as `.csv` or `.parquet`) and `bundle.json`, at the top or inside
  one folder; other names, nested folders, `..`, absolute paths, symlinks and encrypted entries are refused;
- at most 20 seeds per evaluation, one evaluation runs at a time and at most 4 can wait (`429` when full);
- `ppo_agent` is not offered (it needs training on your data first);
- uploaded bundles and reports live under `LOGSIM_PILOT_DIR` (default `artifacts/pilot-api`), the newest 32
  of each are kept, and evaluation state is held in memory, so a restart forgets running jobs.

CORS is off unless you list the allowed origins, for example the web app's domain:

```bash
LOGSIM_CORS_ORIGINS=https://your-logsim-app.vercel.app uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

Put the API behind https (a reverse proxy or a platform that terminates TLS): the apps only connect to
https servers, except `localhost`.

## Internal MCP Server (`logisticsbt mcp` / `logisticsbt-mcp`)

Run `uv run logisticsbt mcp` (or `python -m app.mcp_server.server`) to expose 12 typed tools over MCP 2.x stdio backed by the same shared handlers:
- `run_backtest`
- `get_backtest_results`
- `compare_policies`
- `optimize_routes`
- `get_route_matrix`
- `query_events`
- `explain_decision`
- `create_scenario`
- `validate_dataset`
- `list_game_failures`
- `run_game`
- `run_game_batch`

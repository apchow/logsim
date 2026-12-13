# API Reference (`FastAPI` & Internal MCP Server)

Start the API server locally:

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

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

Run `uv run logisticsbt mcp` (or `python -m app.mcp_server.server`) to expose 9 typed tools over MCP 2.x stdio backed by the same shared handlers:
- `run_backtest`
- `get_backtest_results`
- `compare_policies`
- `optimize_routes`
- `get_route_matrix`
- `query_events`
- `explain_decision`
- `create_scenario`
- `validate_dataset`

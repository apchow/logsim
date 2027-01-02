# logsim: Logistics Backtester

[![CI](https://github.com/apchow/logsim/actions/workflows/ci.yml/badge.svg)](https://github.com/apchow/logsim/actions/workflows/ci.yml)
[![License: AGPL-3.0 or commercial](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20commercial-blue)](COMMERCIAL-LICENSE.md)
[![Validation](https://img.shields.io/badge/validation-expected%20vs%20actual-informational)](docs/validation.md)

Research-grade simulator for backtesting AI, optimization and rule-based policies on discrete-event **reverse logistics** (return-pickup dispatching and hub triage). Every published number reproduces from one command and a hash.

**Test dispatch rules on your own network:** `uv run logisticsbt evaluate --bundle your_data/` ([format](docs/bring-your-own-data.md), [example report](examples/byod_template/example_report/pilot_report.md)). For Indian COD and return-to-origin parcels, start from the [COD and RTO pack](docs/india-cod-rto.md). For a hands-on pilot or a commercial license, see [docs/business/PILOT.md](docs/business/PILOT.md) and [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

## Apps: web, Android and iPhone

**Live web app: <https://logsim-mu.vercel.app>** (installable PWA). One codebase in [`frontend/`](frontend/README.md) also builds the phone apps.

- **DEMO** opens the committed example report, works offline and sends nothing anywhere.
- **LIVE** talks to *your own* logsim API server: it uploads your bundle zip, runs `evaluate` and shows the dashboard and the full report. The app computes no numbers itself; everything comes from the engine with its hashes.
- **Android (unofficial debug APK)** and **iPhone (unofficial unsigned IPA)**: no store builds. Download them from the latest green run of the [`app` workflow](https://github.com/apchow/logsim/actions/workflows/app.yml) on `main`, under **Artifacts** (`logsim-android-debug-apk`, `logsim-ios-unsigned-ipa`, each with a `SHA256SUMS` file; kept for 30 days). The IPA must be re-signed with your own Apple certificate before it installs.

To use LIVE mode from the hosted web app, start your API with the app's address allowed and serve it over https:

```bash
LOGSIM_CORS_ORIGINS=https://logsim-mu.vercel.app uv run uvicorn app.api.main:app --port 8000
```

LIVE servers must be `https://` (plain `http://` only for `localhost` in the web app). Upload and run limits, headers and on-device storage are listed under [Security in frontend/README.md](frontend/README.md#security).

## Capabilities

- **Discrete-Event Engine (`SimPy`)**: Models reverse pickup vehicles, multi-stop pickup tours refined via nearest-neighbor + **2-opt local optimization**, driver Hours-of-Service (HOS), hub dock bays, inspection/grading pickers, sortation robots, quarantine/restock/refurbishment inventory, stockouts, load-weighted emissions, and 20 immutable time-ordered event types.
- **Zero Data Leakage**: Policies observe only `DecisionContext` / Gymnasium observations constructed strictly from events at `t <= sim_time`, excluding ground-truth dispositions and future cancellations/disruptions.
- **Hard Operational Constraints**: `ConstraintGuard` blocks capacity (kg, m3, units), hazmat safety segregation, breakdown, shift calendar, HOS (checked against a conservative plan of the actual tour, and a vehicle stays unavailable until it has unloaded), and hub storage violations while reporting violation counts.
- **Common Gymnasium Interface**: Every policy (`current_replay`, `do_nothing`, `fifo_edf`, `nearest_resource`, `fixed_batch`, `greedy_cost`, `ortools_optimizer`, `ml_risk_scorer`, `ppo_agent`) executes identically via `reset()`, `step(action)`, `observation_space`, and `action_space`.
- **Reproducible Experiment Registry**: Stores `config_hash`, Git commit, `data_snapshot_id`, routing provenance (`routing_provider`, `route_matrix_sha256`), seed, policy version, scenario ID, KPI metrics, runtime, DuckDB tables, Parquet event logs, and MLflow tracking runs.
- **Paired Multi-Seed Evaluation**: Reports mean, median, P5, P95, std, paired t-test, Wilcoxon, permutation p-values, Holm-Bonferroni correction, Student's t & paired bootstrap 95% confidence intervals, Cohen's d effect sizes, constraint violations, and per-scenario uplift with CSV/Parquet/HTML/PDF exports.
- **Fail-Closed Data Contracts & Atomic Snapshots**: Preserves string IDs (`"0001"`, `"NA"`), rejects duplicate headers and mixed synthetic/historical provenance, supports multi-file bundles (`examples/demo/`, a format fixture; see [examples/README.md](examples/README.md)) and directory scenarios (`configs/scenarios/*.yaml`), and publishes SHA-256 verified snapshots.
- **Calibration on Real Data**: `logisticsbt calibrate-lade` replays real courier assignments from the public LaDe-P parcel-pickup dataset (Jilin, pinned by revision and SHA-256) and reports simulated against actual figures, the gap and every assumption ([docs/calibration/lade_jilin.md](docs/calibration/lade_jilin.md)).
- **Deterministic Cached Routing & Internal MCP Server**: Exposes OSRM, GraphHopper, and Planar distance/duration matrix adapters with persistent SHA-256 response caching (`app/routing/`), on-demand Gemini API executive summaries (`POST /analyze` with strict 8s timeout + deterministic fallback), and an internal 12-tool MCP server (`logisticsbt mcp` / `logisticsbt-mcp`).
- **Loop-Breaker Failure Game (`app/game/`)**: Injects one of 19 failure nodes (breakdowns, driver illness, dock malfunction, lane blocks, recalls, ...) into a live multi-hub `GameNetwork`, walks a 6-rung default workaround ladder (`reassign_vehicle` → `split_multi_line` → `reroute_hub` → `overflow_carrier` → `white_glove_3pl` → `hold_order`) checked against real fleet, hazmat, lane, and hub-capacity state, and stops at `BREAKING_LOOP` when nothing works. An optional AI reasoner (Claude or Gemini, deterministic fallback) proposes new failure and workaround ideas from a stuck report.

## Quickstart

```bash
uv sync --extra dev
uv run logisticsbt ingest --synthetic --seed 42
uv run logisticsbt validate --dataset data/synthetic/default
uv run logisticsbt verify-data                # regenerate from seed, compare to data/expected_hashes.json
uv run logisticsbt route-matrix --provider planar
uv run logisticsbt train --timesteps 15000
uv run logisticsbt backtest
uv run logisticsbt report
```

Notes (verified by running every command above on a fresh checkout):

- `uv sync` pulls the CPU `torch` wheel from `download.pytorch.org` / `download-r2.pytorch.org`; a network allow-list must permit those hosts. `train` takes ~75 s and `backtest` ~35 s on 4 cores.
- `--provider osrm` / `graphhopper` **without `--base-url` do not query a routing server**: they return the deterministic planar approximation (the CLI prints `Source=osrm_fallback`). Pass `--base-url http://your-osrm:5000` for real road data. Run records keep both `routing_provider` (requested) and `routing_source` (what actually produced the numbers).
- `backtest` defaults to 7 policies. The 9 registered policies are `do_nothing`, `current_replay`, `fifo_edf`, `nearest_resource`, `fixed_batch`, `greedy_cost`, `ortools_optimizer`, `ml_risk_scorer`, `ppo_agent`; pass `--policies` to run others.
- `data/synthetic/` is **not tracked**: it is regenerated from the seed, and `verify-data` fails if the regenerated content hash differs from the committed `data/expected_hashes.json` (the `generated_at` timestamp is excluded from the hash). The repo is <1 MB, so Git LFS was not needed.

Play the loop-breaker game:

```bash
uv run logisticsbt game failures                              # failure kinds, workaround ladder, presets
uv run logisticsbt game run --preset vehicle_breakdown --seed 42
uv run logisticsbt game run --spec dock_malfunction:HUB-NORTH:120:severe
uv run logisticsbt game batch --seeds 42,101,202              # resolution rate per failure kind
uv run logisticsbt game suggest                               # AI ideas from a breaking-loop report
```

The same game is exposed over `POST /game/run`, `POST /game/batch`, `GET /game/failures` and the MCP tools `run_game`, `run_game_batch`, `list_game_failures`.

### Compare many strategies in one run

```bash
uv run logisticsbt backtest \
  --policies current_replay,fifo_edf,nearest_resource,fixed_batch,greedy_cost,ortools_optimizer,do_nothing \
  --scenarios baseline_normal,peak_surge_breakdown,storm_tight_sla \
  --seeds 101,202,303,404,505
```

Prints a per-scenario leaderboard and an overall ranking, ranked on **net cost after recovery** (lower is better). Paired uplifts vs. the baseline use Holm-corrected p-values. Full output is written to `artifacts/results/<experiment>/leaderboard.csv` and `leaderboard_overall.csv`.

> `total_cost` excludes recovered value, so it favours doing nothing (unserved orders cost less than serving them). Use it only as a cost-side diagnostic, not for ranking.

### Self-improvement loop

```bash
uv run logisticsbt improve --generations 2 --rounds 4 --overflow-cap-per-day 15
uv run logisticsbt backtest -p fifo_edf,fifo_edf_tuned,greedy_cost,greedy_cost_tuned --overflow-cap-per-day 15
```

`improve` tunes the parameters of the rule policies (`greedy_cost`, `fifo_edf`, `nearest_resource`, `fixed_batch`). Each round proposes candidates, scores them on fresh training seeds, and accepts one only if it also wins on fresh held-out seeds (positive, consistent, p ≤ 0.10, no extra constraint violations). After the last round the result is checked on separate test seeds and saved to `configs/tuned_policies.yaml` only if it beats both the starting point and the defaults. Saved winners appear automatically as `<policy>_tuned` strategies in every later `backtest`, and the next `improve` run warm-starts from them.

The overflow carrier (3PL) is **unlimited by default**, which makes leaning on it look very profitable. Use `--overflow-cap-per-day N` to model finite capacity; the committed tuned parameters were trained with a cap of 15/day and record that assumption in the YAML.

Launch UI, API, and MCP Server:

```bash
uv run streamlit run app/dashboard/main.py   # Dashboard at http://localhost:8501
uv run uvicorn app.api.main:app --port 8000  # FastAPI REST backend at http://127.0.0.1:8000/docs
uv run logisticsbt mcp                       # Internal MCP 2.x stdio server (12 typed tools)
```

### Environment Setup (Gemini API Executive Analyst)

Copy `.env.example` to `.env` (never commit `.env`; it is gitignored) and configure your key:

```bash
GEMINI_API_KEY=your-api-key-here
```

When set, clicking **Analyze Results with Gemini API** in the dashboard's **AI Analyst & API Health** tab or calling `POST /analyze` calls the Gemini model named by `GEMINI_MODEL` (default `gemini-2.5-flash`; model IDs are retired over time, so check the [current list](https://ai.google.dev/gemini-api/docs/models)) via `google-genai` under an 8s timeout, automatically falling back to deterministic quantitative KPI narration when offline or unconfigured.

Simulator correctness evidence (hand-computed cases, exact optimum, TSPLIB `pr107`, driver Hours-of-Service, and one documented limitation) is on [docs/validation.md](docs/validation.md); regenerate with `uv run python -m app.validation`.

The game reasoner (`game run --ai`, `game suggest`) prefers `ANTHROPIC_API_KEY` (or `ANTHROPIC_OAUTH_TOKEN` + `ANTHROPIC_BASE_URL`), then `GEMINI_API_KEY`, and falls back to a deterministic suggestion when neither is set.

See [docs/architecture.md](docs/architecture.md), [docs/data-contract.md](docs/data-contract.md), [docs/schema.sql](docs/schema.sql), [docs/api.md](docs/api.md), and [docs/demo_walkthrough.md](docs/demo_walkthrough.md).

## License

logsim is dual-licensed under the [GNU AGPL-3.0-or-later](LICENSE) **or** a [commercial license](COMMERCIAL-LICENSE.md) for closed-source or hosted use without AGPL obligations. Contributions require the [CLA](CLA.md) ([CONTRIBUTING.md](CONTRIBUTING.md)). To cite, see [CITATION.cff](CITATION.cff).


# Changelog

## Unreleased

### Added
- Opt-in engine switch `add_stops_while_heading_back` (off by default, left out of the config hash while off). With `add_stops_to_routes_under_way` on, a courier on the way back to the hub can still be given pickups and turns round from the point reached instead of finishing the trip back first. The LaDe-P calibration leaves it off: on its 5 seeds it lifts pickups by the end of the window from 95.9 % to 96.2 % and dispatches replayed on time from 84.0 % to 88.4 %, but pickups inside the window fall from 69.0 % to 67.5 % (real 75.4 %), because more parcels are collected before their window opens.
- Loop-breaker failure game (`app/game/`): injects one of 19 failure kinds, walks a workaround ladder and stops at `BREAKING_LOOP`. Available from `logisticsbt game`, `/game/*` and three MCP tools. The old Gradio game tab is not included, because Gradio was removed for security.

### Security
- orjson is no longer installed. Its four advisories (PYSEC-2026-4403 to 4406) have no fixed release, and it only came in through Gradio, so the Gradio dashboard is removed. pip-audit in CI now checks every locked dependency, extras included, with no ignored advisories, and CI installs exactly the locked versions (`uv sync --locked`).

### Changed
- The Streamlit dashboard (`uv run streamlit run app/dashboard/main.py`, port 8501) is now the only dashboard. It gains an **AI Analyst & API Health** tab with the analyst (API, then Gemini, then the offline deterministic summary) and the API health and route matrix check that were in the Gradio UI. Docker Compose runs it on port 8501.

### Fixed
- Driver Hours-of-Service now holds when a disruption starts mid-route. Before, a route was checked only at dispatch, so in `storm_tight_sla` weather and carrier delay starting under way (transit ×1.3 rising to ×1.95) pushed a driver to 648.8 minutes in one day against the 540 cap. Dock queueing was not the cause (waits under the dock cut were at most 1.5 minutes). Now, when travel gets slower than it was at dispatch, the driver checks each remaining pickup against the shift (conditions in force, worst-case transit noise, the drive back and unloading) and leaves the ones that no longer fit. Those orders go back to the queue for a later route, logged as `exception_raised` / `hos_stop_skipped`. Storm worst vehicle-day is now 539.5 minutes; validation I2 is a normal passing check (43 of 43), with a new hand case L. Routes whose conditions don't worsen run exactly as before, so `baseline_normal` results are unchanged; storm and other disrupted results move (see `docs/results/benchmark.md`).
- Phone apps: the blank template and example bundle ZIPs shared from the Android and iPhone apps were written as text and could not be unzipped; they are now written byte for byte.
- Android: CI signs every debug APK with the same key, so updates install over the previous APK without losing saved data.
- Web and phone apps: DEMO mode no longer uploads anything; uploading needs LIVE mode and a server.
- Pilot API: a bundle with no `name` in `bundle.json` gets the same dataset hash on every upload, reports keep every field after validation in the app, the baseline policy is always run when a subset of policies is chosen (`history_replay` without a `dispatch_log` is a 422), and pruning old uploads keeps any bundle a waiting run still needs.

### Docs
- README: the live web app at https://logsim-mu.vercel.app, DEMO and LIVE modes, `LOGSIM_CORS_ORIGINS`, where to download the debug APK and unsigned IPA, and the server's upload and run limits.

### Added
- Indian COD and return-to-origin pack: `logisticsbt cod-pack` writes three synthetic INR bundles (`normal`, `festive_surge`, `high_rto`) to `examples/india_cod_rto/`, with a courier-export template, committed 5-seed reports and a guide that marks every rate as an assumption (`docs/india-cod-rto.md`). A new `reported_condition` value, `rto_sealed`, gives unopened RTO parcels a shorter seal-and-label inspection (0.3 of the SKU's time). Existing data never uses it, so benchmark and example hashes are unchanged.
- **Web app** (`frontend/`, Vite + React + TypeScript + Tailwind, installable PWA): DEMO mode opens the committed example report offline; LIVE mode uploads your bundle to your own logsim server, shows run progress, a per-scenario dashboard (on-time rate, cost per return now and after, recommended policy, uplift with 95 % CI), the full report with JSON, Markdown and PDF export, a reproducibility panel with every hash, on-device history, the blank template and the licenses. LIVE servers must be https (http only for localhost). See [frontend/README.md](frontend/README.md).
- **Android app** (unofficial): the web app wrapped with Capacitor; CI builds a debug-signed APK as an artifact (no store build). https-only LIVE servers, no clear-text traffic, no cloud backup, exports through the share sheet, internet as the only permission.
- **iPhone app** (unofficial): the same Capacitor app for iOS; CI builds an unsigned IPA as an artifact on macOS (no App Store or TestFlight). App Transport Security stays on.
- Pilot API endpoints for the apps: `POST /bundles` (raw zip upload, hardened against path traversal, zip bombs, symlinks and oversize bodies), `POST /evaluations` (one background worker, at most 20 seeds and 4 queued), `GET /evaluations/{id}` with run progress, and `report.json` / `report.md`. They run the same `evaluate`, so the same bundle and seeds give the same hashes (tested end to end). CORS is off unless `LOGSIM_CORS_ORIGINS` is set.
- `run_grid` and `run_evaluation` accept an optional `on_run(done, total)` progress callback; results and hashes are unchanged (tested).
- CI: `app` workflow (web type check, unit tests, build, npm audit; Playwright run of the app against the real API; Bandit and pip-audit) and CodeQL for Python and TypeScript.
- `evaluate --annual-orders N` (plus `--currency`, `--currency-per-cost-unit`, `--value-per-on-time-order`) adds a **Projected annual impact** section to the pilot report: the recommended switch per scenario, cost per return now and after, and yearly cost saved and extra on-time returns with 95 % intervals. It is computed from the paired comparisons, so the hashes and `--verify` are unchanged.
- `dispatch_log.csv` in a bundle adds the `history_replay` baseline: a replay of the company's own recorded decisions (logged vehicle at the logged time, waiting when the simulated vehicle can't legally take it). It becomes the baseline automatically. Replay fidelity per scenario goes in the report, and the log's hash in the config hash. Replaying a recorded run reproduces it exactly (tested).
- `bundle.json` `cost_rates`: a company's own late, unserved, overflow, holding, stockout, violation and empty-mile rates replace the simulator's assumed ones. They are validated, included in the config hash, and each rate is marked `(yours)` or `(assumed)` in the report.

### Changed
- The recommended policy in pilot findings now excludes policies with hard-constraint violations. The committed example's findings are unchanged.
- `examples/README.md` explains that `examples/demo/` is an ingestion fixture (outbound-shaped). Use `byod_template/` for evaluations.

### Security
- REST API: `dataset_path` and `output_dir` must sit inside `data/`, `examples/` or `artifacts/` (or `LOGSIM_DATA_ROOTS`). Before, any path on the server could be read or written, and `/datasets/validate` echoed the start of a non-dataset file in its error.
- REST API, MCP tools and runner: `scenario_id` and `experiment_name` can no longer contain `/` or `..` (previously `POST /scenarios` could write a YAML file anywhere, and `experiment_name` chose where reports were written).
- Web and phone apps: an optional API key field on the server screen for servers that set `LOGSIM_API_KEY`. The key is sent as `X-API-Key`, kept in memory only, and checked against an endpoint that needs it before the app connects.
- REST API: optional `X-API-Key` authentication via `LOGSIM_API_KEY`; upper bounds on seeds, scenarios, policies, orders, horizon, solver time, route points and list limits; error details are redacted.

## 0.2.0 (2026-12-10)

First public, licensed release: from an MVP to a reproducible research tool with a business track.

### Licensing
- Dual license: **AGPL-3.0-or-later**, or a commercial license ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)). Contributions are covered by a [CLA](CLA.md), enforced by CI. (Before this release, `pyproject.toml` said MIT but the repo shipped no license file at all.)

### Added
- `logisticsbt evaluate --bundle DIR`: evaluates every policy on **your own network** and writes a reproducible pilot report with 95 % CIs. Includes a strict CSV/Parquet bundle loader that names every default, rejects unknown columns and outbound-shaped data, and fits stress scenarios to your IDs and time span. See [docs/bring-your-own-data.md](docs/bring-your-own-data.md).
- `logisticsbt benchmark`: 9 policies × 3 scenarios × 20 seeds, with confidence intervals, a config hash and a results hash. `--verify` compares each deterministic policy exactly and reports learned-policy (PPO) drift across platforms separately.
- Validation page (`python -m app.validation`): hand-computed cases, TSPLIB pr107 and an exact small-instance comparison, with expected vs actual values.
- `logisticsbt verify-data`: synthetic data is regenerated from its seed and checked against a committed hash. Data are no longer stored in git.
- Contract snapshots and drift tests for the REST API, the MCP tools and the Gradio endpoints, plus live smoke tests in CI.
- Business kit: [docs/business/](docs/business/) (pilot scope and partner one-pager).
- CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, CITATION, and issue and PR templates.

### Fixed
- Driver Hours-of-Service is now enforced against a conservative plan of the real route, and a vehicle stays unavailable until it has unloaded (worst undisturbed vehicle-day: 1205 → 539 minutes, cap 540). The remaining storm overrun is documented as I2.
- README quickstart drift; the Gemini model is configurable (`GEMINI_MODEL`, default `gemini-2.5-flash`); OSRM/GraphHopper without `--base-url` is now reported as a planar fallback.

## 0.1.0
- MVP: SimPy engine, Gymnasium environment, nine policies, FastAPI, MCP server, Gradio and Streamlit UIs.

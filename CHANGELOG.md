# Changelog

## Unreleased

### Added
- `evaluate --annual-orders N` (plus `--currency`, `--currency-per-cost-unit`, `--value-per-on-time-order`) adds a **Projected annual impact** section to the pilot report: the recommended switch per scenario, cost per return now and after, and yearly cost saved and extra on-time returns with 95 % intervals. It is computed from the paired comparisons, so the hashes and `--verify` are unchanged.
- `dispatch_log.csv` in a bundle adds the `history_replay` baseline: a replay of the company's own recorded decisions (logged vehicle at the logged time, waiting when the simulated vehicle can't legally take it). It becomes the baseline automatically. Replay fidelity per scenario goes in the report, and the log's hash in the config hash. Replaying a recorded run reproduces it exactly (tested).
- `bundle.json` `cost_rates`: a company's own late, unserved, overflow, holding, stockout, violation and empty-mile rates replace the simulator's assumed ones. They are validated, included in the config hash, and each rate is marked `(yours)` or `(assumed)` in the report.

### Changed
- The recommended policy in pilot findings now excludes policies with hard-constraint violations. The committed example's findings are unchanged.
- `examples/README.md` explains that `examples/demo/` is an ingestion fixture (outbound-shaped). Use `byod_template/` for evaluations.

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
- Business kit: [docs/business/](docs/business/) (pilot scope, pricing hypotheses, outreach templates).
- CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, CITATION, and issue and PR templates.

### Fixed
- Driver Hours-of-Service is now enforced against a conservative plan of the real route, and a vehicle stays unavailable until it has unloaded (worst undisturbed vehicle-day: 1205 → 539 minutes, cap 540). The remaining storm overrun is documented as I2.
- README quickstart drift; the Gemini model is configurable (`GEMINI_MODEL`, default `gemini-2.5-flash`); OSRM/GraphHopper without `--base-url` is now reported as a planar fallback.

## 0.1.0
- MVP: SimPy engine, Gymnasium environment, nine policies, FastAPI, MCP server, Gradio and Streamlit UIs.

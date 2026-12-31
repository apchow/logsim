# HANDOFF

_Update this file at the end of every working session. Newest state first; keep it short._

**Last updated:** 2026-12-24 · branch `feat/lade-calibration` · see `git log` for the exact commit.

## State

logsim is a SimPy reverse-logistics simulator with nine dispatch policies, a CLI, a FastAPI service, a stdio
MCP server and a Streamlit dashboard. It ships with synthetic data, and `logisticsbt evaluate` runs it on a company's own network.
Version 0.2.0. Dual-licensed: AGPL-3.0-or-later or commercial.

| Area | Status | Evidence |
|---|---|---|
| Quickstart in README | Verified end to end, 2026-12-10 | every command run; all tests, ruff, mypy green |
| Data hygiene | `data/synthetic/` untracked; seed reproduces identical content | `uv run logisticsbt verify-data` vs `data/expected_hashes.json` |
| Simulator validation | 43/43 checks pass (HOS under mid-route disruptions fixed 2026-12-14) | `docs/validation.md` (regenerate: `uv run python -m app.validation`) |
| Benchmark | 9 policies × 3 scenarios × 20 seeds, CIs, hashes | `docs/results/benchmark.md` (regenerate: `uv run logisticsbt benchmark`) |
| API/MCP drift | Tests fail if code and docs disagree | `docs/contracts/*.json`, `tests/test_contracts.py`, `tests/test_smoke_servers.py` |
| Licensing | AGPL-3.0 `LICENSE` (verbatim from gnu.org, sha256 `0d96a4ff…`) + `COMMERCIAL-LICENSE.md` + `CLA.md`; CI `cla` job enforces the CLA on outside PRs | `.github/workflows/cla.yml` |
| Bring your own data | `logisticsbt evaluate --bundle DIR` writes a reproducible pilot report; optional `dispatch_log.csv` makes the baseline a replay of the company's own decisions (`history_replay`, with fidelity), `bundle.json` `cost_rates` sets their cost rates, `--annual-orders` adds a yearly impact projection | `docs/bring-your-own-data.md`, `examples/byod_template/`, `tests/test_bundle_evaluate.py` |
| Real-data calibration | `logisticsbt calibrate-lade` downloads the pinned LaDe-P Jilin pickup file (SHA-256 checked, not committed), replays its courier assignments with `history_replay` and writes simulated vs actual with every assumption; CI job `lade-calibration` fails if the page is stale. Measured on 5 seeds: on-time by window end 95.9 % simulated vs 99.9 % real (was 6.1 %), inside the window 69.0 % vs 75.4 %, replay fidelity 84.0 % (bar 80 %, was 1.4 %). Changes, all in the tuning log: speed fitted, shift cap fitted from real courier-days plus the hub trips and unloading the simulator counts, replay sees up to 1000 orders, exact lanes between places, couriers add pickups to the round they are on (engine switch `add_stops_to_routes_under_way`, off by default and left out of config hashes while off), early parcels logged 30 minutes before their window. Waits left: couriers on a round heading back to the hub (97 %); tried and not kept: couriers waiting at their last stop for more parcels (on-time and inside-window both fell) | `docs/calibration/lade_jilin.md`, `app/calibration/lade.py`, `tests/test_lade_calibration.py` |
| Indian COD and RTO pack | `logisticsbt cod-pack` writes 3 synthetic INR bundles (normal, festive surge, high RTO) with committed 5-seed reports; `rto_sealed` condition shortens inspection; every rate is an assumption | `docs/india-cod-rto.md`, `examples/india_cod_rto/`, `tests/test_india_cod_pack.py` |
| Business kit | Pilot scope, pricing **hypotheses**, outreach templates (nothing sent) | `docs/business/` |
| Game | "Dispatch Desk" in the private repo `apchow/logsim-dispatch` (draft PR #1); pins logsim `e946825` | that repo's README |

## How to run

```bash
uv sync --extra dev                      # needs download.pytorch.org + download-r2.pytorch.org reachable (CPU torch)
uv run pytest                            # ~1 min; includes live API / MCP / dashboard smoke tests
uv run ruff check app tests && uv run mypy app
uv run logisticsbt verify-data           # data reproducibility
uv run python -m app.validation --check  # validation page is current
uv run python -m app.contracts --check   # REST/MCP contracts match docs
uv run logisticsbt benchmark --verify    # ~3 min; regenerates and compares hashes
uv run logisticsbt calibrate-lade --check  # needs huggingface.co; LaDe-P calibration page is current
```

When you intentionally change an endpoint, MCP tool or dashboard view: edit `docs/api.md`, then
`uv run python -m app.contracts`. When you intentionally change engine behaviour: `uv run python -m app.validation`
and, if results move, `uv run logisticsbt benchmark` (commit the new `docs/results/*`).

## Open items (highest value first)

1. **Driver Hours-of-Service: fixed 2026-12-10; storm residual fixed 2026-12-14.** There were two causes. First, a vehicle looked free
   while queueing for a dock or unloading, so it was dispatched again mid-route. It is now `en_route` until unloaded.
   Second, the guard's `0.55×shortest + 0.45×Σ legs` estimate undercounted tours. The guard and every policy now use
   the engine's own tour plan at worst-case transit noise (`ReverseLogisticsSimulator._estimate_route_minutes`),
   checked once on each vehicle's final batch. Undisturbed: worst vehicle-day 538.8 min (cap 540; it was 1,205).
   **Storm (I2), fixed 2026-12-14:** `storm_tight_sla` reached 648.8 min/day because weather and carrier delay
   started mid-route. When travel gets slower than at dispatch, the driver now re-checks each remaining stop against
   the shift and drops the ones that no longer fit (back to the queue). Worst storm vehicle-day 539.5. Left open: if
   travel slows again during the last leg, the forced drive back can still overrun (no seeded run does), and dock
   queueing is not predicted (waits are ≤ 1.5 min in these scenarios).
2. **OR-Tools uses a conservative HOS bound.** Its linear model can't call the tour planner, so it uses a
   triangle-inequality bound (start→hub + Σ 2·hub→stop). That bound is loose, which is the main reason it fell from
   60 % to 52 % on-time in `baseline_normal` after the HOS fix. Dropping the bound and relying only on the exact
   post-check was tried and was worse (49.6 %). A tighter formulation, such as column generation over candidate
   tours, is the next step.
3. **Cost metric rewards not serving.** `do_nothing` has the lowest total cost in all three scenarios because the 55 /
   unserved-order penalty is cheaper than serving an order. Either raise the penalty, or report cost only alongside fill
   rate (the benchmark page already warns about this).
4. **`ppo_agent` is far worse than rule-based policies** (170–260 constraint violations per run after the HOS fix; it is the only policy that still violates).
   15 000 steps is almost certainly undertrained; it has not been tuned. Don't present RL results as meaningful yet.
5. **The `current_replay` baseline is an assumed rule** (sweeps at 10:00 and 16:00; ≈ 6 % on-time). Uplift vs it is
   therefore large and says little about any real operator. Needs a real-practice baseline or data.
6. **`gemini-4-hydrogen` could not be verified.** It appeared in none of the Gemini model listings I could search (snippets
   only, not the live page), so it was replaced by `GEMINI_MODEL` (default `gemini-2.5-flash`, an ID those listings do show).
   Neither ID was tested against the live API — no key was available. Verify against
   https://ai.google.dev/gemini-api/docs/models with a real key, and check the `client.interactions.create` call works.
7. **`--provider osrm|graphhopper` without `--base-url` is a planar approximation.** It is now labelled
   (`routing_source`), but no real OSRM/GraphHopper server has ever been exercised by the tests.
8. **No VRP benchmark.** Validation covers the tour builder (TSPLIB `pr107`, 0.70 % over optimum) but not CVRP/VRPTW,
   because the engine is not a VRP solver. Disruption overlays have no hand-computed case.
9. **Benchmark reproduction on GitHub: reproduced (deterministic policies).** Run 48645632236 on `ubuntu-latest`
   matched the config hash, all 20 dataset hashes and the results of all 8 deterministic policies exactly. PPO
   weights differ across CPUs, so `ppo_agent` rows differ (reported as a note, not a failure). Making PPO
   bit-reproducible across machines would need committed weights or deterministic torch kernels.
10. **Pricing is untested.** `docs/business/PRICING.md` figures are effort-based hypotheses, not market data.
    Record quotes and responses from the first discovery calls and revise them.
11. **`examples/demo/` is outbound-shaped** (depot → customer, 2-hour windows), so every policy scores 0 % on time on
    it. It is now labelled as an ingestion-format fixture (`examples/README.md`); evaluations use
    `examples/byod_template/`. Two tests depend on its exact contents (100 orders, snapshot hashes), so converting it
    to a returns network means updating those tests too.

## Environment notes

- Dev sandbox blocks `download.pytorch.org` / `download-r2.pytorch.org` by default; they were allow-listed for this session via an
  environment named `logsim`.
- `www.gnu.org` was allow-listed (for the license text); its connection sometimes resets, so retry.
- `UV_NATIVE_TLS` deprecation warning on every `uv run` is environmental, not from the repo.
- `ingest` no longer dirties git: `data/synthetic/` is ignored.

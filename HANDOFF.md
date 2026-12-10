# HANDOFF

_Update this file at the end of every working session. Newest state first; keep it short._

**Last updated:** 2026-12-10 · branch `claude/modest-euler-5am9lm` · see `git log` for the exact commit.

## State

logsim is a SimPy reverse-logistics simulator with nine dispatch policies, a CLI, a FastAPI service, a stdio
MCP server and a Gradio UI. It runs on **synthetic data only**.

| Area | Status | Evidence |
|---|---|---|
| Quickstart in README | Verified end to end, 2026-12-10 | every command run; all tests, ruff, mypy green |
| Data hygiene | `data/synthetic/` untracked; seed reproduces identical content | `uv run logisticsbt verify-data` vs `data/expected_hashes.json` |
| Simulator validation | 32/33 checks pass, 1 documented defect | `docs/validation.md` (regenerate: `uv run python -m app.validation`) |
| Benchmark | 9 policies × 3 scenarios × 20 seeds, CIs, hashes | `docs/results/benchmark.md` (regenerate: `uv run logisticsbt benchmark`) |
| API/MCP/Gradio drift | Tests fail if code and docs disagree | `docs/contracts/*.json`, `tests/test_contracts.py`, `tests/test_smoke_servers.py` |

## How to run

```bash
uv sync --extra dev                      # needs download.pytorch.org + download-r2.pytorch.org reachable (CPU torch)
uv run pytest                            # ~1 min; includes live API / MCP / Gradio smoke tests
uv run ruff check app tests && uv run mypy app
uv run logisticsbt verify-data           # data reproducibility
uv run python -m app.validation --check  # validation page is current
uv run python -m app.contracts --check   # REST/MCP/Gradio contracts match docs
uv run logisticsbt benchmark --verify    # ~3 min; regenerates and compares hashes
```

When you intentionally change an endpoint, MCP tool or Gradio handler: edit `docs/api.md`, then
`uv run python -m app.contracts`. When you intentionally change engine behaviour: `uv run python -m app.validation`
and, if results move, `uv run logisticsbt benchmark` (commit the new `docs/results/*`).

## Open items (highest value first)

1. **Driver Hours-of-Service is under-enforced.** Measured busy ÷ shift-cap = 1.23 for `fifo_edf`/`baseline_normal`
   (VEH-03 works ≈ 663 min/day against a 540 cap). `resource_utilization` is clipped to 1.0, hiding it. Likely cause
   (from reading, not proven): `ConstraintGuard` estimates route time as 0.55×shortest + 0.45×Σ legs and
   `worked_minutes_today` is only updated when a route ends. Fixing it will change every benchmark number — fix, then
   regenerate validation (check I should start passing; `test_known_deviations_are_still_deviations` will tell you to
   promote it) and the benchmark.
2. **Cost metric rewards not serving.** `do_nothing` has the lowest total cost in all three scenarios because the 55 /
   unserved-order penalty is cheaper than serving an order. Either raise the penalty, or report cost only alongside fill
   rate (the benchmark page already warns about this).
3. **`ppo_agent` is far worse than rule-based policies** (150–230 constraint violations per run, cost +33–67 % vs baseline).
   15 000 steps is almost certainly undertrained; it has not been tuned. Don't present RL results as meaningful yet.
4. **The `current_replay` baseline is an assumed rule** (sweeps at 10:00 and 16:00; ≈ 6 % on-time). Uplift vs it is
   therefore large and says little about any real operator. Needs a real-practice baseline or data.
5. **`gemini-4-hydrogen` could not be verified.** It appeared in none of the Gemini model listings I could search (snippets
   only, not the live page), so it was replaced by `GEMINI_MODEL` (default `gemini-2.5-flash`, an ID those listings do show).
   Neither ID was tested against the live API — no key was available. Verify against
   https://ai.google.dev/gemini-api/docs/models with a real key, and check the `client.interactions.create` call works.
6. **`--provider osrm|graphhopper` without `--base-url` is a planar approximation.** It is now labelled
   (`routing_source`), but no real OSRM/GraphHopper server has ever been exercised by the tests.
7. **No VRP benchmark.** Validation covers the tour builder (TSPLIB `pr107`, 0.70 % over optimum) but not CVRP/VRPTW,
   because the engine is not a VRP solver. Disruption overlays have no hand-computed case.
8. **CI is unproven.** The workflow was edited but not run on GitHub. The nightly `benchmark-reproduction` job
   assumes PPO is bit-reproducible on `ubuntu-latest`; it was only confirmed in the dev sandbox.

## Environment notes

- Dev sandbox blocks `download.pytorch.org` / `download-r2.pytorch.org` by default; they were allow-listed for this session via an
  environment named `logsim`. Gradio telemetry hosts (`huggingface.co`, `api.gradio.app`) stay blocked and are harmless.
- `UV_NATIVE_TLS` deprecation warning on every `uv run` is environmental, not from the repo.
- `ingest` no longer dirties git: `data/synthetic/` is ignored.

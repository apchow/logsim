# Good first issues

Each item is self-contained and has a clear definition of done. They come from the open items in [HANDOFF.md](../HANDOFF.md). They're also filed as GitHub issues labelled `good first issue`.

| # | Task | Done when | Size |
|---|---|---|---|
| 1 | **Replay baseline from dispatch logs.** Add an optional `dispatches.csv` (`order_id, vehicle_id, dispatched_at`) to the bundle format, and a `historical_replay` policy that reproduces it. | `evaluate` uses it as the baseline when the file is present; a test replays a 3-order log exactly | M |
| 2 | **Service-aware headline metric.** The total-cost metric rewards `do_nothing` (HANDOFF item 3). Add a `cost_per_served_order`, or a cost metric with an unserved-order penalty that can be configured. | Benchmark and pilot reports show it; `do_nothing` no longer has the best headline value | S |
| 3 | **Distances from latitude/longitude.** Accept `lat`/`lon` in `locations.csv` and project them to km (equirectangular around the centroid). | Loader test with three real coordinates checks the distances against haversine (±1 %) | S |
| 4 | **CVRP validation case.** Add one small CVRPLIB instance (e.g. `A-n32-k5`) to `app/validation/benchmark.py`, comparing total distance against the proven optimum. | It appears on the validation page with expected vs actual values and a stated tolerance | M |
| 5 | **Storm HOS residual (I2).** Re-plan or truncate routes when a disruption starts mid-route, so the 540-minute cap holds in `storm_tight_sla`. | Known issue I2 passes and moves out of "known deviations" | L |
| 6 | **Weekday calendars in CSV.** Support `working_days` in `calendars.csv` (e.g. `"0;1;2;3;4"`). | Loader test; the BYOD docs table is updated | S |

Read [CONTRIBUTING.md](../CONTRIBUTING.md) first, and tick the CLA line in your pull request.

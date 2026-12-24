# Bring your own data: evaluate dispatch policies on your network

`logisticsbt evaluate` runs every built-in dispatch policy on **your** return-pickup network. It compares them with your current rule and writes a pilot report with 95 % confidence intervals. The report is reproducible: re-running the same command with `--verify` fails if any number changes.

```bash
uv run logisticsbt evaluate --bundle path/to/your_bundle --out artifacts/pilot
# try it on the included example first:
uv run logisticsbt evaluate --bundle examples/byod_template/example --out artifacts/pilot --n-seeds 5
```

The output is `pilot_report.md` (human-readable) and `pilot_report.json` (every number, plus hashes). A finished example is in [`examples/byod_template/example_report/pilot_report.md`](../examples/byod_template/example_report/pilot_report.md).

**What logsim models.** It simulates **returns**: a vehicle collects items at `origin_id`, takes them to a return hub (`destination_hub_id`), and the hub inspects and dispositions them. Outbound delivery data (depot → customer) is rejected with an explanation.

## The bundle: one folder, one file per table

Each table is a `.csv` file (or `.parquet`) with a header row. **Column names are the engine's own field names.** A blank cell means "use the default". An unknown column is an error, never silently ignored, so a typo can't quietly change your results. Blank templates are in [`examples/byod_template/blank/`](../examples/byod_template/blank/).

### Required

**`locations.csv`**: every pickup zone and hub.

| column | required | meaning |
|---|---|---|
| `location_id`, `name` | yes | |
| `location_type` | yes | `return_hub` for hubs; `customer_zone` or `dropoff_point` for pickup areas |
| `x_km`, `y_km` | yes | planar coordinates in km (project lat/lon first, e.g. to UTM) |
| `dock_count`, `inspection_bays`, `storage_capacity_units` | hubs: yes in practice (defaults are 0) | hub capacity |
| `robot_units`, `calendar_id` | no | defaults 0, `cal_standard` |

**`vehicles.csv`**

| column | required | meaning |
|---|---|---|
| `vehicle_id`, `home_hub_id` | yes | `home_hub_id` must be a `return_hub` |
| `capacity_kg`, `capacity_m3`, `capacity_units` | yes | hard limits enforced by the constraint guard |
| `hazmat_certified` | no (false) | required to carry `hazmat_battery` items |
| `speed_kmph`, `cost_per_hour`, `cost_per_km` | no (45, 32, 1.15) | use your own cost units consistently |
| `calendar_id` | no (`cal_driver_day`) | |

**`skus.csv`**

| column | required | meaning |
|---|---|---|
| `sku_id`, `name`, `category` | yes | |
| `unit_weight_kg`, `unit_volume_m3` | yes | |
| `unit_value_usd`, `recovery_value_usd` | yes | any currency, as long as it's consistent |
| `inspection_minutes` | yes | hub inspection time per unit |
| `handling_class` | no (`standard`) | `standard`, `fragile`, `hazmat_battery` |
| `restockable`, `refurbishable`, `refurb_kit_sku_id` | no | |

**`orders.csv`**: one row per return (RMA).

| column | required | meaning |
|---|---|---|
| `order_id`, `sku_id`, `quantity` | yes | |
| `origin_id` | yes | pickup location |
| `destination_hub_id` | yes | must be a `return_hub` |
| **either** `created_minute`, `promise_window_start_minute`, `promise_window_end_minute` | yes | minutes from the start of the data |
| **or** `created_at`, `promise_at` (and optionally `available_at`) | yes | ISO-8601 timestamps **with a timezone**, e.g. `2026-03-02T09:15:00+01:00` |
| `priority` | no (1) | 1–5 |
| `requires_safety_segregation`, `return_reason`, `reported_condition`, `true_disposition`, `cancel_minute` | no | `true_disposition` is the inspection outcome, used only to score recovery value; `reported_condition=rto_sealed` marks an unopened return-to-origin parcel, which gets a shorter seal-and-label inspection ([Indian COD and RTO pack](india-cod-rto.md)) |

### Optional (each missing table gets a named default, printed in the report)

| table | default when missing |
|---|---|
| `lanes.csv` (`lane_id, origin_id, destination_id, distance_km, base_transit_minutes, cost_per_km`) | straight-line distance × 1.18 between coordinates, at 42 km/h |
| `drivers.csv` (`driver_id, assigned_vehicle_id, max_shift_minutes`) | one driver per vehicle, 540-minute Hours-of-Service cap |
| `calendars.csv` (`calendar_id, shift_start_hour, shift_end_hour, max_continuous_hours`; `working_days` isn't supported in CSV, so every day counts as a working day) | drivers 06:00–22:00, hubs 06:00–23:00 |
| `inventory.csv` (`timestamp_minute, location_id, sku_id, on_hand_restock_units, refurb_kit_units, reorder_point`) | 30 units and 35 refurb kits per hub × SKU |
| `dispatch_log.csv` (`order_id, vehicle_id, dispatch_minute` or `dispatched_at`) | no replay of your own decisions; the baseline is the assumed `current_replay` rule. See [Replay your own dispatch history](#replay-your-own-dispatch-history) |
| `bundle.json` | `{"name": "...", "synthetic": false, "cost_rates": {...}}`. Set `"synthetic": true` for made-up data, and the report will say so. `cost_rates` holds your own rates, which replace the simulator's assumed ones (see below) |

## What the evaluation does

- **Policies:** all built-in policies except `ppo_agent`, which must first be trained on your data (a pilot step).
- **Baseline:** with a `dispatch_log`, `history_replay`, a replay of your own recorded decisions. Without one, `current_replay`, an assumed rule of fixed sweeps at 10:00 and 16:00: **check whether this resembles your current rule**. When a log is given, `current_replay` still runs as one of the compared policies.
- **Seeds:** your orders are fixed. Seeds vary transit noise, disruption timing and inspection outcomes. All policies see the same randomness for a given seed (paired comparison).
- **Scenarios:** `baseline_normal`, `peak_surge_breakdown` and `storm_tight_sla`. Their disruption timings are scaled to your data's time span, and their vehicle and hub targets are mapped to your own IDs. Every adaptation is listed in the report.
- **Horizon:** the last promise time plus 12 hours, rounded up to whole days. Override it with `--horizon-minutes`.
- **Statistics:** mean ± 95 % Student-t interval, paired t-tests against the baseline, Holm-Bonferroni correction.

## Replay your own dispatch history

The strongest baseline is what you actually did. Add `dispatch_log.csv` with one row per dispatched order:

| column | meaning |
|---|---|
| `order_id` | an order from `orders.csv` |
| `vehicle_id` | the vehicle that took it, or `overflow` for a third-party carrier |
| `dispatch_minute` **or** `dispatched_at` | when you dispatched it: minutes on the same clock as your orders, or a UTC timestamp if your orders use `created_at` |

The baseline then becomes `history_replay`. At each decision it sends every order whose logged time has come to its logged vehicle, as long as the simulated vehicle can legally take it. Otherwise the order waits for the next decision, so the replay never breaks a hard constraint. Orders missing from the log are never dispatched, as in your record. When a stress scenario adds extra orders by copying real ones, each copy is handled like the order it copies: same vehicle, same delay after creation.

The report prints **replay fidelity** per scenario: the share of logged dispatches reproduced within one decision interval, later, or not at all. On the scenario that matches the period of your log, fidelity should be high. If it isn't, the simulated network (distances, shift lengths, capacities) differs from yours, and calibrating that is the first step of a pilot. [docs/calibration/lade_jilin.md](calibration/lade_jilin.md) does this on a public dataset of real courier pickups. Replaying a recorded `fifo_edf` run reproduces its results exactly; that is part of the test suite.

The log is validated: unknown orders and vehicles, duplicate rows, and dispatches before an order existed are rejected with the row number. Its SHA-256 is part of the config hash.

## Put a yearly figure on it

Add your volume, and optionally your money figures, to get a **Projected annual impact** section:

```bash
uv run logisticsbt evaluate --bundle your_bundle --out artifacts/pilot \
  --annual-orders 120000 --currency USD --currency-per-cost-unit 1.0 --value-per-on-time-order 4
```

| flag | meaning |
|---|---|
| `--annual-orders` | returns you handle per year; required for the section |
| `--currency` | label for money (default `cost units`) |
| `--currency-per-cost-unit` | what one simulated cost unit is worth; `1` if your costs are already in currency |
| `--value-per-on-time-order` | what one more on-time return is worth to you **beyond** the simulated late penalty (sooner refunds, fewer support contacts, kept customers) |

For each scenario the section shows:

- the recommended switch: the best on-time policy that serves at least as many returns as your rule and breaks no hard constraint;
- cost per return now and after the switch;
- yearly operating cost saved and extra on-time returns, each with its 95 % interval.

The figures scale the paired differences linearly to your volume. They don't change the simulation, its hashes or `--verify`.

**Check the cost per return first.** Simulated cost includes penalties. Unless you give your own rates, they are the simulator's assumed ones, and the report marks each rate `(assumed)` or `(yours)`. If cost per return is far from what you actually pay, add your rates to `bundle.json` and re-run:

```json
{
  "name": "acme-returns-2026",
  "cost_rates": {
    "late_penalty_per_hour": 6.5,
    "unserved_penalty_per_order": 120,
    "overflow_carrier_cost_per_order": 38
  }
}
```

| key | what it prices (in your cost units) | assumed default |
|---|---|---|
| `late_penalty_per_hour` | each hour a return is picked up late | 8 |
| `unserved_penalty_per_order` | each return not served by the end of the horizon | 55 |
| `violation_penalty_per_attempt` | each dispatch that breaks a hard constraint | 35 |
| `overflow_carrier_cost_per_order` | each return sent to the overflow carrier | 42 |
| `holding_cost_per_unit_hour` | each unit-hour of stock held at a hub | 0.05 |
| `stockout_penalty_per_unit` | each unit short of refurb kits | 25 |
| `empty_mile_cost_factor` | share of a lane's cost charged for an empty leg | 0.45 |

Unknown keys and negative values are rejected. Your rates become part of the config hash, so `--verify` covers them.

## Limits to keep in mind

- Distances are planar unless you supply `lanes.csv`. Road networks can differ a lot.
- The simulator is validated against hand-computed cases and a published routing benchmark ([validation](validation.md)), **not against any real operator's outcomes**. Treat absolute numbers as model outputs, and rely mainly on the *differences between policies*.
- When a disruption starts after a route has left, the driver re-checks each remaining pickup against the shift and leaves the ones that no longer fit for a later route. Dock queueing is not predicted.

## Data privacy

Everything runs locally. `evaluate` makes no network calls and writes only to `--out` and `--work-dir`. The report includes a SHA-256 of your dataset so you can prove which data a result came from, without sharing the data.

Want help running this on your data, or a replay of your real decisions as the baseline? See [business/PILOT.md](business/PILOT.md).

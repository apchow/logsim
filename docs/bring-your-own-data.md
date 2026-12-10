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
| `x_km`, `y_km` | yes, unless `lat`/`lon` are given | planar coordinates in km |
| `lat`, `lon` | instead of `x_km`/`y_km` | WGS84 degrees; projected to km around the centroid (equirectangular), which stays within 1 % of great-circle distance over a city or metro area. Give one pair or the other on each row, not both; empty `x_km`/`y_km` cells (as in the blank template) are ignored |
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
| `requires_safety_segregation`, `return_reason`, `reported_condition`, `true_disposition`, `cancel_minute` | no | `true_disposition` is the inspection outcome, used only to score recovery value |

### Optional (each missing table gets a named default, printed in the report)

| table | default when missing |
|---|---|
| `lanes.csv` (`lane_id, origin_id, destination_id, distance_km, base_transit_minutes, cost_per_km`) | straight-line distance × 1.18 between coordinates, at 42 km/h |
| `drivers.csv` (`driver_id, assigned_vehicle_id, max_shift_minutes`) | one driver per vehicle, 540-minute Hours-of-Service cap |
| `calendars.csv` (`calendar_id, shift_start_hour, shift_end_hour, max_continuous_hours`; `working_days` isn't supported in CSV, so every day counts as a working day) | drivers 06:00–22:00, hubs 06:00–23:00 |
| `inventory.csv` (`timestamp_minute, location_id, sku_id, on_hand_restock_units, refurb_kit_units, reorder_point`) | 30 units and 35 refurb kits per hub × SKU |
| `bundle.json` | `{"name": "...", "synthetic": false}`; set `"synthetic": true` for made-up data, and the report will say so |

## What the evaluation does

- **Policies:** all built-in policies except `ppo_agent`, which must first be trained on your data (a pilot step).
- **Baseline:** `current_replay`, an assumed rule of fixed sweeps at 10:00 and 16:00. **Check whether this resembles your current rule.** A paid pilot replaces it with a replay of your own historical decisions.
- **Seeds:** your orders are fixed. Seeds vary transit noise, disruption timing and inspection outcomes. All policies see the same randomness for a given seed (paired comparison).
- **Scenarios:** `baseline_normal`, `peak_surge_breakdown` and `storm_tight_sla`. Their disruption timings are scaled to your data's time span, and their vehicle and hub targets are mapped to your own IDs. Every adaptation is listed in the report.
- **Horizon:** the last promise time plus 12 hours, rounded up to whole days. Override it with `--horizon-minutes`.
- **Statistics:** mean ± 95 % Student-t interval, paired t-tests against the baseline, Holm-Bonferroni correction.

## Limits to keep in mind

- Distances are planar unless you supply `lanes.csv`. Road networks can differ a lot.
- The simulator is validated against hand-computed cases and a published routing benchmark ([validation](validation.md)), **not against any real operator's outcomes**. Treat absolute numbers as model outputs, and rely mainly on the *differences between policies*.
- The storm scenario can push a driver past the shift cap after a route has started (known deviation I2), so its figures are somewhat optimistic.

## Data privacy

Everything runs locally. `evaluate` makes no network calls and writes only to `--out` and `--work-dir`. The report includes a SHA-256 of your dataset so you can prove which data a result came from, without sharing the data.

Want help running this on your data, or a replay of your real decisions as the baseline? See [business/PILOT.md](business/PILOT.md).

# Indian COD and return-to-origin (RTO) pack

This pack lets you try logsim on the kind of returns an Indian e-commerce seller handles every day. Most of that volume is not customers sending things back. It is **return to origin (RTO)**: parcels that never got delivered, often because a cash-on-delivery (COD) buyer refused them at the door, and that now have to travel from the courier's delivery centre back to the seller's warehouse.

Everything in the pack is synthetic. The network, products, fleet and every rate are made up, and **every rate below is an assumption, not a measurement**. Use the pack to see how the policies compare on this shape of work and as a template for your own courier data, not as a forecast of anyone's costs.

## What is modelled

| Flow | Where the parcel starts | Where it goes | Fields in `orders.csv` |
|---|---|---|---|
| RTO, COD refused at the door | the last-mile delivery centre (`dropoff_point`), scanned in the same evening | the seller hub that shipped it | `return_reason=cod_refused`, `reported_condition=rto_sealed` |
| RTO, undeliverable after 3 attempts | the delivery centre, two days after the first attempt | the seller hub | `return_reason=customer_unavailable` or `address_issue`, `reported_condition=rto_sealed` |
| Customer return (RVP, reverse pickup) | the customer's area (`customer_zone`) | the nearest seller hub | the usual reasons and conditions (`size_or_fit`, `opened_good`, …) |

The only engine change is the new `reported_condition` value **`rto_sealed`**. An RTO parcel was never opened, so the hub checks the seal and label instead of doing a full inspection: it takes 0.3 of the SKU's inspection time (`app/rto.py`). That factor is an assumption. No other data uses `rto_sealed`, so every existing benchmark and example result is unchanged.

The forward deliveries themselves, delivery reattempts and the COD cash are not simulated. The pack simulates forward days only to decide which parcels come back, when, and from where.

## Scenarios and their assumed rates

| Scenario | Forward shipments a day | COD share | COD refused at door | COD undeliverable | Prepaid undeliverable | Customer returns (RVP) |
|---|---|---|---|---|---|---|
| `normal` | 600 | 55 % | 15 % | 5 % | 3 % | 7 % |
| `festive_surge` | 600, then ×1.8 and ×2.2 | 62 % | 20 % | 7 % | 4 % | 9 % |
| `high_rto` | 600 | 75 % | 28 % | 8 % | 4 % | 6 % |

All six rate columns are **assumptions** chosen to span an ordinary week, a festive sale and a COD-heavy seller in smaller towns. Replace them with your own numbers before you draw conclusions.

The other assumptions, also written into each bundle's `bundle.json` under `pack.assumptions`:

- A COD door refusal is marked RTO the same evening. Any other failed delivery becomes RTO after 3 attempts, one a day.
- RTO parcels are scanned in at the delivery centre between 18:30 and 21:30.
- An RTO parcel goes back to the nearest seller hub 65 % of the time and to the other hub 35 % of the time (the hub that shipped it).
- RTO promise: inspected at the seller hub within 36 hours of the scan.
- Customer returns are asked for 1 to 6 days after delivery and promised for pickup the next day, 09:00 to 21:00.
- RTO dispositions: 93 % restock, 5 % refurbish, 2 % liquidate.
- Road distance is 1.4 × straight-line distance, and lanes assume 20 km/h city traffic.
- Money is in INR: vehicle costs, SKU values and the bundle's `cost_rates` (for example ₹400 for a return left unserved) are assumptions.

Each bundle covers 3 days. What came out with seed 7:

| Scenario | Returns in the bundle | RTO | RVP | RTO as a share of forward shipments |
|---|---|---|---|---|
| `normal` | 353 | 232 | 121 | 12.2 % |
| `festive_surge` | 616 | 481 | 135 | 19.2 % |
| `high_rto` | 583 | 508 | 75 | 29.4 % |

## The synthetic network

Two seller hubs (`RPC-NORTH`, `RPC-SOUTH`), six courier delivery centres (`DC-…`), ten customer areas (`ZN-01` to `ZN-10`), four three-wheelers and two light commercial vehicles (six, the most the evaluation lets policies dispatch by default), and eight products from a ₹799 skincare kit to a ₹12,999 phone. The bundles are in [`examples/india_cod_rto/`](../examples/india_cod_rto/).

## Run it

```bash
# Rebuild the three bundles (the committed ones are byte-identical to this output)
uv run logisticsbt cod-pack --out examples/india_cod_rto --scenario all --seed 7

# Evaluate one scenario and check it reproduces the committed report
uv run logisticsbt evaluate --bundle examples/india_cod_rto/high_rto \
  --out examples/india_cod_rto/reports/high_rto --n-seeds 5 --scenarios baseline_normal --verify
```

`--scenario` takes `normal`, `festive_surge`, `high_rto` or `all`. A different `--seed` gives different orders on the same network.

## Results on the synthetic bundles

Five seeds each, from the committed reports in [`examples/india_cod_rto/reports/`](../examples/india_cod_rto/reports/). Cost per return is total cost (in INR under the assumed rates) divided by the returns in the bundle, and it includes the ₹400 penalty for each return left unserved.

| Scenario | Policy | On time | Served | Cost per return |
|---|---|---|---|---|
| `normal` | `current_replay` (two fixed sweeps a day) | 11 % | 29 % | ₹591 |
| | `ml_risk_scorer` | **48 %** | 100 % | ₹328 |
| | `fifo_edf` | 41 % | 100 % | ₹346 |
| | `ortools_optimizer` | 14 % | 100 % | ₹237 |
| `festive_surge` | `current_replay` | 7 % | 17 % | ₹500 |
| | `ml_risk_scorer` | **20 %** | 93 % | ₹357 |
| | `fifo_edf` | 16 % | 93 % | ₹367 |
| | `ortools_optimizer` | 6 % | 96 % | ₹275 |
| `high_rto` | `current_replay` | 6 % | 17 % | ₹511 |
| | `ml_risk_scorer` | **17 %** | 92 % | ₹343 |
| | `fifo_edf` | 16 % | 92 % | ₹352 |
| | `ortools_optimizer` | 4 % | 96 % | ₹287 |

In all three scenarios `ml_risk_scorer` is the most on-time policy that serves at least as many returns as the baseline, and the gain is statistically significant in each report. `ortools_optimizer` is the cheapest but late, partly because of its conservative driver-hours handling. On-time rates are low across the board because the small synthetic fleet is sized tightly against a 36-hour RTO promise; that is a property of these made-up numbers, not a claim about real couriers.

## Use your own courier data

Start from [`examples/india_cod_rto/template/orders.csv`](../examples/india_cod_rto/template/orders.csv), which has IST timestamps and one row per return. From a typical courier RTO export:

| Courier export | logsim `orders.csv` |
|---|---|
| AWB number | `order_id` |
| RTO-initiated (or RTO-in-transit) scan time | `created_at` |
| Delivery centre that holds the parcel | `origin_id` (a `dropoff_point` in `locations.csv`) |
| Seller warehouse that shipped it | `destination_hub_id` |
| NDR / RTO reason | `return_reason` (`cod_refused`, `customer_unavailable`, `address_issue`) |
| Your RTO promise | `promise_at` |
| (unopened RTO parcel) | `reported_condition=rto_sealed` |

Customer returns keep the standard columns described in [bring-your-own-data.md](bring-your-own-data.md). Copy the pack's `locations.csv`, `vehicles.csv` and the rest as a starting point and replace them with your own network, fleet and rates. Then run `logisticsbt evaluate --bundle your_folder/`.

## Limits

- Everything is synthetic and nothing is calibrated against a real company or courier.
- The engine's own fixed amounts (9 per route, 1.65 per km for the overflow carrier, and the hub processing minutes) are not rescaled to INR.
- SKU values sit in the `unit_value_usd` column, which the engine reads as a plain amount; in this pack it holds rupees.
- The 0.3 inspection factor for sealed RTO parcels is an assumption.
- Forward deliveries, reattempt decisions and COD cash collection are not simulated, so the pack cannot tell you how to lower the RTO rate itself, only how to move the returns once they exist.
- Absolute rupee figures are model outputs under the assumed rates. Compare policies with each other rather than reading the cost per return as a real cost.

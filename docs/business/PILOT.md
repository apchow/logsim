# Pilot: test your returns dispatch rules before you change them

**The question a pilot answers:** *"If we changed how we dispatch return pickups, how much would on-time rate, cost and fleet usage change on our own network, and how sure can we be?"*

logsim answers this by replaying your network and returns in a validated discrete-event simulator. It runs your current rule and several alternatives on the same orders under the same random conditions, and reports paired differences with 95 % confidence intervals. It doesn't touch live operations.

## Who it is for

- Third-party logistics providers running reverse logistics or returns processing
- Retailers and e-commerce brands that run their own return pickups
- Refurbishers and re-commerce operators with inspection and triage hubs
- Battery and e-waste collectors (hazmat certification and segregation are hard constraints in the model)

## What you get

| Week | Step | Deliverable |
|---|---|---|
| 1 | **Data intake.** Export locations, vehicles, SKUs and 2–8 weeks of returns to the [bundle format](../bring-your-own-data.md). We provide the templates and a validation run. | Validated bundle, plus a data-quality memo listing every default or assumption |
| 1–2 | **Calibration.** Replay your *actual* past dispatch decisions (`history_replay`) and compare the simulated KPIs with what really happened (on-time rate, cost per order, miles). Then tune distances, shifts and cost rates until replay fidelity is high and the gap is explained. | Calibration table: simulated vs actual, with the gap explained |
| 2–3 | **Policy comparison.** All built-in policies, plus up to two rules you describe, across normal, surge and disruption scenarios, at ≥ 20 seeds. | Pilot report: CIs, paired significance tests, constraint checks |
| 3–4 | **Read-out.** A recommendation with a projected yearly impact in your currency (cost saved and extra on-time returns, with 95 % intervals, from your volume and your cost rates) and what to watch if you roll it out. | 60-minute session, the final report, and a reproducible bundle with config and results hashes |

What makes it trustworthy:

- **Reproducible.** Every number carries a config hash and a results hash. Re-running the same command reproduces it exactly.
- **Honest about limits.** The simulator's [validation page](../validation.md) lists what it does and doesn't match, including known deviations.
- **Private.** The analysis runs on your machine or ours. Nothing goes to third-party services.

## What we need from you

- One data owner, about 4 hours across the pilot
- A data export, which can be anonymized (IDs can be hashed; coordinates can be shifted as long as distances are kept)
- A description of your current dispatch rule and any rules you want tested
- Yearly return volume and, if you have them, your real cost per late hour, per unserved return and per return handled (these replace the simulator's assumed penalty rates)
- If possible, a log of actual past dispatches (`dispatch_log.csv`: order, vehicle, time). It makes the baseline a replay of what you actually did, and its replay fidelity shows how much calibration the model needs

## Not included

- Live integration with your TMS or WMS (available as a follow-on)
- Real-time road routing (supply `lanes.csv` from your routing tool; we can help)
- Guarantees of operational savings. The pilot produces *evidence with uncertainty ranges*, not a promise.

## Commercial terms

Fixed fee, agreed up front. See [PRICING.md](PRICING.md) for how pilots, commercial licenses and support fit together.

**Start:** open a "Commercial license or pilot inquiry" issue on the repository, or run `logisticsbt evaluate` on the [example](../../examples/byod_template/) to see the report format first.

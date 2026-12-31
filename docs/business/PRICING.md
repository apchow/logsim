# Offers and pricing

> **Status: hypotheses for the maintainer to set and test.** No figure here comes from market research or a closed deal. Each one is a starting point derived from the effort involved, and should be revised after the first conversations.

logsim makes money in four ways. All of them rest on the AGPL-3.0 + commercial dual license ([COMMERCIAL-LICENSE.md](../../COMMERCIAL-LICENSE.md)).

| # | Offer | Buyer | What they pay for | Starting hypothesis | Why this number |
|---|---|---|---|---|---|
| 1 | **Pilot evaluation** | Ops or network-planning lead | A fixed-scope 2–4 week study on their data ([PILOT.md](PILOT.md)) | Fixed fee, **USD 8k–25k** by network size and number of scenarios | About 6–15 days of expert work. Low enough for one manager to approve, high enough to qualify the lead |
| 2 | **Commercial license** | Software vendors, and companies embedding or hosting logsim privately | Freedom from the AGPL's copyleft and network clauses, plus a warranty | **Annual**: from **USD 5k/yr** for internal closed use; **USD 20k+/yr** for embedding in a product sold to others | Priced against the cost of building and validating a simulator in-house, which is months of engineering |
| 3 | **Support and custom work retainer** | Teams that adopted it after a pilot | Priority fixes, upgrades, custom policies, data adapters, TMS/WMS integration | **USD 2k–6k/month**, or day rate for projects | Typical follow-on from a successful pilot |
| 4 | **Dispatch Desk (game)** | Individuals, logistics schools, corporate training | Pro unlock: campaign, sandbox, scenario editor | One-time **USD 5–10** for consumers; **per-seat or site licences** for training providers | Small direct revenue. Its main job is reach and a lead source for offers 1–3 |

## The funnel

```
Open-source repo + benchmark + validation page  ──►  credibility
Dispatch Desk game (free daily challenge)       ──►  reach / brand
            │
            ▼
logisticsbt evaluate on the example  ──►  "try it on our data"  ──►  PILOT (1)
                                                                    │
                                            ┌───────────────────────┴──────────────┐
                                            ▼                                      ▼
                                  Commercial license (2)               Support retainer (3)
```

## What to test first

1. **Pilot price sensitivity.** In the first five discovery calls, quote the fixed fee and record each response: yes, maybe, or no.
2. **Whether license buyers exist.** Count commercial-license inquiries per month once the repo is promoted. If there are none after about 3 months, weight pilots and the retainer more heavily.
3. **Game conversion.** Track the free-to-Pro ratio. If it's low, treat the game purely as marketing and don't spend more on features.

## What not to promise

- Savings percentages from the synthetic benchmark. Those numbers come from synthetic data and an assumed baseline (see [benchmark](../results/benchmark.md) caveats).
- Real-world accuracy beyond what the [validation page](../validation.md) shows.

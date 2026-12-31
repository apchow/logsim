# Outreach kit

Templates only. Nothing here has been sent. Pick recipients yourself, personalize the first line, and send from your own account. Every claim links to evidence in the repo; don't add claims that aren't backed by it.

## Who to contact (types, not names)

| Segment | Role to reach | Pain logsim addresses | Hook |
|---|---|---|---|
| Returns 3PLs | Head of reverse logistics, network planning | Late pickups, idle trucks, inspection backlogs at peaks | "See how your dispatch rule holds up in a 1.45× post-holiday surge with a truck down" |
| E-commerce / retail | Returns or customer-ops manager | Cost per return and pickup promise times | "On-time pickup rate vs cost, with confidence intervals, before you change anything" |
| Refurbishers / re-commerce | Operations director | Triage-hub capacity, recovery value | "Which dispatch policy keeps your inspection bays fed without overflow" |
| Battery & e-waste collectors | Compliance and fleet lead | Hazmat certification, segregation, driver hours | "Policies tested against hazmat, capacity and Hours-of-Service as hard constraints" |
| Logistics / OR educators | Course lead | Teaching dispatch trade-offs | Free game daily challenge, plus classroom licences |

Where to find them: LinkedIn searches by role and segment, reverse-logistics trade associations and their events, logistics programmes at universities, and the authors of open-source VRP or simulation tools (who are possible partners, not competitors).

## Email 1: first touch (operations lead)

> **Subject:** Testing return-pickup dispatch rules on your own network
>
> Hi {first name},
>
> {One line on something specific to them: a recent expansion, peak-season note, new hub.}
>
> I build logsim, an open-source simulator for return-pickup dispatch. It runs your current rule and several alternatives (earliest-deadline, cost-greedy, an OR-Tools optimizer and others) on *your* orders and fleet. The report shows on-time rate and cost with 95 % confidence intervals, and every result reproduces from a hash.
>
> Here is the report format, run on example data: {link to examples/byod_template/example_report/pilot_report.md}
>
> If seeing that on your own network would help, I run fixed-scope pilots (2–4 weeks, your data stays private). Worth a 20-minute call?
>
> {name}

## Email 2: follow-up after 5–7 days

> **Subject:** Re: Testing return-pickup dispatch rules
>
> Hi {first name}, one concrete example of what this shows. In the included example, the static twice-daily sweep rule gets about half of returns picked up on time. An earliest-deadline policy gets over 90 %, on the same orders and under the same disruptions. Your network will differ, which is exactly what a pilot measures.
> Happy to run the free `evaluate` command with you on a small anonymized extract first.

(Update the figures from the example report you link. If the example is regenerated, the numbers in this email must change with it.)

## Email 3: software vendor or partner (commercial license)

> **Subject:** Licensing a validated returns-dispatch simulator
>
> Hi {first name},
>
> {Their product} plans and dispatches returns. logsim is a discrete-event simulator for exactly that, AGPL-licensed with a commercial license available. It's validated against hand-computed cases and a TSPLIB benchmark (validation page: {link}), and its benchmark reproduces from a single command.
>
> If you'd like to offer customers what-if policy testing without building and validating a simulator yourselves, I'd be glad to discuss a commercial license or an embedded partnership.

## Discovery-call checklist (30 minutes)

1. How do you dispatch return pickups today: fixed sweeps, a dispatcher's judgement, or a tool?
2. Fleet size, hubs, daily return volume, and how they spread across peaks
3. Which KPI hurts most: on-time pickup, cost per return, hub backlog, or driver overtime?
4. What data can you export: orders with timestamps, vehicles, locations, and dispatch logs?
5. Who would approve a fixed-fee pilot, and what would the result need to show for a rollout?
6. Any constraints we must model: hazmat, time windows, union rules on hours?

Afterwards, record the answers and their reaction to the price (see "What to test first" in [PRICING.md](PRICING.md)).

## Evidence links

- Validation: [docs/validation.md](../validation.md)
- Benchmark (synthetic): [docs/results/benchmark.md](../results/benchmark.md)
- Example pilot report: [examples/byod_template/example_report/pilot_report.md](../../examples/byod_template/example_report/pilot_report.md)
- Known limits: [HANDOFF.md](../../HANDOFF.md), open items

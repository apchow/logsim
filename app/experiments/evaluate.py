"""Pilot evaluation: every dispatch policy on *one company's own network*, with confidence intervals.

The data are fixed (the company's bundle); seeds vary the simulator's randomness (transit noise,
disruption timing, inspection outcomes). Stress scenarios are adapted to the company's network and
time span, and every adaptation is written into the report.
"""

from __future__ import annotations

import json
import math
import platform
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.config import compute_config_hash
from app.data.bundle import BundleReport
from app.domain.entities import NetworkDataset, Scenario, ScenarioOverlay
from app.domain.enums import LocationType, OverlayType
from app.experiments.benchmark import (
    BASELINE,
    bench_settings,
    results_sha256,
    results_sha256_by_policy,
    run_grid,
    scenario_tables,
    summarize,
)
from app.experiments.registry import resolve_git_commit, resolve_git_dirty, resolve_lock_hash
from app.experiments.scenarios import load_scenarios
from app.policies.registry import TUNED_SUFFIX, available_policy_ids
from app.policies.rules.history import HistoryReplayPolicy

DEFAULT_EVAL_SCENARIOS = ("baseline_normal", "peak_surge_breakdown", "storm_tight_sla")
DEFAULT_EVAL_SEEDS = 10
# Learned policies need training on the company's data first; that is a pilot step, not a default.
# Tuned variants are opt-in: they change with the tuned store, and committed reports must stay reproducible.
DEFAULT_EVAL_POLICIES = tuple(p for p in available_policy_ids() if p != "ppo_agent" and not p.endswith(TUNED_SUFFIX))
# Replay of the company's own dispatch_log; available only when the bundle has one.
HISTORY_REPLAY = HistoryReplayPolicy.policy_id

_VEHICLE_TARGETED = {OverlayType.VEHICLE_BREAKDOWN}
_HUB_TARGETED = {OverlayType.WAREHOUSE_CAPACITY_REDUCTION}


@dataclass(frozen=True)
class EvaluateConfig:
    seeds: tuple[int, ...]
    scenarios: tuple[str, ...] = DEFAULT_EVAL_SCENARIOS
    policies: tuple[str, ...] = DEFAULT_EVAL_POLICIES
    baseline: str = BASELINE
    horizon_minutes: float | None = None  # None = cover the last promise + 12 h, rounded up to whole days

    @classmethod
    def default(cls, n_seeds: int = DEFAULT_EVAL_SEEDS, first_seed: int = 1) -> EvaluateConfig:
        return cls(seeds=tuple(range(first_seed, first_seed + n_seeds)))


@dataclass
class AdaptedScenarios:
    scenarios: list[Scenario]
    notes: list[str] = field(default_factory=list)


def auto_horizon(report: BundleReport) -> float:
    return float(max(1440, math.ceil((report.order_span_minutes + 720.0) / 1440.0) * 1440))


def adapt_scenarios(names: tuple[str, ...], dataset: NetworkDataset, horizon: float) -> AdaptedScenarios:
    """Fit the stock stress scenarios to this network: scale timings, remap vehicle/hub targets."""
    stock = load_scenarios()
    vehicles = sorted(v.vehicle_id for v in dataset.vehicles)
    hubs = sorted(loc.location_id for loc in dataset.locations if loc.location_type == LocationType.RETURN_HUB)
    out: list[Scenario] = []
    notes: list[str] = []
    for name in names:
        if name not in stock:
            raise ValueError(f"Unknown scenario {name!r}; choose from {sorted(stock)}")
        sc = stock[name]
        scale = horizon / sc.horizon_minutes
        overlays: list[ScenarioOverlay] = []
        for ov in sc.overlays:
            upd: dict[str, Any] = {
                "start_minute": round(ov.start_minute * scale, 1),
                "end_minute": None if ov.end_minute is None else round(ov.end_minute * scale, 1),
            }
            if ov.overlay_type in _VEHICLE_TARGETED and ov.target_id not in vehicles:
                new = vehicles[min(1, len(vehicles) - 1)]
                notes.append(f"{name}: {ov.overlay_type.value} target {ov.target_id} -> your vehicle {new}")
                upd["target_id"] = new
            if ov.overlay_type in _HUB_TARGETED and ov.target_id not in hubs:
                new = hubs[0]
                notes.append(f"{name}: {ov.overlay_type.value} target {ov.target_id} -> your hub {new}")
                upd["target_id"] = new
            overlays.append(ov.model_copy(update=upd))
        if abs(scale - 1.0) > 1e-9 and sc.overlays:
            notes.append(
                f"{name}: disruption timings scaled x{scale:.2f} from the stock {sc.horizon_minutes:.0f}-minute "
                f"horizon to {horizon:.0f} minutes"
            )
        out.append(sc.model_copy(update={"horizon_minutes": horizon, "overlays": overlays, "is_synthetic": dataset.is_synthetic}))
    return AdaptedScenarios(out, notes)


def run_evaluation(
    dataset: NetworkDataset,
    report: BundleReport,
    cfg: EvaluateConfig,
    work_dir: Path,
    progress: bool = True,
    on_run: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    log = report.dispatch_log
    if HISTORY_REPLAY in cfg.policies and not log:
        raise ValueError(f"{HISTORY_REPLAY} needs a dispatch_log table in the bundle")
    unknown = sorted(set(cfg.policies) - set(available_policy_ids()) - {HISTORY_REPLAY})
    if unknown:
        raise ValueError(f"Unknown policies {unknown}")
    if cfg.baseline not in cfg.policies:
        raise ValueError(f"Baseline {cfg.baseline!r} must be one of the evaluated policies")
    horizon = cfg.horizon_minutes or auto_horizon(report)
    adapted = adapt_scenarios(cfg.scenarios, dataset, horizon)
    settings, ppo_path = bench_settings(work_dir)
    settings = settings.model_copy(
        update={"simulation": settings.simulation.model_copy(update={"horizon_minutes": horizon, **report.cost_rates})}
    )
    replays: list[tuple[str, HistoryReplayPolicy]] = []

    def factory(pid: str, scenario_id: str) -> HistoryReplayPolicy | None:
        if pid != HISTORY_REPLAY:
            return None
        pol = HistoryReplayPolicy(log, settings.simulation.decision_interval_minutes)
        replays.append((scenario_id, pol))
        return pol

    df = run_grid(
        cfg.seeds, adapted.scenarios, cfg.policies, lambda _seed: dataset, settings, ppo_path, progress, factory, on_run
    )
    fidelity: dict[str, dict[str, int]] = {}
    for scn, pol in replays:
        agg = fidelity.setdefault(scn, {})
        for k, v in pol.fidelity().items():
            agg[k] = agg.get(k, 0) + v
    summary, comparison = summarize(df, cfg.baseline)
    payload = {
        "evaluate": {
            "seeds": list(cfg.seeds),
            "scenarios": list(cfg.scenarios),
            "policies": list(cfg.policies),
            "baseline": cfg.baseline,
            "horizon_minutes": horizon,
        },
        "dataset_sha256": report.dataset_sha256,
        **({"dispatch_log_sha256": report.dispatch_log_sha256()} if log else {}),
        "simulation": settings.simulation.hashed(),
        "scenario_definitions": {s.scenario_id: s.model_dump(mode="json") for s in adapted.scenarios},
    }
    return {
        "config": payload,
        "config_hash": compute_config_hash(payload),
        "bundle": report.to_dict(),
        "scenario_notes": adapted.notes,
        "provenance": {
            "git_commit": resolve_git_commit(),
            "git_dirty": resolve_git_dirty(),
            "uv_lock_hash": resolve_lock_hash(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "results_sha256": results_sha256(df),
        "results_sha256_by_policy": results_sha256_by_policy(df),
        "n_runs": len(df),
        "summary": summary,
        "comparison": comparison,
        **({"replay_fidelity": fidelity} if fidelity else {}),
    }


def _recommended(result: dict[str, Any], scn: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(baseline row, recommended row): the highest on-time policy that serves at least as many orders as the
    baseline and has no hard-constraint violations; ties (within 0.05 pp) go to the cheaper policy."""
    base = result["config"]["evaluate"]["baseline"]
    rows = {r["policy_id"]: r for r in result["summary"] if r["scenario_id"] == scn}
    b = rows[base]
    serving = [
        r for r in rows.values()
        if r["fill_rate"]["mean"] >= b["fill_rate"]["mean"] - 1e-9
        and (r["policy_id"] == base or r["constraint_violations"]["mean"] <= 0.5)
    ]
    best = max(serving, key=lambda r: (round(r["on_time_delivery_rate"]["mean"], 4), -r["total_cost"]["mean"]))
    return b, best


def _findings(result: dict[str, Any]) -> list[str]:
    """Plain-language, data-derived findings per scenario (no claims the numbers don't support)."""
    cfg = result["config"]["evaluate"]
    base = cfg["baseline"]
    comp = result["comparison"]
    out: list[str] = []
    for scn in cfg["scenarios"]:
        rows = {r["policy_id"]: r for r in result["summary"] if r["scenario_id"] == scn}
        b, best = _recommended(result, scn)
        line = (
            f"- **{scn}**: your current rule (`{base}`) is {100 * b['on_time_delivery_rate']['mean']:.1f} % on time "
            f"at {b['total_cost']['mean']:,.0f} cost units."
        )
        if best["policy_id"] != base:
            sig = [
                c for c in comp
                if c["scenario_id"] == scn and c["policy_id"] == best["policy_id"]
                and c["metric"] == "on_time_delivery_rate" and c["p_value_holm"] < 0.05
            ]
            gain = 100 * (best["on_time_delivery_rate"]["mean"] - b["on_time_delivery_rate"]["mean"])
            line += (
                f" Best on-time policy serving at least as many orders (cheapest on ties): `{best['policy_id']}` "
                f"({gain:+.1f} pp, {'statistically significant' if sig else 'not significant'} after Holm correction"
                f", cost {best['total_cost']['mean']:,.0f})."
            )
        else:
            line += " No policy beats it on on-time rate without serving fewer orders."
        bad = [pid for pid, r in rows.items() if r["constraint_violations"]["mean"] > 0.5]
        if bad:
            line += f" Hard-constraint violations: {', '.join(f'`{p}`' for p in bad)} — treat their numbers as invalid."
        out.append(line)
    return out


@dataclass(frozen=True)
class Economics:
    """The customer's own numbers that turn simulated differences into money. All optional except volume."""

    annual_orders: int
    currency: str = "cost units"
    currency_per_cost_unit: float = 1.0
    value_per_on_time_order: float | None = None

    def __post_init__(self) -> None:
        if self.annual_orders < 1:
            raise ValueError("annual_orders must be at least 1")
        if not math.isfinite(self.currency_per_cost_unit) or self.currency_per_cost_unit <= 0:
            raise ValueError("currency_per_cost_unit must be a positive number")
        if self.value_per_on_time_order is not None and (
            not math.isfinite(self.value_per_on_time_order) or self.value_per_on_time_order < 0
        ):
            raise ValueError("value_per_on_time_order must be zero or more")


def _paired(result: dict[str, Any], scn: str, pid: str, metric: str) -> dict[str, Any] | None:
    return next(
        (c for c in result["comparison"] if c["scenario_id"] == scn and c["policy_id"] == pid and c["metric"] == metric),
        None,
    )


def impact_projection(result: dict[str, Any], econ: Economics) -> dict[str, Any]:
    """Scale each scenario's paired difference (recommended policy vs baseline) to a year of the customer's volume.

    Uses only numbers already in the result, so the simulation hashes are unchanged. Intervals are the paired 95 %
    t-intervals scaled linearly; the total's interval adds the two bounds, which is conservative, not a joint CI.
    """
    sim_orders = int(result["bundle"]["counts"]["orders"])
    scale = econ.annual_orders / sim_orders
    rows: list[dict[str, Any]] = []
    for scn in result["config"]["evaluate"]["scenarios"]:
        b, best = _recommended(result, scn)
        row: dict[str, Any] = {
            "scenario_id": scn,
            "recommended_policy": best["policy_id"],
            "cost_per_order_now": b["total_cost"]["mean"] / sim_orders * econ.currency_per_cost_unit,
            "cost_per_order_after": best["total_cost"]["mean"] / sim_orders * econ.currency_per_cost_unit,
        }
        if best["policy_id"] == b["policy_id"]:
            row.update(cost_saving=None, extra_on_time_orders=None, on_time_value=None, total=None)
            rows.append(row)
            continue
        cost = _paired(result, scn, best["policy_id"], "total_cost")
        otd = _paired(result, scn, best["policy_id"], "on_time_delivery_rate")
        if cost is None or otd is None:
            raise ValueError(f"{scn}: no paired comparison for {best['policy_id']}")
        k = scale * econ.currency_per_cost_unit
        # total_cost uplift is baseline - policy (positive = cheaper); on-time uplift is policy - baseline
        row["cost_saving"] = {"mean": cost["uplift_abs"] * k, "low": cost["ci_95_low"] * k,
                              "high": cost["ci_95_high"] * k, "p_holm": cost["p_value_holm"]}
        row["extra_on_time_orders"] = {"mean": otd["uplift_abs"] * econ.annual_orders,
                                       "low": otd["ci_95_low"] * econ.annual_orders,
                                       "high": otd["ci_95_high"] * econ.annual_orders, "p_holm": otd["p_value_holm"]}
        if econ.value_per_on_time_order is not None:
            v = econ.value_per_on_time_order
            e = row["extra_on_time_orders"]
            row["on_time_value"] = {"mean": e["mean"] * v, "low": e["low"] * v, "high": e["high"] * v}
        else:
            row["on_time_value"] = None
        parts = [row["cost_saving"]] + ([row["on_time_value"]] if row["on_time_value"] else [])
        row["total"] = {key: sum(x[key] for x in parts) for key in ("mean", "low", "high")}
        rows.append(row)
    return {
        "economics": {
            "annual_orders": econ.annual_orders,
            "currency": econ.currency,
            "currency_per_cost_unit": econ.currency_per_cost_unit,
            "value_per_on_time_order": econ.value_per_on_time_order,
            "simulated_orders": sim_orders,
        },
        "scenarios": rows,
    }


def _rates(result: dict[str, Any]) -> str:
    sim = result["config"]["simulation"]
    names = {
        "late_penalty_per_hour": "per late hour",
        "unserved_penalty_per_order": "per unserved return",
        "violation_penalty_per_attempt": "per constraint breach",
        "stockout_penalty_per_unit": "per stockout unit",
    }
    own = set(result["bundle"].get("cost_rates") or {})
    return ", ".join(
        f"{sim[k]:g} cost units {v}" + (" (yours)" if k in own else " (assumed)") for k, v in names.items() if k in sim
    )


def _money(x: float, cur: str) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}{abs(x):,.0f} {cur}"


def _range(cell: dict[str, float], cur: str) -> str:
    return f"**{_money(cell['mean'], cur)}** ({_money(cell['low'], cur)} to {_money(cell['high'], cur)})"


def render_impact(result: dict[str, Any]) -> list[str]:
    imp = result.get("impact")
    if not imp:
        return [
            "## Projected annual impact",
            "",
            "_Not computed. Re-run with `--annual-orders N` (and optionally `--currency`, `--currency-per-cost-unit`, "
            "`--value-per-on-time-order`) to turn the differences below into a yearly figure._",
            "",
        ]
    e = imp["economics"]
    cur = e["currency"]
    lines = [
        "## Projected annual impact",
        "",
        f"Scaled from {e['simulated_orders']} simulated orders to **{e['annual_orders']:,} orders a year**, "
        f"at {e['currency_per_cost_unit']:g} {cur} per simulated cost unit. Each row assumes every day of the year "
        "looks like that scenario, so read the rows as a range, not a sum. Brackets are 95 % intervals.",
        "",
        "| scenario | switch to | cost per return, now → after | operating cost saved / year "
        "| extra on-time returns / year |"
        + (" value of those / year | total / year |" if e["value_per_on_time_order"] is not None else ""),
        "|---|---|---|---|---|" + ("---|---|" if e["value_per_on_time_order"] is not None else ""),
    ]
    for r in imp["scenarios"]:
        per = f"{r['cost_per_order_now']:,.2f} → {r['cost_per_order_after']:,.2f} {cur}"
        if r["cost_saving"] is None:
            lines.append(f"| {r['scenario_id']} | keep current rule | {per} | 0 | 0 |"
                         + (" 0 | 0 |" if e["value_per_on_time_order"] is not None else ""))
            continue
        x = r["extra_on_time_orders"]
        cells = [
            r["scenario_id"], f"`{r['recommended_policy']}`", per, _range(r["cost_saving"], cur),
            f"**{x['mean']:,.0f}** ({x['low']:,.0f} to {x['high']:,.0f})",
        ]
        if e["value_per_on_time_order"] is not None:
            cells += [_range(r["on_time_value"], cur), _range(r["total"], cur)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "How to read this:",
        "",
        "- **Operating cost** is the simulator's total cost: transport, holding and processing, **plus penalties** "
        f"charged at these rates: {_rates(result)}. "
        "When penalties dominate, most of the saving is avoided lateness and unserved returns, valued at those "
        "rates. **Check the cost per return against your real figure first**; if it is far off, put your own "
        "rates in the bundle's `bundle.json` under `cost_rates` and re-run. "
        "A negative saving means the recommended rule costs more to run.",
    ]
    if e["value_per_on_time_order"] is not None:
        lines.append(
            f"- **Value of extra on-time returns** uses your figure of {e['value_per_on_time_order']:g} {cur} per "
            "return (refunds issued sooner, fewer support contacts, kept customers). It comes **on top of** the "
            "simulated late penalties, so set it to what lateness costs you beyond those."
        )
    lines += [
        "- Linear scaling assumes your year looks like the simulated span. Seasonality, network changes and "
        "growth are not modelled. A pilot calibrates this against your own history.",
        "- The total's bracket adds the two bounds: it is wider than a joint interval, not narrower.",
        "",
    ]
    return lines


def _baseline_lines(result: dict[str, Any]) -> list[str]:
    base = result["config"]["evaluate"]["baseline"]
    if base != HISTORY_REPLAY:
        return [
            f"- **The baseline `{base}` stands in for your current dispatch rule** (static sweeps at 10:00 and "
            "16:00). Add a `dispatch_log` table to the bundle and the baseline becomes a replay of your own "
            "recorded decisions (`history_replay`).",
        ]
    lines = [
        "- **The baseline `history_replay` replays your own dispatch log**: each order goes to the vehicle you "
        "used, at the time you dispatched it. When the simulated vehicle can't legally take it at that time, "
        "the order waits for the next decision. Orders missing from the log are never dispatched by it.",
    ]
    for scn, f in sorted((result.get("replay_fidelity") or {}).items()):
        total = max(1, f["logged"])
        lines.append(
            f"- Replay fidelity, {scn} (all seeds): {100 * f['replayed_on_time'] / total:.1f} % of logged dispatches "
            f"reproduced within one decision interval, {100 * f['replayed_late'] / total:.1f} % later, "
            f"{100 * f['not_replayed'] / total:.1f} % not at all"
            + (
                f"; {f['derived']} extra scenario orders were handled like the logged order they copy"
                if f.get("derived") else ""
            )
            + ". Low fidelity means the simulation differs from your operation, so calibrate before trusting "
            "the comparison."
        )
    return lines


def render_pilot_markdown(result: dict[str, Any]) -> str:
    cfg = result["config"]["evaluate"]
    bundle = result["bundle"]
    prov = result["provenance"]
    seeds = cfg["seeds"]
    data_kind = "**synthetic example data**" if bundle.get("synthetic") else "your data"
    lines = [
        f"# Pilot evaluation: {len(cfg['policies'])} dispatch policies on {data_kind}",
        "",
        "_Generated by `logisticsbt evaluate`. Re-run the same command to reproduce; "
        "`--verify` fails if any number differs._",
        "",
        "## What was evaluated",
        "",
        "| | |",
        "|---|---|",
        f"| data | `{bundle['source_dir']}` — " + ", ".join(f"{v} {k}" for k, v in bundle["counts"].items()) + " |",
        f"| data hash (SHA-256) | `{bundle['dataset_sha256']}` |",
        f"| simulated span | {cfg['horizon_minutes'] / 1440:.0f} day(s) ({cfg['horizon_minutes']:.0f} min) |",
        f"| seeds | {seeds[0]}…{seeds[-1]} (N = {len(seeds)}); seeds vary transit noise, disruption timing and inspection outcomes, not your orders |",
        f"| scenarios | {', '.join(cfg['scenarios'])} |",
        f"| your current rule (baseline) | `{cfg['baseline']}` |",
        f"| config hash | `{result['config_hash']}` |",
        f"| results hash | `{result['results_sha256']}` |",
        f"| code | git `{prov['git_commit']}`{' (dirty tree)' if prov['git_dirty'] else ''}, uv.lock `{prov['uv_lock_hash']}` |",
        "",
        "## Findings (computed from the tables below)",
        "",
        *_findings(result),
        "",
        *render_impact(result),
        "## Assumptions you should check",
        "",
        *_baseline_lines(result),
        "- Costs are in your data's cost units"
        + (
            f"; the impact section converts them at {result['impact']['economics']['currency_per_cost_unit']:g} "
            f"{result['impact']['economics']['currency']} per unit."
            if result.get("impact") else "; nothing is converted to currency."
        ),
        *[f"- {d}" for d in bundle["defaults"]],
        *[f"- {n}" for n in result["scenario_notes"]],
        "- Known simulator limits: [validation page](https://github.com/apchow/logsim/blob/main/docs/validation.md) "
        "(what is and is not checked).",
        "",
        "Cells are `mean ± half-width of a 95 % Student-t interval across seeds`; uplift columns are paired "
        "differences vs the baseline with Holm-Bonferroni-adjusted p-values.",
        "",
    ]
    lines += scenario_tables(result, cfg["scenarios"], cfg["baseline"])
    return "\n".join(lines)


def write_pilot_outputs(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "pilot_report.json"
    md = out_dir / "pilot_report.md"
    js.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    md.write_text(render_pilot_markdown(result) + "\n", encoding="utf-8")
    return js, md


def verify_pilot(result: dict[str, Any], committed_json: Path) -> list[str]:
    old = json.loads(committed_json.read_text(encoding="utf-8"))
    problems = []
    for key in ("config_hash", "results_sha256"):
        if old.get(key) != result.get(key):
            problems.append(f"{key}: committed {old.get(key)} != regenerated {result.get(key)}")
    if old["bundle"]["dataset_sha256"] != result["bundle"]["dataset_sha256"]:
        problems.append("input data differ from the data the report was made with")
    return problems

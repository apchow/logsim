"""Pilot evaluation: every dispatch policy on *one company's own network*, with confidence intervals.

The data are fixed (the company's bundle); seeds vary the simulator's randomness (transit noise,
disruption timing, inspection outcomes). Stress scenarios are adapted to the company's network and
time span, and every adaptation is written into the report.
"""

from __future__ import annotations

import json
import math
import platform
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
from app.policies.registry import available_policy_ids

DEFAULT_EVAL_SCENARIOS = ("baseline_normal", "peak_surge_breakdown", "storm_tight_sla")
DEFAULT_EVAL_SEEDS = 10
# Learned policies need training on the company's data first; that is a pilot step, not a default.
DEFAULT_EVAL_POLICIES = tuple(p for p in available_policy_ids() if p != "ppo_agent")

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
) -> dict[str, Any]:
    unknown = sorted(set(cfg.policies) - set(available_policy_ids()))
    if unknown:
        raise ValueError(f"Unknown policies {unknown}")
    if cfg.baseline not in cfg.policies:
        raise ValueError(f"Baseline {cfg.baseline!r} must be one of the evaluated policies")
    horizon = cfg.horizon_minutes or auto_horizon(report)
    adapted = adapt_scenarios(cfg.scenarios, dataset, horizon)
    settings, ppo_path = bench_settings(work_dir)
    settings = settings.model_copy(
        update={"simulation": settings.simulation.model_copy(update={"horizon_minutes": horizon})}
    )
    df = run_grid(cfg.seeds, adapted.scenarios, cfg.policies, lambda _seed: dataset, settings, ppo_path, progress)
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
        "simulation": settings.simulation.model_dump(mode="json"),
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
    }


def _findings(result: dict[str, Any]) -> list[str]:
    """Plain-language, data-derived findings per scenario (no claims the numbers don't support)."""
    cfg = result["config"]["evaluate"]
    base = cfg["baseline"]
    comp = result["comparison"]
    out: list[str] = []
    for scn in cfg["scenarios"]:
        rows = {r["policy_id"]: r for r in result["summary"] if r["scenario_id"] == scn}
        b = rows[base]
        serving = [r for r in rows.values() if r["fill_rate"]["mean"] >= b["fill_rate"]["mean"] - 1e-9]
        # Highest on-time rate; ties (within 0.05 pp) go to the cheaper policy.
        best = max(serving, key=lambda r: (round(r["on_time_delivery_rate"]["mean"], 4), -r["total_cost"]["mean"]))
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
        "## Assumptions you should check",
        "",
        f"- **The baseline `{cfg['baseline']}` stands in for your current dispatch rule** (static sweeps at 10:00 and "
        "16:00). If your rule differs, a pilot replaces it with a faithful replay of your own decisions.",
        "- Costs are in your data's cost units; nothing is converted to currency.",
        *[f"- {d}" for d in bundle["defaults"]],
        *[f"- {n}" for n in result["scenario_notes"]],
        "- Known simulator limits: [validation page](https://github.com/apchow/logsim/blob/main/docs/validation.md) "
        "(including the storm Hours-of-Service overrun, I2).",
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

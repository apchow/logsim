"""One-command, reproducible benchmark: all registered policies × scenarios × N seeds.

Design choices that keep the published numbers honest:

* **A fresh synthetic dataset per seed.** Seeds therefore capture demand/instance variability and
  simulator noise, not just simulator noise on one fixed order list.
* **Paired design.** For a given (scenario, seed) every policy sees the identical dataset and
  simulator RNG stream, so policy-vs-baseline differences are paired.
* **PPO is evaluated out-of-sample.** It is trained once on dataset seed `train_seed` (not an
  evaluation seed) and only then scored on the evaluation seeds.
* **Everything that can change a number is hashed** into `config_hash`; the per-run results are hashed
  into `results_sha256`, and `--verify` regenerates and compares both.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.config import AppSettings, compute_config_hash, load_app_settings
from app.data.normalization import dataset_content_sha256
from app.data.synthetic import generate_synthetic_dataset
from app.domain.entities import NetworkDataset, Scenario
from app.evaluation.statistics import compare_policies_paired
from app.experiments.registry import resolve_git_commit, resolve_git_dirty, resolve_lock_hash
from app.experiments.runner import run_single_episode
from app.experiments.scenarios import load_scenarios
from app.policies.base import BasePolicy
from app.policies.registry import TUNED_SUFFIX, available_policy_ids, build_policy

DEFAULT_SCENARIOS = ("baseline_normal", "peak_surge_breakdown", "storm_tight_sla")
DEFAULT_FIRST_SEED = 1001
DEFAULT_N_SEEDS = 20
DEFAULT_TRAIN_SEED = 42
DEFAULT_PPO_TIMESTEPS = 15_000
BASELINE = "current_replay"

TABLE_METRICS = [
    "total_cost",
    "net_cost_after_recovery",
    "on_time_delivery_rate",
    "fill_rate",
    "constraint_violations",
    "empty_miles_km",
]
# Columns excluded from the results hash because they vary run-to-run by design.
_VOLATILE = {"run_id", "runtime_seconds"}


@dataclass(frozen=True)
class BenchmarkConfig:
    seeds: tuple[int, ...]
    scenarios: tuple[str, ...] = DEFAULT_SCENARIOS
    policies: tuple[str, ...] = ()
    baseline: str = BASELINE
    train_seed: int = DEFAULT_TRAIN_SEED
    ppo_timesteps: int = DEFAULT_PPO_TIMESTEPS
    orders_per_day: int = 110

    @classmethod
    def default(cls, n_seeds: int = DEFAULT_N_SEEDS, first_seed: int = DEFAULT_FIRST_SEED) -> BenchmarkConfig:
        return cls(
            seeds=tuple(range(first_seed, first_seed + n_seeds)),
            policies=tuple(p for p in available_policy_ids() if not p.endswith(TUNED_SUFFIX)),
        )


def _config_payload(cfg: BenchmarkConfig, settings: AppSettings) -> dict[str, Any]:
    scenarios = load_scenarios()
    return {
        "benchmark": {
            "seeds": list(cfg.seeds),
            "scenarios": list(cfg.scenarios),
            "policies": list(cfg.policies),
            "baseline": cfg.baseline,
            "train_seed": cfg.train_seed,
            "ppo_timesteps": cfg.ppo_timesteps,
            "orders_per_day": cfg.orders_per_day,
            "dataset_per_seed": True,
        },
        "simulation": settings.simulation.hashed(),
        # model_output_path is machine-specific, so it is excluded from the hashed config
        "rl": {
            k: v
            for k, v in settings.rl.model_dump(mode="json").items()
            if k != "model_output_path"
        }
        | {"total_timesteps": cfg.ppo_timesteps},
        "scenario_definitions": {s: scenarios[s].model_dump(mode="json") for s in cfg.scenarios},
    }


def results_sha256(df: pd.DataFrame) -> str:
    """Hash of the per-run KPI table, independent of row order, run ids and wall-clock timings."""
    cols = sorted(c for c in df.columns if c not in _VOLATILE)
    canon = df[cols].sort_values(["scenario_id", "policy_id", "seed"]).round(6)
    return hashlib.sha256(canon.to_csv(index=False).encode("utf-8")).hexdigest()


# Policies whose results depend on trained weights; float training differs across CPUs.
LEARNED_POLICIES = frozenset({"ppo_agent"})


def results_sha256_by_policy(df: pd.DataFrame) -> dict[str, str]:
    """Per-policy results hashes, so a cross-platform PPO difference cannot mask the others."""
    return {str(pid): results_sha256(grp) for pid, grp in df.groupby("policy_id", sort=True)}


def _ppo_weights_sha256(path: Path) -> str:
    """Hash the network weights (the zip container embeds timestamps, so its bytes are not stable)."""
    from stable_baselines3 import PPO

    model = PPO.load(str(path), device="cpu")
    digest = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def _mean_ci(values: np.ndarray) -> tuple[float, float]:
    """Mean and half-width of the 95 % Student-t interval across seeds."""
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, float("nan")
    half = float(stats.t.ppf(0.975, df=n - 1)) * float(np.std(values, ddof=1)) / np.sqrt(n)
    return mean, half


def run_benchmark(cfg: BenchmarkConfig, work_dir: Path, progress: bool = True) -> dict[str, Any]:
    """Execute the full grid and return the JSON-serialisable result bundle."""
    settings, ppo_path = bench_settings(work_dir)
    scenario_map = load_scenarios()
    scenarios = [scenario_map[s] for s in cfg.scenarios]

    ppo_sha: str | None = None
    if "ppo_agent" in cfg.policies:
        from app.policies.rl.ppo_trainer import train_ppo_policy

        train_ds = generate_synthetic_dataset(seed=cfg.train_seed, orders_per_day=cfg.orders_per_day)
        ppo_path.parent.mkdir(parents=True, exist_ok=True)
        train_ppo_policy(
            dataset=train_ds,
            scenarios=scenarios,
            rl_settings=settings.rl.model_copy(update={"total_timesteps": cfg.ppo_timesteps}),
            sim_settings=settings.simulation,
            seed=cfg.train_seed,
            output_path=ppo_path,
        )
        ppo_sha = _ppo_weights_sha256(ppo_path)

    dataset_hashes: dict[int, str] = {}

    def dataset_for(seed: int) -> NetworkDataset:
        ds = generate_synthetic_dataset(seed=seed, orders_per_day=cfg.orders_per_day)
        dataset_hashes[seed] = dataset_content_sha256(ds)
        return ds

    df = run_grid(cfg.seeds, scenarios, cfg.policies, dataset_for, settings, ppo_path, progress)
    summary, comparison = summarize(df, cfg.baseline)

    payload = _config_payload(cfg, settings)
    return {
        "config": payload,
        "config_hash": compute_config_hash(payload),
        "provenance": {
            "git_commit": resolve_git_commit(),
            "git_dirty": resolve_git_dirty(),
            "uv_lock_hash": resolve_lock_hash(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "dataset_content_sha256": {str(k): v for k, v in dataset_hashes.items()},
            "ppo_weights_sha256": ppo_sha,
        },
        "results_sha256": results_sha256(df),
        "results_sha256_by_policy": results_sha256_by_policy(df),
        "n_runs": len(df),
        "summary": summary,
        "comparison": comparison,
    }


def bench_settings(work_dir: Path) -> tuple[AppSettings, Path]:
    """Settings for an isolated grid run: no MLflow, scratch registry, PPO weights under work_dir."""
    settings = load_app_settings().model_copy(
        update={
            "artifacts_dir": work_dir,
            "duckdb_path": work_dir / "registry.duckdb",
            "mlflow_enabled": False,
        }
    )
    ppo_path = work_dir / "models" / "ppo_benchmark.zip"
    settings = settings.model_copy(
        update={"rl": settings.rl.model_copy(update={"model_output_path": str(ppo_path)})}
    )
    return settings, ppo_path


def run_grid(
    seeds: tuple[int, ...],
    scenarios: list[Scenario],
    policies: tuple[str, ...],
    dataset_for: Callable[[int], NetworkDataset],
    settings: AppSettings,
    ppo_path: Path,
    progress: bool = True,
    policy_factory: Callable[[str, str], BasePolicy | None] | None = None,
    on_run: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Run every (seed, scenario, policy) episode; one KPI row per run.

    For a given seed every policy sees the same dataset and simulator RNG stream (paired design).
    ``policy_factory(policy_id, scenario_id)`` may build a policy the registry can't (e.g. a replay of a
    company's own dispatch log); returning None falls back to the registry.
    ``on_run(done, total)`` is called after each finished episode (progress reporting only; it never
    changes what is simulated).
    """
    rows: list[dict[str, Any]] = []
    total = len(seeds) * len(scenarios) * len(policies)
    for i, seed in enumerate(seeds, start=1):
        ds = dataset_for(seed)
        for scenario in scenarios:
            for pid in policies:
                custom = policy_factory(pid, scenario.scenario_id) if policy_factory else None
                policy = custom if custom is not None else build_policy(pid, ppo_model_path=ppo_path)
                run = run_single_episode(
                    dataset=ds,
                    scenario=scenario,
                    policy=policy,
                    seed=seed,
                    settings=settings,
                    experiment_name="benchmark",
                    registry=None,
                    persist_events_to_db=False,
                )
                rows.append(run.metrics.model_dump(mode="json"))
                if on_run is not None:
                    on_run(len(rows), total)
        if progress:
            print(f"  seed {seed} done ({i}/{len(seeds)})", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, baseline: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per (scenario, policy) means with 95 % CIs, and paired Holm-adjusted comparisons vs baseline."""
    comparison = compare_policies_paired(df, baseline_policy_id=baseline)
    summary: list[dict[str, Any]] = []
    for (scn, pid), grp in df.groupby(["scenario_id", "policy_id"], sort=True):
        row: dict[str, Any] = {"scenario_id": scn, "policy_id": pid, "n_seeds": int(len(grp))}
        for m in TABLE_METRICS:
            mean, half = _mean_ci(grp[m].astype(float).to_numpy())
            row[m] = {"mean": mean, "ci95_half_width": half}
        summary.append(row)
    comp = json.loads(comparison.to_json(orient="records")) if not comparison.empty else []
    return summary, comp


def _pm(cell: dict[str, float], digits: int = 0, pct: bool = False) -> str:
    mean, half = cell["mean"], cell["ci95_half_width"]
    if pct:
        return f"{100 * mean:.1f}% ± {100 * half:.1f}"
    return f"{mean:,.{digits}f} ± {half:,.{digits}f}"


def _p(x: float) -> str:
    return "p<1e-5" if x < 1e-5 else f"p={x:.3g}"


def _headlines(result: dict[str, Any]) -> list[str]:
    """Deterministic, data-derived caveats that sit above the tables."""
    cfg = result["config"]["benchmark"]
    out: list[str] = []
    for scn in cfg["scenarios"]:
        rows = [r for r in result["summary"] if r["scenario_id"] == scn]
        cheapest = min(rows, key=lambda r: r["total_cost"]["mean"])
        fill = 100 * cheapest["fill_rate"]["mean"]
        best_otd = max(rows, key=lambda r: r["on_time_delivery_rate"]["mean"])
        bad = [r for r in rows if r["constraint_violations"]["mean"] > 0.5]
        line = (
            f"- **{scn}**: lowest mean cost is `{cheapest['policy_id']}` ({cheapest['total_cost']['mean']:,.0f}, "
            f"fill rate {fill:.0f} %)"
        )
        if fill < 50:
            line += " — **cost alone rewards not serving orders** (the unserved-order penalty is cheaper than serving)"
        line += (
            f"; best on-time rate is `{best_otd['policy_id']}` ({100 * best_otd['on_time_delivery_rate']['mean']:.1f} %)"
        )
        if bad:
            line += "; policies with hard-constraint violations: " + ", ".join(
                f"`{r['policy_id']}` ({r['constraint_violations']['mean']:.0f}/run)" for r in bad
            )
        out.append(line + ".")
    return out


def scenario_tables(result: dict[str, Any], scenario_ids: list[str], baseline: str) -> list[str]:
    """Markdown tables, one per scenario: KPIs with CIs and paired uplift vs the baseline."""
    comp = pd.DataFrame(result["comparison"])
    lines: list[str] = []
    for scn in scenario_ids:
        lines += [
            f"## {scn}",
            "",
            "| policy | total cost | on-time rate | fill rate | violations | empty km | "
            "cost reduction vs baseline [95 % CI] (Holm p) | on-time gain vs baseline [95 % CI] (Holm p) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in [r for r in result["summary"] if r["scenario_id"] == scn]:
            pid = row["policy_id"]
            cells = [
                f"`{pid}`",
                _pm(row["total_cost"]),
                _pm(row["on_time_delivery_rate"], pct=True),
                _pm(row["fill_rate"], pct=True),
                _pm(row["constraint_violations"], 1),
                _pm(row["empty_miles_km"]),
            ]
            for metric in ("total_cost", "on_time_delivery_rate"):
                if pid == baseline or comp.empty:
                    cells.append("—")
                    continue
                m = comp[(comp.scenario_id == scn) & (comp.policy_id == pid) & (comp.metric == metric)]
                if m.empty:
                    cells.append("n/a")
                    continue
                r = m.iloc[0]
                base = abs(float(r["baseline_mean"])) or 1.0
                if metric == "on_time_delivery_rate":
                    cells.append(
                        f"{100 * r['uplift_abs']:+.1f} pp [{100 * r['ci_95_low']:+.1f}, {100 * r['ci_95_high']:+.1f}] "
                        f"({_p(float(r['p_value_holm']))})"
                    )
                else:
                    cells.append(
                        f"{100 * r['uplift_abs'] / base:+.1f}% [{100 * r['ci_95_low'] / base:+.1f}, "
                        f"{100 * r['ci_95_high'] / base:+.1f}] ({_p(float(r['p_value_holm']))})"
                    )
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def render_markdown(result: dict[str, Any]) -> str:
    cfg = result["config"]["benchmark"]
    prov = result["provenance"]
    seeds = cfg["seeds"]
    lines = [
        "# Benchmark: nine policies, paired seeds, 95 % confidence intervals",
        "",
        "_Generated by `uv run logisticsbt benchmark` — regenerate rather than edit. "
        "`uv run logisticsbt benchmark --verify` re-runs everything and fails if the hashes below differ._",
        "",
        "## Reproduction record",
        "",
        "| | |",
        "|---|---|",
        f"| config hash | `{result['config_hash']}` |",
        f"| results hash (SHA-256 of all {result['n_runs']} per-run KPI rows) | `{result['results_sha256']}` |",
        f"| seeds | {seeds[0]}…{seeds[-1]} (N = {len(seeds)}) |",
        f"| scenarios | {', '.join(cfg['scenarios'])} |",
        f"| policies | {', '.join(cfg['policies'])} |",
        f"| baseline for uplift | `{cfg['baseline']}` |",
        f"| PPO training | {cfg['ppo_timesteps']} steps on dataset seed {cfg['train_seed']} (not an evaluation seed) |",
        f"| PPO weights SHA-256 | `{prov['ppo_weights_sha256']}` |",
        f"| code | git `{prov['git_commit']}`{' (dirty tree)' if prov['git_dirty'] else ''}, uv.lock `{prov['uv_lock_hash']}`, Python {prov['python']}, numpy {prov['numpy']} |",
        "",
        "## Headlines (computed from the data below)",
        "",
        *_headlines(result),
        "",
        "## How to read this",
        "",
        "- **Each seed generates its own synthetic dataset** (≈330 orders over 3 days), and all policies "
        "see the same dataset and simulator noise for a given seed, so comparisons are paired. "
        "Intervals therefore reflect demand variability *and* simulator noise.",
        "- Cells are `mean ± half-width of a 95 % Student-t interval across seeds`.",
        f"- **The baseline `{cfg['baseline']}` is an assumed rule** (static sweeps at 10:00 and 16:00), not "
        "fitted to any real operator's behaviour. Uplift is relative to that assumption only.",
        "- **All data are synthetic.** Driver Hours-of-Service is enforced against a conservative plan of the "
        "real route (see [validation](../validation.md), J–L, I1, I2). When weather or carrier delay starts "
        "mid-route, as in `storm_tight_sla`, the driver drops pickups that no longer fit the shift and "
        "they go back to the queue, so the 540-minute cap holds there too.",
        "- Uplift: positive = better than baseline. `Holm p` is the Holm-Bonferroni-adjusted paired "
        "t-test p-value, adjusted across all comparisons in the file (policies × scenarios × metrics).",
        "- Not shown: results for any other seeds, real data, or routing providers other than the planar default.",
        "",
    ]
    lines += scenario_tables(result, cfg["scenarios"], cfg["baseline"])
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "benchmark.json"
    md = out_dir / "benchmark.md"
    js.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    md.write_text(render_markdown(result) + "\n", encoding="utf-8")
    return js, md


def verify_against(result: dict[str, Any], committed_json: Path) -> tuple[list[str], list[str]]:
    """Compare a regenerated run with the committed one.

    Returns ``(problems, notes)``. Problems fail verification: config, datasets or any
    deterministic policy differ. Notes are expected cross-platform differences: PPO
    training is float-nondeterministic across CPUs, so when its weights differ the
    ``ppo_agent`` rows (and therefore the all-policy hash) may differ too.
    """
    committed = json.loads(committed_json.read_text(encoding="utf-8"))
    problems: list[str] = []
    notes: list[str] = []
    if committed.get("config_hash") != result.get("config_hash"):
        problems.append(f"config_hash: committed {committed.get('config_hash')} != regenerated {result.get('config_hash')}")
    if committed["provenance"].get("dataset_content_sha256") != result["provenance"]["dataset_content_sha256"]:
        problems.append("dataset content hashes differ")
    weights_same = committed["provenance"].get("ppo_weights_sha256") == result["provenance"]["ppo_weights_sha256"]
    if not weights_same:
        notes.append("PPO weights differ (training is only bit-reproducible on the same CPU, platform and lock file)")
    old = committed.get("results_sha256_by_policy") or {}
    new = result.get("results_sha256_by_policy") or {}
    if not old:
        problems.append("committed benchmark.json has no per-policy hashes; regenerate it")
    for pid in sorted(set(old) | set(new)):
        if old.get(pid) == new.get(pid):
            continue
        msg = f"results for {pid}: committed {old.get(pid)} != regenerated {new.get(pid)}"
        if pid in LEARNED_POLICIES and not weights_same:
            notes.append(msg + " (follows from the PPO weight difference)")
        else:
            problems.append(msg)
    if committed.get("results_sha256") != result.get("results_sha256") and weights_same:
        problems.append(
            f"results_sha256: committed {committed.get('results_sha256')} != regenerated {result.get('results_sha256')}"
        )
    return problems, notes

"""Closed-loop policy improvement with held-out validation.

Each round:
  1. Propose candidate parameter sets around the incumbent (local moves + random exploration).
  2. Score incumbent and candidates on *fresh* training seeds (net cost after recovery).
  3. Try the best candidates on *fresh* held-out seeds; accept only if the paired gain is
     positive, consistent (win fraction), statistically supported, and constraint violations
     do not increase.
  4. Shrink the search step after failed rounds, so the search narrows as it converges.

After the last round the final parameters are compared with the starting point on a separate
test seed set that the search never saw, and are persisted only if they truly beat it.
Fresh seeds per round keep repeated acceptance decisions from overfitting to one seed set.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.config import AppSettings
from app.domain.entities import NetworkDataset, Scenario
from app.evaluation.kpi import compute_kpis
from app.improvement.search_space import (
    SEARCH_SPACES,
    clip_params,
    perturb_params,
    sample_params,
)
from app.improvement.store import TunedEntry, load_tuned, now_iso, save_tuned
from app.policies.registry import _RULE_BUILDERS, build_policy_with_params
from app.simulation.env import ReverseLogisticsEnv

TRAIN_SEED_RANGE = (1000, 2000)
HOLDOUT_SEED_RANGE = (2000, 3000)
OBJECTIVE = "net_cost_after_recovery"


@dataclass
class ImprovementConfig:
    rounds: int = 4
    candidates_per_round: int = 8
    train_seeds: int = 3
    holdout_seeds: int = 4
    initial_step: float = 0.25
    step_shrink: float = 0.6
    explore_fraction: float = 0.25
    max_validations: int = 2
    min_gain_pct: float = 0.1  # of |incumbent net cost|; filters numerical noise
    min_win_fraction: float = 0.6
    max_p_value: float = 0.10
    test_seeds: Sequence[int] = (101, 202, 303, 404, 505)
    rng_seed: int = 7


@dataclass
class ImprovementResult:
    policy_id: str
    default_params: dict[str, float | int]
    start_params: dict[str, float | int]
    final_params: dict[str, float | int]
    history: pd.DataFrame
    default_test_net_cost: float
    start_test_net_cost: float
    final_test_net_cost: float
    gain_vs_default: float
    gain_vs_start: float
    p_value_vs_start: float
    persisted: bool
    reason: str
    entry: TunedEntry | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def default_params(policy_id: str) -> dict[str, float | int]:
    """Constructor defaults of the base policy, limited to tunable parameters."""
    sig = inspect.signature(_RULE_BUILDERS[policy_id].__init__)
    return clip_params(
        policy_id, {s.name: sig.parameters[s.name].default for s in SEARCH_SPACES[policy_id]}
    )


def evaluate_params(
    dataset: NetworkDataset,
    scenarios: Sequence[Scenario],
    policy_id: str,
    params: dict[str, float | int],
    seeds: Sequence[int],
    settings: AppSettings,
) -> pd.DataFrame:
    """Run (scenario x seed) episodes without persisting anything; return per-episode KPIs."""
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for seed in seeds:
            policy = build_policy_with_params(policy_id, params)
            env = ReverseLogisticsEnv(
                dataset=dataset,
                scenario=scenario,
                sim_settings=settings.simulation,
                policy_id=policy_id,
                policy_type=str(policy.policy_type),
                policy_version=policy.policy_version,
                seed=int(seed),
                run_id=f"tune__{policy_id}__{scenario.scenario_id}__{seed}",
            )
            policy.reset(seed=int(seed))
            obs, info = env.reset(seed=int(seed))
            done = False
            while not done:
                obs, _, terminated, truncated, info = env.step(policy.select_action(obs, info))
                done = terminated or truncated
            assert env.simulator is not None
            kpi = compute_kpis(env.simulator, policy_id=policy_id)
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "seed": int(seed),
                    "net_cost": float(getattr(kpi, OBJECTIVE)),
                    "violations": float(kpi.constraint_violations),
                    "on_time": float(kpi.on_time_delivery_rate),
                    "fill": float(kpi.fill_rate),
                }
            )
    return pd.DataFrame(rows)


def _paired_gain(incumbent: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, float]:
    """Positive gain = candidate has lower net cost than incumbent (paired by scenario+seed)."""
    keys = ["scenario_id", "seed"]
    merged = incumbent.merge(candidate, on=keys, suffixes=("_inc", "_cand"))
    diffs = (merged["net_cost_inc"] - merged["net_cost_cand"]).to_numpy(dtype=float)
    n = len(diffs)
    if n > 1 and float(np.std(diffs, ddof=1)) > 1e-9:
        p = float(stats.ttest_rel(merged["net_cost_inc"], merged["net_cost_cand"], alternative="greater").pvalue)
    else:
        p = 0.0 if float(np.mean(diffs)) > 1e-9 else 1.0
    return {
        "gain": float(np.mean(diffs)),
        "win_fraction": float(np.mean(diffs > 1e-9)),
        "p_value": p,
        "violations_delta": float((merged["violations_cand"] - merged["violations_inc"]).mean()),
        "n": float(n),
    }


def _fresh_seeds(rng: np.random.Generator, bounds: tuple[int, int], n: int) -> list[int]:
    return [int(x) for x in rng.choice(np.arange(*bounds), size=n, replace=False)]


def improve_policy(
    dataset: NetworkDataset,
    scenarios: Sequence[Scenario],
    policy_id: str,
    settings: AppSettings,
    config: ImprovementConfig | None = None,
    persist: bool = True,
    warm_start: bool = True,
    progress: Callable[[str], None] | None = None,
) -> ImprovementResult:
    """Run the improvement loop for one base rule policy and (optionally) persist the winner."""
    if policy_id not in SEARCH_SPACES:
        raise ValueError(f"'{policy_id}' is not tunable. Choose from: {', '.join(SEARCH_SPACES)}")
    cfg = config or ImprovementConfig()
    log = progress or (lambda _msg: None)
    rng = np.random.default_rng(cfg.rng_seed)

    defaults = default_params(policy_id)
    stored = load_tuned().get(policy_id) if warm_start else None
    start = clip_params(policy_id, stored.params) if stored else dict(defaults)
    incumbent = dict(start)
    step = cfg.initial_step
    history: list[dict[str, Any]] = []
    accepted_rounds = 0

    for rnd in range(1, cfg.rounds + 1):
        train = _fresh_seeds(rng, TRAIN_SEED_RANGE, cfg.train_seeds)
        holdout = _fresh_seeds(rng, HOLDOUT_SEED_RANGE, cfg.holdout_seeds)

        n_explore = max(1, int(round(cfg.candidates_per_round * cfg.explore_fraction)))
        proposals: list[dict[str, float | int]] = [
            perturb_params(policy_id, incumbent, step, rng)
            for _ in range(cfg.candidates_per_round - n_explore)
        ] + [sample_params(policy_id, rng) for _ in range(n_explore)]
        proposals = [p for p in proposals if p != incumbent]
        # De-duplicate while keeping order.
        seen: set[tuple[Any, ...]] = set()
        unique: list[dict[str, float | int]] = []
        for cand_params in proposals:
            key = tuple(sorted(cand_params.items()))
            if key not in seen:
                seen.add(key)
                unique.append(cand_params)
        proposals = unique

        inc_train = evaluate_params(dataset, scenarios, policy_id, incumbent, train, settings)
        inc_train_cost = float(inc_train["net_cost"].mean())
        scored: list[tuple[float, dict[str, float | int], pd.DataFrame]] = []
        for cand in proposals:
            df = evaluate_params(dataset, scenarios, policy_id, cand, train, settings)
            scored.append((float(df["net_cost"].mean()), cand, df))
        scored.sort(key=lambda t: t[0])

        accepted = False
        reason = "no candidate beat incumbent on training seeds"
        # Log the best attempt even when nothing beats the incumbent (diagnosability).
        best_cand: dict[str, float | int] = scored[0][1] if scored else incumbent
        best_train = scored[0][0] if scored else inc_train_cost
        holdout_stats: dict[str, float] = {}
        beating = [t for t in scored if t[0] < inc_train_cost][: cfg.max_validations]
        if beating:
            inc_hold = evaluate_params(dataset, scenarios, policy_id, incumbent, holdout, settings)
            scale = max(1.0, abs(float(inc_hold["net_cost"].mean())))
            for train_cost, cand, _ in beating:
                cand_hold = evaluate_params(dataset, scenarios, policy_id, cand, holdout, settings)
                holdout_stats = _paired_gain(inc_hold, cand_hold)
                best_cand, best_train = cand, train_cost
                if holdout_stats["gain"] / scale * 100.0 < cfg.min_gain_pct:
                    reason = "holdout gain below minimum"
                elif holdout_stats["win_fraction"] < cfg.min_win_fraction:
                    reason = "holdout gain not consistent across episodes"
                elif holdout_stats["p_value"] > cfg.max_p_value:
                    reason = "holdout gain not statistically supported"
                elif holdout_stats["violations_delta"] > 1e-9:
                    reason = "candidate increases constraint violations"
                else:
                    accepted = True
                    reason = "accepted"
                    break

        history.append(
            {
                "policy_id": policy_id,
                "round": rnd,
                "step": round(step, 4),
                "n_candidates": len(proposals),
                "incumbent": dict(incumbent),
                "candidate": dict(best_cand),
                "train_incumbent_net_cost": round(inc_train_cost, 2),
                "train_candidate_net_cost": round(best_train, 2),
                "holdout_gain": round(holdout_stats.get("gain", float("nan")), 2),
                "holdout_win_fraction": round(holdout_stats.get("win_fraction", float("nan")), 3),
                "holdout_p_value": round(holdout_stats.get("p_value", float("nan")), 4),
                "accepted": accepted,
                "reason": reason,
            }
        )
        log(
            f"[{policy_id}] round {rnd}/{cfg.rounds} step={step:.2f} "
            f"train {inc_train_cost:,.0f} -> {best_train:,.0f} | "
            f"holdout gain {holdout_stats.get('gain', float('nan')):,.0f} | {reason}"
        )
        if accepted:
            incumbent = dict(best_cand)
            accepted_rounds += 1
        else:
            step *= cfg.step_shrink

    # Unbiased final check on test seeds the search never touched.
    test = list(cfg.test_seeds)
    default_test = evaluate_params(dataset, scenarios, policy_id, defaults, test, settings)
    start_test = (
        default_test
        if start == defaults
        else evaluate_params(dataset, scenarios, policy_id, start, test, settings)
    )
    final_test = (
        start_test
        if incumbent == start
        else evaluate_params(dataset, scenarios, policy_id, incumbent, test, settings)
    )
    vs_start = _paired_gain(start_test, final_test)
    vs_default = _paired_gain(default_test, final_test)

    persisted = False
    entry: TunedEntry | None = None
    if accepted_rounds == 0:
        why = "no round was accepted; parameters unchanged"
    elif vs_start["gain"] <= 0:
        why = "accepted rounds did not hold up on test seeds; discarded"
    elif vs_default["gain"] <= 0:
        why = "final parameters do not beat the policy defaults on test seeds; discarded"
    else:
        why = "improved on test seeds"
        entry = TunedEntry(
            base_policy_id=policy_id,
            params=dict(incumbent),
            generation=(stored.generation + 1) if stored else 1,
            default_test_net_cost=round(float(default_test["net_cost"].mean()), 2),
            tuned_test_net_cost=round(float(final_test["net_cost"].mean()), 2),
            test_gain=round(vs_default["gain"], 2),
            test_seeds=test,
            rounds_run=cfg.rounds + (stored.rounds_run if stored else 0),
            accepted_rounds=accepted_rounds + (stored.accepted_rounds if stored else 0),
            updated_at=now_iso(),
            assumptions={
                "overflow_carrier_max_per_day": settings.simulation.overflow_carrier_max_per_day,
                "scenarios": [sc.scenario_id for sc in scenarios],
            },
        )
        if persist:
            entries = load_tuned()
            entries[policy_id] = entry
            save_tuned(entries)
            persisted = True

    # Report what is actually in force: a discarded candidate must not look like a result.
    rejected_gain_vs_start = vs_start["gain"]
    if entry is not None:
        final_params, effective_test = dict(incumbent), final_test
    else:
        final_params, effective_test = dict(start), start_test
        vs_start = _paired_gain(start_test, start_test)
        vs_default = _paired_gain(default_test, start_test)
    log(f"[{policy_id}] final: {why} (gain vs default {vs_default['gain']:,.0f}, vs start {vs_start['gain']:,.0f})")
    return ImprovementResult(
        policy_id=policy_id,
        default_params=defaults,
        start_params=start,
        final_params=final_params,
        history=pd.DataFrame(history),
        default_test_net_cost=float(default_test["net_cost"].mean()),
        start_test_net_cost=float(start_test["net_cost"].mean()),
        final_test_net_cost=float(effective_test["net_cost"].mean()),
        gain_vs_default=vs_default["gain"],
        gain_vs_start=vs_start["gain"],
        p_value_vs_start=vs_start["p_value"],
        persisted=persisted,
        reason=why,
        entry=entry,
        extras={"rejected_candidate_gain_vs_start": rejected_gain_vs_start},
    )

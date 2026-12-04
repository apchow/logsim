"""Strategy leaderboard for multi-policy backtests.

Ranks every policy per scenario on the primary objective (net cost after recovery,
lower is better), then aggregates across scenarios. Δ-vs-baseline and Holm-corrected
p-values come from the paired comparison table so the ranking and the significance
verdicts always use the same objective.
"""

from __future__ import annotations

import pandas as pd

PRIMARY_OBJECTIVE = "net_cost_after_recovery"

LEADERBOARD_COLUMNS = [
    "scenario_id",
    "rank",
    "policy_id",
    "n_seeds",
    "net_cost_mean",
    "net_cost_std",
    "total_cost_mean",
    "recovery_value_mean",
    "on_time_rate_mean",
    "fill_rate_mean",
    "constraint_violations_mean",
    "delta_vs_baseline",
    "delta_ci_95_low",
    "delta_ci_95_high",
    "p_value_holm",
    "verdict",
]

OVERALL_COLUMNS = [
    "rank",
    "policy_id",
    "scenarios",
    "mean_rank",
    "wins",
    "net_cost_mean",
    "on_time_rate_mean",
    "fill_rate_mean",
    "constraint_violations_mean",
]


def _per_scenario_stats(results_df: pd.DataFrame) -> pd.DataFrame:
    grouped = results_df.groupby(["scenario_id", "policy_id"], sort=True)
    stats = grouped.agg(
        n_seeds=("seed", "count"),
        net_cost_mean=(PRIMARY_OBJECTIVE, "mean"),
        net_cost_std=(PRIMARY_OBJECTIVE, lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        total_cost_mean=("total_cost", "mean"),
        recovery_value_mean=("recovery_value", "mean"),
        on_time_rate_mean=("on_time_delivery_rate", "mean"),
        fill_rate_mean=("fill_rate", "mean"),
        constraint_violations_mean=("constraint_violations", "mean"),
    ).reset_index()
    return stats


def build_leaderboard(
    results_df: pd.DataFrame,
    comparison_df: pd.DataFrame | None = None,
    baseline_policy_id: str = "current_replay",
) -> pd.DataFrame:
    """Per-scenario ranking of every policy on the primary objective.

    Rank 1 is the lowest mean net cost within a scenario. Policies that break
    constraints are NOT excluded automatically; the column is shown so the reader
    can judge feasibility.
    """
    if results_df.empty:
        return pd.DataFrame(columns=LEADERBOARD_COLUMNS)

    stats = _per_scenario_stats(results_df)
    stats["rank"] = (
        stats.groupby("scenario_id")["net_cost_mean"]
        .rank(method="min", ascending=True)
        .astype(int)
    )

    if comparison_df is not None and not comparison_df.empty:
        cmp = comparison_df[comparison_df["metric"] == PRIMARY_OBJECTIVE][
            [
                "scenario_id",
                "policy_id",
                "uplift_abs",
                "ci_95_low",
                "ci_95_high",
                "p_value_holm",
                "verdict",
            ]
        ].rename(
            columns={
                "uplift_abs": "delta_vs_baseline",
                "ci_95_low": "delta_ci_95_low",
                "ci_95_high": "delta_ci_95_high",
            }
        )
        stats = stats.merge(cmp, on=["scenario_id", "policy_id"], how="left")
    else:
        stats["delta_vs_baseline"] = float("nan")
        stats["delta_ci_95_low"] = float("nan")
        stats["delta_ci_95_high"] = float("nan")
        stats["p_value_holm"] = float("nan")
        stats["verdict"] = None

    # Baseline row has no delta against itself.
    is_base = stats["policy_id"] == baseline_policy_id
    stats.loc[is_base, ["delta_vs_baseline", "delta_ci_95_low", "delta_ci_95_high"]] = 0.0
    stats.loc[is_base, "verdict"] = "BASELINE"

    stats = stats.sort_values(["scenario_id", "rank", "policy_id"]).reset_index(drop=True)
    return stats[LEADERBOARD_COLUMNS]


def build_overall_leaderboard(leaderboard_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-scenario ranks into one strategy ordering.

    Sorted by mean rank (lower is better), with mean net cost as the tie-breaker.
    `wins` counts scenarios where the policy ranked first.
    """
    if leaderboard_df.empty:
        return pd.DataFrame(columns=OVERALL_COLUMNS)

    agg = (
        leaderboard_df.groupby("policy_id", sort=False)
        .agg(
            scenarios=("scenario_id", "nunique"),
            mean_rank=("rank", "mean"),
            wins=("rank", lambda r: int((r == 1).sum())),
            net_cost_mean=("net_cost_mean", "mean"),
            on_time_rate_mean=("on_time_rate_mean", "mean"),
            fill_rate_mean=("fill_rate_mean", "mean"),
            constraint_violations_mean=("constraint_violations_mean", "mean"),
        )
        .reset_index()
    )
    agg = agg.sort_values(["mean_rank", "net_cost_mean"]).reset_index(drop=True)
    agg["rank"] = range(1, len(agg) + 1)
    agg["mean_rank"] = agg["mean_rank"].round(3)
    return agg[OVERALL_COLUMNS]


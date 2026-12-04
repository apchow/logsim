"""Tests for the multi-strategy leaderboard and its objective (net cost after recovery)."""

from __future__ import annotations

import pandas as pd

from app.evaluation.leaderboard import (
    LEADERBOARD_COLUMNS,
    OVERALL_COLUMNS,
    PRIMARY_OBJECTIVE,
    build_leaderboard,
    build_overall_leaderboard,
)
from app.evaluation.statistics import LOWER_IS_BETTER_METRICS, compare_policies_paired


def _rows() -> pd.DataFrame:
    """Two scenarios, three policies, three seeds.

    `do_nothing` has the LOWEST total_cost (no transport spend) but the HIGHEST
    net cost (700 vs 600 baseline), because it forgoes recovery value. The leaderboard
    must rank on net cost.
    """
    data = []
    for seed in (101, 202, 303):
        for scen in ("s1", "s2"):
            data += [
                dict(scenario_id=scen, policy_id="current_replay", seed=seed,
                     total_cost=1000.0, recovery_value=400.0, net_cost_after_recovery=600.0,
                     on_time_delivery_rate=0.5, fill_rate=0.5, constraint_violations=0.0,
                     resource_utilization=0.5, empty_miles_km=10.0),
                dict(scenario_id=scen, policy_id="fifo_edf", seed=seed,
                     total_cost=1200.0, recovery_value=900.0, net_cost_after_recovery=300.0,
                     on_time_delivery_rate=0.7, fill_rate=0.8, constraint_violations=0.0,
                     resource_utilization=0.6, empty_miles_km=8.0),
                dict(scenario_id=scen, policy_id="do_nothing", seed=seed,
                     total_cost=700.0, recovery_value=0.0, net_cost_after_recovery=700.0,
                     on_time_delivery_rate=0.0, fill_rate=0.0, constraint_violations=0.0,
                     resource_utilization=0.0, empty_miles_km=0.0),
            ]
    return pd.DataFrame(data)


def test_primary_objective_is_lower_is_better() -> None:
    assert PRIMARY_OBJECTIVE in LOWER_IS_BETTER_METRICS


def test_ranking_uses_net_cost_not_total_cost() -> None:
    lb = build_leaderboard(_rows(), comparison_df=None, baseline_policy_id="current_replay")
    assert list(lb.columns) == LEADERBOARD_COLUMNS
    s1 = lb[lb["scenario_id"] == "s1"].set_index("policy_id")
    # Lowest total cost would be do_nothing; lowest net cost is fifo_edf.
    assert s1.loc["fifo_edf", "rank"] == 1
    assert s1.loc["do_nothing", "rank"] == 3
    assert s1.loc["current_replay", "rank"] == 2


def test_baseline_row_is_marked_and_has_zero_delta() -> None:
    lb = build_leaderboard(_rows(), comparison_df=None, baseline_policy_id="current_replay")
    base = lb[lb["policy_id"] == "current_replay"]
    assert (base["verdict"] == "BASELINE").all()
    assert (base["delta_vs_baseline"] == 0.0).all()


def test_delta_and_verdict_come_from_paired_comparison() -> None:
    rows = _rows()
    cmp = compare_policies_paired(rows, baseline_policy_id="current_replay")
    lb = build_leaderboard(rows, cmp, baseline_policy_id="current_replay")
    fifo = lb[(lb["scenario_id"] == "s1") & (lb["policy_id"] == "fifo_edf")].iloc[0]
    # Baseline net 600 vs fifo net 300 -> fifo improves net cost by 300 (lower is better).
    assert fifo["delta_vs_baseline"] == 300.0
    assert fifo["verdict"] in {"IMPROVED_SIGNIFICANT", "IMPROVED_PRACTICAL"}


def test_comparison_defaults_put_net_cost_first() -> None:
    cmp = compare_policies_paired(_rows(), baseline_policy_id="current_replay")
    assert PRIMARY_OBJECTIVE in set(cmp["metric"])
    assert "total_cost" in set(cmp["metric"])


def test_overall_ranking_aggregates_ranks_and_counts_wins() -> None:
    lb = build_leaderboard(_rows(), comparison_df=None, baseline_policy_id="current_replay")
    overall = build_overall_leaderboard(lb)
    assert list(overall.columns) == OVERALL_COLUMNS
    assert overall.iloc[0]["policy_id"] == "fifo_edf"
    assert overall.iloc[0]["rank"] == 1
    assert overall.iloc[0]["wins"] == 2
    assert overall.iloc[0]["scenarios"] == 2
    assert overall.iloc[-1]["policy_id"] == "do_nothing"


def test_empty_inputs_return_empty_frames() -> None:
    empty = pd.DataFrame()
    assert build_leaderboard(empty).empty
    assert list(build_leaderboard(empty).columns) == LEADERBOARD_COLUMNS
    assert build_overall_leaderboard(pd.DataFrame(columns=LEADERBOARD_COLUMNS)).empty

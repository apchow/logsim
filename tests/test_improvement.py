"""Tests for the self-improvement loop, tuned-parameter store, and registry integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.improvement import SEARCH_SPACES, TunedEntry, load_tuned, save_tuned, tunable_policy_ids
from app.improvement.loop import ImprovementConfig, default_params, evaluate_params, improve_policy
from app.improvement.search_space import clip_params, perturb_params, sample_params
from app.improvement.store import TUNED_ENV_VAR
from app.policies.registry import available_policy_ids, build_policy


@pytest.fixture
def tuned_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "tuned.yaml"
    monkeypatch.setenv(TUNED_ENV_VAR, str(path))
    return path


def test_search_space_samples_and_perturbs_within_bounds() -> None:
    rng = np.random.default_rng(0)
    for pid, specs in SEARCH_SPACES.items():
        cur = sample_params(pid, rng)
        for _ in range(50):
            cur = perturb_params(pid, cur, step=0.5, rng=rng)
            for spec in specs:
                assert spec.low <= cur[spec.name] <= spec.high
                if spec.is_int:
                    assert isinstance(cur[spec.name], int)


def test_integer_params_always_move_when_perturbed() -> None:
    spec = SEARCH_SPACES["fixed_batch"][0]
    rng = np.random.default_rng(1)
    assert all(spec.perturb(3, 0.01, rng) != 3 for _ in range(20))


def test_defaults_match_original_policy_behaviour() -> None:
    assert default_params("greedy_cost") == {
        "overflow_slack_minutes": 120.0,
        "defer_slack_minutes": 300.0,
        "defer_cost_threshold": 34.0,
        "fixed_dispatch_penalty": 9.0,
    }
    assert default_params("fifo_edf") == {"overflow_slack_minutes": 90.0}
    assert default_params("nearest_resource") == {"overflow_slack_minutes": 0.0}
    assert default_params("fixed_batch") == {"batch_size": 3, "urgency_minutes": 210.0}
    assert set(tunable_policy_ids()) == set(SEARCH_SPACES)


def test_clip_params_enforces_bounds() -> None:
    out = clip_params("fixed_batch", {"batch_size": 99, "urgency_minutes": -5})
    assert out == {"batch_size": 6, "urgency_minutes": 60.0}


def test_store_round_trip(tuned_path: Path) -> None:
    assert load_tuned() == {}
    entry = TunedEntry(base_policy_id="fifo_edf", params={"overflow_slack_minutes": 200.0}, generation=2)
    save_tuned({"fifo_edf": entry})
    loaded = load_tuned()
    assert loaded["fifo_edf"].params == {"overflow_slack_minutes": 200.0}
    assert loaded["fifo_edf"].generation == 2


def test_tuned_policy_appears_in_registry_and_uses_params(tuned_path: Path) -> None:
    assert not any(p.endswith("_tuned") for p in available_policy_ids())
    with pytest.raises(ValueError, match="No tuned parameters"):
        build_policy("fifo_edf_tuned")

    save_tuned(
        {"fifo_edf": TunedEntry(base_policy_id="fifo_edf", params={"overflow_slack_minutes": 240.0}, generation=3)}
    )
    assert "fifo_edf_tuned" in available_policy_ids()
    pol = build_policy("fifo_edf_tuned")
    assert pol.policy_id == "fifo_edf_tuned"
    assert pol.policy_version == "tuned-gen3"
    assert pol.overflow_slack_minutes == 240.0  # type: ignore[attr-defined]
    # Base policy is untouched by the instance-level override.
    assert build_policy("fifo_edf").policy_id == "fifo_edf"


def test_evaluate_params_is_deterministic(sample_dataset, baseline_scenario, test_settings) -> None:
    kwargs = dict(
        dataset=sample_dataset,
        scenarios=[baseline_scenario],
        policy_id="nearest_resource",
        params={"overflow_slack_minutes": 200.0},
        seeds=[11, 12],
        settings=test_settings,
    )
    a = evaluate_params(**kwargs)
    b = evaluate_params(**kwargs)
    assert a["net_cost"].tolist() == b["net_cost"].tolist()
    assert len(a) == 2


def _fake_evaluator(optimum: float, test_penalty: bool = False, flat: bool = False):
    """Deterministic stand-in for the simulator: net cost is a bowl around `optimum`.

    Seed noise is shared across parameter settings, so paired comparisons are exact.
    `flat` makes parameters irrelevant (pure noise); `test_penalty` makes the "improved"
    setting worse on the unseen test seeds (< 1000), simulating overfitting.
    """

    def fake(dataset, scenarios, policy_id, params, seeds, settings):  # noqa: ANN001, ARG001
        x = float(params["overflow_slack_minutes"])
        rows = []
        for sc in scenarios:
            for seed in seeds:
                noise = ((seed * 2654435761) % 1000) / 100.0
                bowl = 0.0 if flat else (x - optimum) ** 2 / 100.0
                if test_penalty and seed < 1000:
                    bowl = (x - optimum) ** 2 / 100.0 * -1.0 + 5000.0
                rows.append(
                    {"scenario_id": sc.scenario_id, "seed": int(seed), "net_cost": bowl + noise,
                     "violations": 0.0, "on_time": 0.5, "fill": 0.5}
                )
        return pd.DataFrame(rows)

    return fake


def _cfg(**kw):  # type: ignore[no-untyped-def]
    base = dict(rounds=4, candidates_per_round=8, train_seeds=3, holdout_seeds=4, test_seeds=(101, 202, 303))
    base.update(kw)
    return ImprovementConfig(**base)


def test_loop_accepts_real_gain_and_persists(
    monkeypatch: pytest.MonkeyPatch, baseline_scenario, test_settings, tuned_path: Path
) -> None:
    monkeypatch.setattr("app.improvement.loop.evaluate_params", _fake_evaluator(optimum=300.0))
    res = improve_policy(None, [baseline_scenario], "nearest_resource", test_settings, _cfg())  # type: ignore[arg-type]
    assert res.gain_vs_default > 0
    assert res.persisted and tuned_path.exists()
    assert abs(res.final_params["overflow_slack_minutes"] - 300.0) < abs(0.0 - 300.0)
    assert res.history["accepted"].any()
    stored = load_tuned()["nearest_resource"]
    assert stored.generation == 1 and stored.test_gain == pytest.approx(res.gain_vs_default, abs=0.01)


def test_second_generation_warm_starts_and_does_not_regress(
    monkeypatch: pytest.MonkeyPatch, baseline_scenario, test_settings, tuned_path: Path
) -> None:
    monkeypatch.setattr("app.improvement.loop.evaluate_params", _fake_evaluator(optimum=300.0))
    first = improve_policy(None, [baseline_scenario], "nearest_resource", test_settings, _cfg())  # type: ignore[arg-type]
    second = improve_policy(None, [baseline_scenario], "nearest_resource", test_settings, _cfg(rng_seed=99))  # type: ignore[arg-type]
    assert second.start_params == first.final_params
    assert second.final_test_net_cost <= second.start_test_net_cost + 1e-9
    if second.persisted:
        assert load_tuned()["nearest_resource"].generation == 2


def test_loop_rejects_pure_noise(
    monkeypatch: pytest.MonkeyPatch, baseline_scenario, test_settings, tuned_path: Path
) -> None:
    """When parameters do not matter, nothing may be accepted or persisted."""
    monkeypatch.setattr("app.improvement.loop.evaluate_params", _fake_evaluator(optimum=300.0, flat=True))
    res = improve_policy(None, [baseline_scenario], "nearest_resource", test_settings, _cfg())  # type: ignore[arg-type]
    assert not res.history["accepted"].any()
    assert not res.persisted and not tuned_path.exists()
    assert res.final_params == res.default_params


def test_loop_discards_gain_that_fails_on_unseen_test_seeds(
    monkeypatch: pytest.MonkeyPatch, baseline_scenario, test_settings, tuned_path: Path
) -> None:
    monkeypatch.setattr(
        "app.improvement.loop.evaluate_params", _fake_evaluator(optimum=300.0, test_penalty=True)
    )
    res = improve_policy(None, [baseline_scenario], "nearest_resource", test_settings, _cfg())  # type: ignore[arg-type]
    assert res.history["accepted"].any()  # looked good on train/holdout...
    assert not res.persisted  # ...but was discarded by the unseen test seeds
    assert not tuned_path.exists()
    assert "discarded" in res.reason


def test_dry_run_does_not_write_store(
    monkeypatch: pytest.MonkeyPatch, baseline_scenario, test_settings, tuned_path: Path
) -> None:
    monkeypatch.setattr("app.improvement.loop.evaluate_params", _fake_evaluator(optimum=300.0))
    res = improve_policy(None, [baseline_scenario], "nearest_resource", test_settings, _cfg(), persist=False)  # type: ignore[arg-type]
    assert res.gain_vs_default > 0 and not res.persisted
    assert not tuned_path.exists()


def test_unknown_policy_is_rejected(sample_dataset, baseline_scenario, test_settings) -> None:
    with pytest.raises(ValueError, match="not tunable"):
        improve_policy(sample_dataset, [baseline_scenario], "ortools_optimizer", test_settings)

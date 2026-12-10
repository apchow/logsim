"""The benchmark command must be reproducible and must verify itself."""

from __future__ import annotations

from pathlib import Path

from app.experiments.benchmark import (
    BenchmarkConfig,
    render_markdown,
    run_benchmark,
    verify_against,
    write_outputs,
)

CFG = BenchmarkConfig(
    seeds=(11, 12),
    scenarios=("baseline_normal",),
    policies=("do_nothing", "current_replay", "fifo_edf"),
)


def test_same_config_gives_identical_hashes_and_verifies(tmp_path: Path) -> None:
    a = run_benchmark(CFG, tmp_path / "a", progress=False)
    b = run_benchmark(CFG, tmp_path / "b", progress=False)
    assert a["config_hash"] == b["config_hash"]
    assert a["results_sha256"] == b["results_sha256"]
    assert a["n_runs"] == 2 * 1 * 3

    js, md = write_outputs(a, tmp_path / "out")
    assert verify_against(b, js) == ([], [])
    assert a["config_hash"] in md.read_text(encoding="utf-8")


def test_changed_seed_list_changes_both_hashes_and_verify_fails(tmp_path: Path) -> None:
    a = run_benchmark(CFG, tmp_path / "a", progress=False)
    other = BenchmarkConfig(seeds=(11, 13), scenarios=CFG.scenarios, policies=CFG.policies)
    c = run_benchmark(other, tmp_path / "c", progress=False)
    assert a["config_hash"] != c["config_hash"]
    assert a["results_sha256"] != c["results_sha256"]
    js, _ = write_outputs(a, tmp_path / "out")
    problems, _ = verify_against(c, js)
    assert len(problems) >= 2


def test_report_flags_cost_gaming_when_do_nothing_is_cheapest(tmp_path: Path) -> None:
    res = run_benchmark(CFG, tmp_path / "a", progress=False)
    md = render_markdown(res)
    assert "cost alone rewards not serving orders" in md


def test_committed_benchmark_is_self_consistent() -> None:
    import json

    committed = json.loads((Path(__file__).resolve().parents[1] / "docs/results/benchmark.json").read_text())
    policies = committed["config"]["benchmark"]["policies"]
    assert len(policies) == 9
    assert committed["n_runs"] == 9 * 3 * len(committed["config"]["benchmark"]["seeds"])
    page = (Path(__file__).resolve().parents[1] / "docs/results/benchmark.md").read_text()
    assert committed["config_hash"] in page and committed["results_sha256"] in page


def test_verify_tolerates_only_learned_policy_drift_across_platforms(tmp_path: Path) -> None:
    """A PPO weight difference may change ppo_agent rows, but never excuses a deterministic policy."""
    import copy
    import json

    a = run_benchmark(CFG, tmp_path / "a", progress=False)
    committed = copy.deepcopy(a)
    committed["provenance"]["ppo_weights_sha256"] = "weights-from-another-cpu"
    committed["results_sha256_by_policy"]["ppo_agent"] = "other"
    committed["results_sha256"] = "other-total"
    js = tmp_path / "committed.json"
    js.write_text(json.dumps(committed), encoding="utf-8")
    problems, notes = verify_against(a, js)
    assert problems == [] and len(notes) == 2

    committed["results_sha256_by_policy"]["fifo_edf"] = "tampered"
    js.write_text(json.dumps(committed), encoding="utf-8")
    problems, _ = verify_against(a, js)
    assert any("fifo_edf" in p for p in problems)

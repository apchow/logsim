"""Typer CLI entrypoint (`logisticsbt`) for ingestion, validation, simulation, training, backtesting, reporting, exporting, routing, and MCP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import pandas as pd
import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from app.config import RLSettings, load_app_settings
from app.data.ingestion import ingest_orders_file, read_tabular_rows_strict, verify_snapshot
from app.data.normalization import (
    dataset_content_sha256,
    load_dataset_snapshot,
    save_dataset_snapshot,
)
from app.data.synthetic import generate_synthetic_dataset
from app.data.validation import validate_dataset, validate_raw_order_rows
from app.domain.entities import NetworkDataset
from app.domain.enums import LocationType

if TYPE_CHECKING:
    from app.routing.adapters import GeoPoint
from app.evaluation.reporting import (
    export_results_csv,
    export_results_parquet,
    generate_html_report,
    generate_pdf_report,
)
from app.evaluation.statistics import compare_policies_paired, summarize_across_seeds
from app.experiments.registry import ExperimentRegistry
from app.experiments.runner import run_backtest_suite, run_single_episode
from app.experiments.scenarios import load_scenarios
from app.policies.registry import available_policy_ids, build_policy

app = typer.Typer(
    name="logisticsbt",
    help="Logistics Backtester CLI — Discrete-event backtesting for reverse-logistics policies.",
    no_args_is_help=True,
)
console = Console()


def _resolve_dataset(dataset_path: Path | None, seed: int = 42) -> NetworkDataset:
    if dataset_path is not None and dataset_path.exists():
        return load_dataset_snapshot(dataset_path)
    default_syn = Path("data/synthetic/default/dataset_snapshot.json")
    if default_syn.exists():
        return load_dataset_snapshot(default_syn)
    return generate_synthetic_dataset(seed=seed)


@app.command()
def ingest(
    input_path: Annotated[Path | None, typer.Option("--input", "-i", help="CSV/Parquet/JSON orders file")] = None,
    output_dir: Annotated[Path, typer.Option("--output", "-o", help="Snapshot output directory")] = Path("data/synthetic/default"),
    synthetic: Annotated[bool, typer.Option("--synthetic/--historical", help="Generate synthetic dataset")] = False,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for synthetic generation")] = 42,
    orders_per_day: Annotated[int, typer.Option("--orders-per-day", help="Synthetic daily order rate")] = 110,
    dataset_id: Annotated[str | None, typer.Option("--dataset-id", help="Logical dataset identifier")] = None,
) -> None:
    """Ingest CSV/Parquet dataset or generate a reproducible synthetic reverse-logistics snapshot."""
    if synthetic or input_path is None:
        ds = generate_synthetic_dataset(
            seed=seed,
            orders_per_day=orders_per_day,
            dataset_id=dataset_id or "synthetic_reverse_v1",
        )
        out = save_dataset_snapshot(ds, output_dir)
        console.print(
            f"[green]Generated synthetic dataset[/green] id={ds.dataset_id} snapshot={ds.snapshot_id} "
            f"orders={len(ds.orders)} is_synthetic={ds.is_synthetic} -> {out}"
        )
        return

    ds, out = ingest_orders_file(
        input_path=input_path,
        output_dir=output_dir,
        dataset_id=dataset_id,
        is_synthetic=None,
    )
    console.print(
        f"[green]Ingested dataset[/green] id={ds.dataset_id} snapshot={ds.snapshot_id} "
        f"orders={len(ds.orders)} is_synthetic={ds.is_synthetic} -> {out}"
    )


@app.command(name="synthetic")
def synthetic_cmd(
    output_dir: Annotated[Path, typer.Option("--output", "-o", help="Output directory")] = Path("data/synthetic/default"),
    seed: Annotated[int, typer.Option("--seed", min=0, help="Mandatory random seed")] = 42,
    orders_per_day: Annotated[int, typer.Option("--orders-per-day", min=10, help="Synthetic daily order rate")] = 110,
    horizon_minutes: Annotated[float, typer.Option("--horizon-minutes", help="Horizon in minutes")] = 4320.0,
) -> None:
    """Generate an explicitly marked synthetic reverse-logistics dataset bundle."""
    ds = generate_synthetic_dataset(
        seed=seed,
        horizon_minutes=horizon_minutes,
        orders_per_day=orders_per_day,
    )
    out = save_dataset_snapshot(ds, output_dir)
    console.print(
        f"[green]Synthetic bundle[/green] id={ds.dataset_id} snapshot={ds.snapshot_id} "
        f"orders={len(ds.orders)} seed={seed} -> {out}"
    )


@app.command()
def validate(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", help="Path to snapshot dir, JSON, or CSV/Parquet file")] = Path("data/synthetic/default"),
) -> None:
    """Validate dataset schema, snapshot SHA-256 manifest, or raw CSV/Parquet rows."""
    if dataset.is_dir() and (dataset / "manifest.json").exists():
        manifest = verify_snapshot(dataset)
        console.print_json(manifest.model_dump_json())
        return
    if dataset.is_file() and dataset.suffix.lower() in {".csv", ".parquet", ".pq"}:
        df = read_tabular_rows_strict(dataset)
        rows = validate_raw_order_rows(df.to_dict(orient="records"))
        console.print(f"[green]Valid order rows:[/green] {len(rows)} rows in {dataset}")
        return
    ds = load_dataset_snapshot(dataset)
    report = validate_dataset(ds)
    console.print_json(report.model_dump_json())
    if not report.valid:
        raise typer.Exit(code=1)


EXPECTED_HASHES_PATH = Path("data/expected_hashes.json")


def _data_key(seed: int, orders_per_day: int, horizon_minutes: float) -> str:
    return f"synthetic_reverse_v1|seed={seed}|orders_per_day={orders_per_day}|horizon={horizon_minutes:g}"


@app.command(name="verify-data")
def verify_data(
    seed: Annotated[int, typer.Option("--seed", min=0)] = 42,
    orders_per_day: Annotated[int, typer.Option("--orders-per-day", min=10)] = 110,
    horizon_minutes: Annotated[float, typer.Option("--horizon-minutes")] = 4320.0,
    dataset: Annotated[
        Path | None, typer.Option("--dataset", "-d", help="Also check this on-disk snapshot matches")
    ] = None,
    expected: Annotated[Path, typer.Option("--expected", help="Committed hash file")] = EXPECTED_HASHES_PATH,
    update: Annotated[bool, typer.Option("--update", help="Record the regenerated hash (maintainers only)")] = False,
) -> None:
    """Regenerate the synthetic dataset from its seed and confirm it matches the committed SHA-256."""
    ds = generate_synthetic_dataset(seed=seed, orders_per_day=orders_per_day, horizon_minutes=horizon_minutes)
    digest = dataset_content_sha256(ds)
    key = _data_key(seed, orders_per_day, horizon_minutes)
    table: dict[str, str] = json.loads(expected.read_text("utf-8")) if expected.exists() else {}

    if update:
        table[key] = digest
        expected.parent.mkdir(parents=True, exist_ok=True)
        expected.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        console.print(f"[yellow]Recorded[/yellow] {key} -> {digest}")
        return

    ok = True
    if key not in table:
        console.print(f"[red]No committed hash for[/red] {key} in {expected}")
        ok = False
    elif table[key] != digest:
        console.print(f"[red]MISMATCH[/red] {key}\n  committed:   {table[key]}\n  regenerated: {digest}")
        ok = False
    else:
        console.print(f"[green]OK[/green] {key} sha256={digest}")

    if dataset is not None:
        on_disk = dataset_content_sha256(load_dataset_snapshot(dataset))
        if on_disk != digest:
            console.print(f"[red]On-disk snapshot differs[/red] {dataset}: {on_disk} != {digest}")
            ok = False
        else:
            console.print(f"[green]On-disk snapshot matches[/green] {dataset}")
    if not ok:
        raise typer.Exit(code=1)


@app.command()
def simulate(
    policy: Annotated[str, typer.Option("--policy", "-p", help="Policy ID")] = "ortools_optimizer",
    scenario: Annotated[str, typer.Option("--scenario", "-s", help="Scenario ID")] = "baseline_normal",
    seed: Annotated[int, typer.Option("--seed", help="Random seed")] = 101,
    dataset: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
    experiment: Annotated[str, typer.Option("--experiment", "-e", help="Experiment name")] = "cli_simulate",
    routing_provider: Annotated[
        str | None, typer.Option("--routing-provider", help="Optional routing provider: osrm, graphhopper, planar")
    ] = None,
) -> None:
    """Run a single discrete-event simulation episode and record to the registry."""
    settings = load_app_settings()
    scenarios = load_scenarios()
    if scenario not in scenarios:
        console.print(f"[red]Unknown scenario:[/red] {scenario}")
        raise typer.Exit(code=1)

    ds = _resolve_dataset(dataset, seed=seed)
    pol = build_policy(policy, ppo_model_path=settings.rl.model_output_path)
    reg = ExperimentRegistry(settings.duckdb_path)
    run = run_single_episode(
        dataset=ds,
        scenario=scenarios[scenario],
        policy=pol,
        seed=seed,
        settings=settings,
        experiment_name=experiment,
        registry=reg,
        routing_provider=routing_provider,
    )
    m = run.metrics
    table = Table(title=f"Simulation Result: {policy} | {scenario} | seed={seed}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k in [
        "total_orders",
        "completed_orders",
        "on_time_delivery_rate",
        "fill_rate",
        "total_cost",
        "cost_per_order",
        "net_cost_after_recovery",
        "resource_utilization",
        "empty_miles_km",
        "carbon_kg_co2",
        "constraint_violations",
    ]:
        table.add_row(k, str(getattr(m, k)))
    console.print(table)
    console.print(f"Run ID: {run.run_id} | Events: {run.artifact_paths['events_parquet']}")


@app.command()
def train(
    timesteps: Annotated[int, typer.Option("--timesteps", "-t", help="Total PPO training timesteps")] = 15000,
    seed: Annotated[int, typer.Option("--seed", help="Training seed")] = 42,
    dataset: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Model zip output path")] = None,
) -> None:
    """Train a Stable-Baselines3 PPO policy across reverse-logistics scenarios."""
    from app.policies.rl.ppo_trainer import train_ppo_policy

    settings = load_app_settings()
    scenarios_map = load_scenarios()
    train_scenarios = [
        scenarios_map[k]
        for k in ["baseline_normal", "peak_surge_breakdown", "storm_tight_sla"]
        if k in scenarios_map
    ] or list(scenarios_map.values())
    ds = _resolve_dataset(dataset, seed=seed)
    rl_cfg: RLSettings = settings.rl.model_copy(update={"total_timesteps": timesteps})
    res = train_ppo_policy(
        dataset=ds,
        scenarios=train_scenarios,
        rl_settings=rl_cfg,
        sim_settings=settings.simulation,
        seed=seed,
        output_path=output or settings.rl.model_output_path,
    )
    console.print(f"[green]Trained PPO agent:[/green] {res}")


def _with_overflow_cap(settings: Any, cap: int | None) -> Any:
    """Return settings with the overflow-carrier daily capacity overridden (None keeps config)."""
    if cap is None:
        return settings
    sim = settings.simulation.model_copy(update={"overflow_carrier_max_per_day": cap})
    return settings.model_copy(update={"simulation": sim})


def _print_leaderboard(leaderboard: Any, overall: Any, baseline: str) -> None:
    """Render per-scenario and overall strategy rankings (objective: net cost after recovery).

    Full detail (std, violations, CIs) is in leaderboard.csv; this view is the at-a-glance ranking.
    `*` on Δ marks a Holm-corrected p < 0.05. Verdicts are in leaderboard.csv.
    """
    console.print(
        "[dim]Objective: net cost after recovery (lower is better). "
        "total_cost excludes recovered value and is not used for ranking. "
        "Δ = improvement vs baseline, + is better (* = Holm p < 0.05).[/dim]"
    )
    for scenario_id, grp in leaderboard.groupby("scenario_id", sort=True):
        table = Table(title=f"{scenario_id} (baseline: {baseline})", box=box.SIMPLE_HEAD)
        for header, justify, min_w in [
            ("#", "right", 1),
            ("Policy", "left", 14),
            ("Net cost", "right", 9),
            ("On-time", "right", 7),
            ("Fill", "right", 6),
            ("Δ vs base", "right", 10),
            ("p (Holm)", "right", 8),
        ]:
            table.add_column(header, justify=justify, min_width=min_w, no_wrap=True)  # type: ignore[arg-type]
        for _, r in grp.iterrows():
            sig = bool(not pd.isna(r["p_value_holm"]) and r["p_value_holm"] < 0.05)
            table.add_row(
                str(int(r["rank"])),
                str(r["policy_id"]),
                f"{r['net_cost_mean']:,.0f}",
                f"{r['on_time_rate_mean']:.1%}",
                f"{r['fill_rate_mean']:.1%}",
                ""
                if pd.isna(r["delta_vs_baseline"])
                else f"{r['delta_vs_baseline']:+,.0f}{'*' if sig and r['policy_id'] != baseline else ''}",
                "" if pd.isna(r["p_value_holm"]) else f"{r['p_value_holm']:.3f}",
            )
        console.print(table)

    if not overall.empty:
        table = Table(title="Overall ranking (mean rank across scenarios)", box=box.SIMPLE_HEAD)
        for header, justify in [
            ("#", "right"),
            ("Policy", "left"),
            ("Mean rank", "right"),
            ("Wins", "right"),
            ("Net cost", "right"),
            ("On-time", "right"),
            ("Fill", "right"),
        ]:
            table.add_column(header, justify=justify, no_wrap=True)  # type: ignore[arg-type]
        for _, r in overall.iterrows():
            table.add_row(
                str(int(r["rank"])),
                str(r["policy_id"]),
                f"{r['mean_rank']:.2f}",
                f"{int(r['wins'])}/{int(r['scenarios'])}",
                f"{r['net_cost_mean']:,.0f}",
                f"{r['on_time_rate_mean']:.1%}",
                f"{r['fill_rate_mean']:.1%}",
            )
        console.print(table)


@app.command()
def backtest(
    policies: Annotated[
        str,
        typer.Option("--policies", "-p", help="Comma-separated policy IDs"),
    ] = "current_replay,fifo_edf,nearest_resource,fixed_batch,greedy_cost,ortools_optimizer,ppo_agent",
    scenarios: Annotated[
        str,
        typer.Option("--scenarios", "-s", help="Comma-separated scenario IDs"),
    ] = "baseline_normal,peak_surge_breakdown,storm_tight_sla",
    seeds: Annotated[
        str,
        typer.Option("--seeds", help="Comma-separated integer seeds (min 5 recommended)"),
    ] = "101,202,303,404,505",
    experiment: Annotated[str, typer.Option("--experiment", "-e", help="Experiment name")] = "reverse_mvp_backtest",
    baseline: Annotated[str, typer.Option("--baseline", "-b", help="Baseline policy ID for uplift")] = "current_replay",
    dataset: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
    auto_train_ppo: Annotated[bool, typer.Option("--auto-train-ppo/--no-auto-train-ppo", help="Train PPO automatically if model file missing")] = True,
    ppo_timesteps: Annotated[int, typer.Option("--ppo-timesteps", help="Timesteps if auto-training PPO")] = 12000,
    routing_provider: Annotated[
        str | None, typer.Option("--routing-provider", help="Optional routing provider: osrm, graphhopper, planar")
    ] = None,
    overflow_cap: Annotated[
        int | None,
        typer.Option("--overflow-cap-per-day", min=0, help="Max 3PL overflow pickups per day (default: unlimited)"),
    ] = None,
) -> None:
    """Run paired multi-seed backtest across policies and scenarios, then generate reports."""
    settings = _with_overflow_cap(load_app_settings(), overflow_cap)
    scenarios_map = load_scenarios()
    policy_list = [p.strip() for p in policies.split(",") if p.strip()]
    scenario_list = [s.strip() for s in scenarios.split(",") if s.strip()]
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]

    unknown_pol = [p for p in policy_list if p not in available_policy_ids()]
    if unknown_pol:
        console.print(f"[red]Unknown policies:[/red] {unknown_pol}")
        raise typer.Exit(code=1)
    unknown_scn = [s for s in scenario_list if s not in scenarios_map]
    if unknown_scn:
        console.print(f"[red]Unknown scenarios:[/red] {unknown_scn}")
        raise typer.Exit(code=1)

    ds = _resolve_dataset(dataset, seed=42)
    selected_scenarios = [scenarios_map[s] for s in scenario_list]

    ppo_path = Path(settings.rl.model_output_path)
    if "ppo_agent" in policy_list and not ppo_path.exists():
        if auto_train_ppo:
            from app.policies.rl.ppo_trainer import train_ppo_policy

            console.print("[yellow]PPO checkpoint missing — training compact MlpPolicy PPO...[/yellow]")
            rl_cfg = settings.rl.model_copy(update={"total_timesteps": ppo_timesteps})
            train_ppo_policy(
                dataset=ds,
                scenarios=selected_scenarios,
                rl_settings=rl_cfg,
                sim_settings=settings.simulation,
                seed=42,
                output_path=ppo_path,
            )
        else:
            console.print(f"[red]PPO model missing at {ppo_path}. Run `logisticsbt train` first.[/red]")
            raise typer.Exit(code=1)

    out = run_backtest_suite(
        dataset=ds,
        scenarios=selected_scenarios,
        policy_ids=policy_list,
        seeds=seed_list,
        settings=settings,
        experiment_name=experiment,
        baseline_policy_id=baseline,
        routing_provider=routing_provider,
    )
    console.print(
        f"[green]Completed {len(out['runs'])} runs[/green] for experiment '{experiment}'."
    )
    _print_leaderboard(out["leaderboard_df"], out["overall_df"], baseline)
    console.print(f"Leaderboard: {out['leaderboard_csv_path']}")
    console.print(f"CSV:     {out['csv_path']}")
    console.print(f"Parquet: {out['parquet_path']}")
    console.print(f"HTML:    {out['html_path']}")
    console.print(f"PDF:     {out['pdf_path']}")


@app.command()
def improve(
    policies: Annotated[
        str, typer.Option("--policies", "-p", help="Comma-separated tunable policy IDs, or 'all'")
    ] = "all",
    scenarios: Annotated[
        str, typer.Option("--scenarios", "-s", help="Comma-separated scenario IDs to tune on")
    ] = "baseline_normal,peak_surge_breakdown,storm_tight_sla",
    generations: Annotated[int, typer.Option("--generations", "-g", min=1, help="Repeat the loop; each generation warm-starts from the saved winner")] = 1,
    rounds: Annotated[int, typer.Option("--rounds", "-r", min=1, help="Propose/validate rounds per generation")] = 4,
    candidates: Annotated[int, typer.Option("--candidates", "-c", min=2, help="Candidates per round")] = 8,
    test_seeds: Annotated[str, typer.Option("--test-seeds", help="Comma-separated seeds for the final, unseen test")] = "101,202,303,404,505",
    seed: Annotated[int, typer.Option("--seed", help="Search RNG seed")] = 7,
    dataset: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
    persist: Annotated[bool, typer.Option("--persist/--dry-run", help="Save accepted parameters to the tuned store")] = True,
    overflow_cap: Annotated[
        int | None,
        typer.Option("--overflow-cap-per-day", min=0, help="Max 3PL overflow pickups per day (default: unlimited)"),
    ] = None,
) -> None:
    """Self-improvement loop: tune policy parameters, validate on held-out seeds, save winners.

    Saved winners become `<policy>_tuned` strategies in every later `backtest`.
    """
    from app.improvement import improve_policy, tunable_policy_ids
    from app.improvement.loop import ImprovementConfig

    settings = _with_overflow_cap(load_app_settings(), overflow_cap)
    scenarios_map = load_scenarios()
    scenario_list = [s.strip() for s in scenarios.split(",") if s.strip()]
    unknown_scn = [s for s in scenario_list if s not in scenarios_map]
    if unknown_scn:
        console.print(f"[red]Unknown scenarios:[/red] {unknown_scn}")
        raise typer.Exit(code=1)
    tunable = tunable_policy_ids()
    policy_list = tunable if policies.strip() == "all" else [p.strip() for p in policies.split(",") if p.strip()]
    bad = [p for p in policy_list if p not in tunable]
    if bad:
        console.print(f"[red]Not tunable:[/red] {bad}. Choose from {tunable}")
        raise typer.Exit(code=1)

    ds = _resolve_dataset(dataset, seed=42)
    selected = [scenarios_map[s] for s in scenario_list]
    seeds_for_test = tuple(int(x) for x in test_seeds.split(",") if x.strip())
    rows: list[dict[str, Any]] = []
    history_frames: list[pd.DataFrame] = []

    for gen in range(1, generations + 1):
        console.print(f"[bold]Generation {gen}/{generations}[/bold]")
        for pid in policy_list:
            cfg = ImprovementConfig(
                rounds=rounds,
                candidates_per_round=candidates,
                test_seeds=seeds_for_test,
                rng_seed=seed + 1000 * gen,
            )
            res = improve_policy(
                ds, selected, pid, settings, cfg, persist=persist,
                progress=lambda m: console.print(escape(m)),
            )
            hist = res.history.copy()
            hist["generation"] = gen
            history_frames.append(hist)
            rows.append(
                {
                    "generation": gen,
                    "policy": pid,
                    "default": res.default_test_net_cost,
                    "tuned": res.final_test_net_cost,
                    "gain": res.gain_vs_default,
                    "saved": res.persisted,
                    "params": res.final_params,
                }
            )

    table = Table(title="Self-improvement results (net cost on unseen test seeds, lower is better)", box=box.SIMPLE_HEAD)
    for header, justify in [("Gen", "right"), ("Policy", "left"), ("Default", "right"), ("Tuned", "right"), ("Gain", "right"), ("Saved", "left"), ("Params", "left")]:
        table.add_column(header, justify=justify)  # type: ignore[arg-type]
    for r in rows:
        table.add_row(
            str(r["generation"]),
            r["policy"],
            f"{r['default']:,.0f}",
            f"{r['tuned']:,.0f}",
            f"{r['gain']:+,.0f}",
            "yes" if r["saved"] else "no",
            ", ".join(f"{k}={v}" for k, v in r["params"].items()),
        )
    console.print(table)
    out_dir = settings.artifacts_dir / "improvement"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(history_frames, ignore_index=True).to_csv(out_dir / "history.csv", index=False)
    console.print(f"History: {out_dir / 'history.csv'}")
    if persist:
        from app.improvement import tuned_store_path

        console.print(
            f"Tuned store: {tuned_store_path()} — rerun `logisticsbt backtest -p ...,<policy>_tuned` to compare."
        )


@app.command()
def benchmark(
    n_seeds: Annotated[int, typer.Option("--n-seeds", min=2, help="Number of evaluation seeds")] = 20,
    first_seed: Annotated[int, typer.Option("--first-seed")] = 1001,
    ppo_timesteps: Annotated[int, typer.Option("--ppo-timesteps")] = 15000,
    out: Annotated[Path, typer.Option("--out", help="Output directory for benchmark.md / benchmark.json")] = Path("docs/results"),
    work_dir: Annotated[Path, typer.Option("--work-dir", help="Scratch dir for events/models")] = Path("artifacts/benchmark"),
    verify: Annotated[bool, typer.Option("--verify", help="Regenerate and compare hashes with the committed benchmark.json")] = False,
    render_only: Annotated[bool, typer.Option("--render-only", help="Re-render benchmark.md from the committed benchmark.json (no simulation)")] = False,
) -> None:
    """Run ALL registered policies x scenarios x seeds with CIs; one command regenerates the published table."""
    import dataclasses
    import shutil

    from app.experiments.benchmark import (
        BenchmarkConfig,
        run_benchmark,
        verify_against,
        write_outputs,
    )

    if render_only:
        from app.experiments.benchmark import render_markdown

        committed = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
        (out / "benchmark.md").write_text(render_markdown(committed) + "\n", encoding="utf-8")
        console.print(f"[green]Re-rendered[/green] {out / 'benchmark.md'}")
        return

    cfg = dataclasses.replace(
        BenchmarkConfig.default(n_seeds=n_seeds, first_seed=first_seed), ppo_timesteps=ppo_timesteps
    )
    if work_dir.exists():
        shutil.rmtree(work_dir)
    console.print(
        f"Running {len(cfg.policies)} policies x {len(cfg.scenarios)} scenarios x {len(cfg.seeds)} seeds ..."
    )
    result = run_benchmark(cfg, work_dir)
    console.print(f"config_hash={result['config_hash']} results_sha256={result['results_sha256']}")
    if verify:
        problems, notes = verify_against(result, out / "benchmark.json")
        for note in notes:
            console.print(f"[yellow]NOTE[/yellow] {note}")
        if problems:
            for prob in problems:
                console.print(f"[red]MISMATCH[/red] {prob}")
            write_outputs(result, work_dir / "regenerated")
            console.print(f"Regenerated output kept in {work_dir / 'regenerated'} for diffing.")
            raise typer.Exit(code=1)
        if notes:
            console.print(
                "[green]Reproduced: config, datasets and every deterministic policy match exactly; "
                "only the learned policy differs (see notes).[/green]"
            )
        else:
            console.print("[green]Reproduced: config and per-run results hashes match the committed benchmark.[/green]")
        return
    js, md = write_outputs(result, out)
    console.print(f"[green]Wrote[/green] {md} and {js}")


@app.command()
def evaluate(
    bundle: Annotated[Path, typer.Option("--bundle", help="Folder with your locations/vehicles/skus/orders tables (CSV or Parquet)")],
    out: Annotated[Path, typer.Option("--out", help="Where to write pilot_report.md / pilot_report.json")] = Path("artifacts/pilot"),
    n_seeds: Annotated[int, typer.Option("--n-seeds", min=2, help="Simulator seeds per policy and scenario")] = 10,
    first_seed: Annotated[int, typer.Option("--first-seed")] = 1,
    scenarios: Annotated[str, typer.Option("--scenarios", help="Comma-separated stock scenarios")] = "baseline_normal,peak_surge_breakdown,storm_tight_sla",
    policies: Annotated[str | None, typer.Option("--policies", help="Comma-separated policy ids (default: all except ppo_agent)")] = None,
    horizon_minutes: Annotated[float | None, typer.Option("--horizon-minutes", help="Default: last promise + 12 h, whole days")] = None,
    work_dir: Annotated[Path, typer.Option("--work-dir")] = Path("artifacts/evaluate-work"),
    verify: Annotated[bool, typer.Option("--verify", help="Re-run and compare with the pilot_report.json in --out")] = False,
    annual_orders: Annotated[int | None, typer.Option("--annual-orders", min=1, help="Your yearly return volume; adds a projected annual impact section")] = None,
    currency: Annotated[str, typer.Option("--currency", help="Label for money, e.g. USD")] = "cost units",
    currency_per_cost_unit: Annotated[float, typer.Option("--currency-per-cost-unit", help="Money per simulated cost unit")] = 1.0,
    value_per_on_time_order: Annotated[float | None, typer.Option("--value-per-on-time-order", help="What one more on-time return is worth to you, beyond the simulated late penalties")] = None,
) -> None:
    """Evaluate every dispatch policy on YOUR network and orders; writes a pilot report with 95 % CIs."""
    import shutil

    from app.data.bundle import BundleError, load_bundle
    from app.experiments.evaluate import (
        DEFAULT_EVAL_POLICIES,
        HISTORY_REPLAY,
        Economics,
        EvaluateConfig,
        impact_projection,
        run_evaluation,
        verify_pilot,
        write_pilot_outputs,
    )

    econ = None
    if annual_orders is not None:
        try:
            econ = Economics(annual_orders, currency.strip() or "cost units", currency_per_cost_unit, value_per_on_time_order)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2) from exc
    elif value_per_on_time_order is not None or currency_per_cost_unit != 1.0:
        console.print("[red]--currency-per-cost-unit and --value-per-on-time-order need --annual-orders[/red]")
        raise typer.Exit(code=2)
    try:
        dataset, report = load_bundle(bundle)
    except BundleError as exc:
        console.print(f"[red]Bundle rejected:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print(
        f"Loaded {bundle}: " + ", ".join(f"{v} {k}" for k, v in report.counts.items())
        + (" [yellow](synthetic example)[/yellow]" if report.synthetic else "")
    )
    for d in report.defaults:
        console.print(f"[yellow]default[/yellow] {d}")
    chosen = tuple(p.strip() for p in policies.split(",")) if policies else DEFAULT_EVAL_POLICIES
    if report.dispatch_log and not policies:
        chosen = (HISTORY_REPLAY, *chosen)
    baseline = HISTORY_REPLAY if HISTORY_REPLAY in chosen else "current_replay"
    if report.dispatch_log:
        console.print(
            f"Dispatch log: {len(report.dispatch_log)} recorded decisions; baseline is {baseline}"
        )
    cfg = EvaluateConfig(
        seeds=tuple(range(first_seed, first_seed + n_seeds)),
        scenarios=tuple(s.strip() for s in scenarios.split(",") if s.strip()),
        policies=chosen,
        baseline=baseline,
        horizon_minutes=horizon_minutes,
    )
    if work_dir.exists():
        shutil.rmtree(work_dir)
    console.print(f"Running {len(cfg.policies)} policies x {len(cfg.scenarios)} scenarios x {len(cfg.seeds)} seeds ...")
    try:
        result = run_evaluation(dataset, report, cfg, work_dir)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    if econ is not None:
        result["impact"] = impact_projection(result, econ)
    if verify:
        problems = verify_pilot(result, out / "pilot_report.json")
        for prob in problems:
            console.print(f"[red]MISMATCH[/red] {prob}")
        if problems:
            raise typer.Exit(code=1)
        console.print("[green]Reproduced: pilot report hashes match.[/green]")
        return
    js, md = write_pilot_outputs(result, out)
    console.print(f"[green]Wrote[/green] {md} and {js}")


@app.command(name="calibrate-lade")
def calibrate_lade(
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Where the pinned LaDe-P parquet is kept (downloaded here if missing)")] = Path("data/raw/lade_p"),
    raw: Annotated[Path | None, typer.Option("--raw", help="Use this LaDe-P file instead of downloading (parquet, or CSV with the same columns)")] = None,
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Folder for lade_jilin.md and lade_jilin.json")] = Path("docs/calibration"),
    seeds: Annotated[str, typer.Option("--seeds", help="Comma-separated simulation seeds")] = "101,202,303,404,505",
    check: Annotated[bool, typer.Option("--check", help="Regenerate and fail if the committed page or JSON differs")] = False,
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="Scratch folder for the bundle and runs (default: a temporary folder)")] = None,
) -> None:
    """Calibrate logsim on LaDe-P (Jilin pickups): fit, replay the real dispatches, write the comparison page."""
    import tempfile

    from app.calibration import lade

    try:
        src = raw if raw is not None else lade.fetch(data_dir)
        if raw is None:
            console.print(f"LaDe-P file {src} matches the pinned SHA-256 {lade.DATASET_SHA256[:12]}...")
        seed_list = tuple(int(x) for x in seeds.split(",") if x.strip())
        with tempfile.TemporaryDirectory() as tmp:
            res = lade.run_calibration(src, work_dir or Path(tmp), seeds=seed_list)
    except lade.LadeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    page, js = lade.render_page(res), lade.results_json(res)
    md_path, js_path = out_dir / "lade_jilin.md", out_dir / "lade_jilin.json"
    fid = res["fidelity"]
    summary = (
        f"replayed {100 * fid['replayed_on_time_share']:.1f} % of {fid['logged']} logged dispatches within one "
        f"decision interval ({'meets' if fid['meets_bar'] else 'below'} the {100 * fid['bar']:.0f} % bar)"
    )
    if check:
        stale = [p for p, text in ((md_path, page), (js_path, js)) if not p.exists() or p.read_text(encoding="utf-8") != text]
        if stale:
            console.print(f"[red]Out of date: {', '.join(str(p) for p in stale)}. Run `logisticsbt calibrate-lade`.[/red]")
            raise typer.Exit(code=1)
        console.print(f"[green]Calibration page is up to date[/green]: {summary}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path.write_text(page, encoding="utf-8")
    js_path.write_text(js, encoding="utf-8")
    console.print(f"[green]Wrote {md_path} and {js_path}[/green]: {summary}")


@app.command(name="cod-pack")
def cod_pack(
    out: Annotated[Path, typer.Option("--out", help="Folder to write the bundle to (with --scenario all: one sub-folder per scenario)")] = Path("artifacts/india_cod_rto"),
    scenario: Annotated[str, typer.Option("--scenario", help="normal, festive_surge, high_rto or all")] = "all",
    seed: Annotated[int, typer.Option("--seed", min=0, help="Generator seed; the same seed writes identical files")] = 7,
) -> None:
    """Write the Indian COD and returns pack: synthetic RTO and reverse-pickup bundles in INR (all rates assumed)."""
    from app.packs.india_cod import SCENARIOS, write_all, write_bundle

    if scenario == "all":
        stats = write_all(out, seed)
    elif scenario in SCENARIOS:
        stats = {scenario: write_bundle(out, scenario, seed)}
    else:
        console.print(f"[red]Unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)} or all[/red]")
        raise typer.Exit(code=2)
    for name, st in stats.items():
        where = out / name if scenario == "all" else out
        console.print(
            f"[green]{name}[/green] -> {where}: {st['returns_in_bundle']} returns "
            f"({st['rto_orders']} RTO, {st['rvp_orders']} reverse pickups), "
            f"COD share {100 * st['cod_share']:.1f} %, RTO rate {100 * st['rto_rate_of_forward_shipments']:.1f} % "
            "of forward shipments [yellow](synthetic, assumed rates)[/yellow]"
        )


@app.command()
def report(
    experiment: Annotated[str, typer.Option("--experiment", "-e", help="Experiment name")] = "reverse_mvp_backtest",
    baseline: Annotated[str, typer.Option("--baseline", "-b", help="Baseline policy ID")] = "current_replay",
) -> None:
    """Generate HTML and PDF comparison reports from DuckDB registry results."""
    settings = load_app_settings()
    reg = ExperimentRegistry(settings.duckdb_path)
    df = reg.get_kpi_dataframe(experiment_name=experiment)
    if df.empty:
        console.print(f"[red]No runs found for experiment '{experiment}'.[/red]")
        raise typer.Exit(code=1)

    summary_df = summarize_across_seeds(df)
    comp_df = compare_policies_paired(df, baseline_policy_id=baseline)
    rep_dir = settings.artifacts_dir / "reports" / experiment
    html_p = generate_html_report(df, summary_df, comp_df, rep_dir / "report.html", baseline)
    pdf_p = generate_pdf_report(df, summary_df, comp_df, rep_dir / "report.pdf", baseline)

    table = Table(title=f"Paired Policy Uplift vs {baseline} ({experiment})")
    for col in ["scenario_id", "policy_id", "metric", "policy_mean", "baseline_mean", "uplift_pct", "p_value_ttest", "verdict"]:
        table.add_column(col)
    for _, r in comp_df.head(30).iterrows():
        table.add_row(*[str(r[c]) for c in ["scenario_id", "policy_id", "metric", "policy_mean", "baseline_mean", "uplift_pct", "p_value_ttest", "verdict"]])
    console.print(table)
    console.print(f"Generated HTML: {html_p}\nGenerated PDF:  {pdf_p}")


@app.command()
def export(
    experiment: Annotated[str, typer.Option("--experiment", "-e", help="Experiment name")] = "reverse_mvp_backtest",
    fmt: Annotated[str, typer.Option("--format", "-f", help="csv or parquet")] = "parquet",
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Target output file")] = None,
) -> None:
    """Export experiment KPI result set to CSV or Parquet."""
    settings = load_app_settings()
    reg = ExperimentRegistry(settings.duckdb_path)
    df = reg.get_kpi_dataframe(experiment_name=experiment)
    if df.empty:
        console.print(f"[red]No runs found for experiment '{experiment}'.[/red]")
        raise typer.Exit(code=1)

    fmt_lower = fmt.lower()
    target = output or (settings.artifacts_dir / "results" / experiment / f"export.{fmt_lower}")
    if fmt_lower == "csv":
        out = export_results_csv(df, target)
    elif fmt_lower == "parquet":
        out = export_results_parquet(df, target)
    else:
        console.print(f"[red]Unsupported export format:[/red] {fmt}")
        raise typer.Exit(code=1)
    console.print(f"[green]Exported {len(df)} rows -> {out}[/green]")


def _parse_geopoints(
    raw: str | None,
    dataset: NetworkDataset | None,
    default_hubs_only: bool,
) -> list[GeoPoint]:
    """Parse GeoPoints from JSON list, comma-separated dataset location IDs, or dataset defaults."""
    from app.routing.adapters import GeoPoint

    if raw is not None and raw.strip():
        stripped = raw.strip()
        if stripped.startswith("["):
            parsed: Any = json.loads(stripped)
            if not isinstance(parsed, list) or not parsed:
                raise ValueError("JSON origins/destinations must be a non-empty list.")
            return [GeoPoint.model_validate(item) for item in parsed]

        if dataset is None:
            raise ValueError("Dataset is required when specifying location IDs.")
        loc_map = {loc.location_id: loc for loc in dataset.locations}
        points: list[GeoPoint] = []
        for token in [tok.strip() for tok in stripped.split(",") if tok.strip()]:
            if token not in loc_map:
                raise KeyError(f"Unknown location_id '{token}' in dataset '{dataset.dataset_id}'")
            loc = loc_map[token]
            points.append(GeoPoint(location_id=loc.location_id, x_km=loc.x_km, y_km=loc.y_km))
        if not points:
            raise ValueError("At least one location ID must be provided.")
        return points

    if dataset is None:
        raise ValueError("Dataset is required when origins/destinations are omitted.")
    locs = (
        [loc for loc in dataset.locations if loc.location_type == LocationType.RETURN_HUB]
        if default_hubs_only
        else [loc for loc in dataset.locations if loc.location_type != LocationType.RETURN_HUB]
    )
    if not locs:
        locs = list(dataset.locations[:2] if default_hubs_only else dataset.locations)
    return [GeoPoint(location_id=loc.location_id, x_km=loc.x_km, y_km=loc.y_km) for loc in locs]


@app.command(name="mcp")
def mcp_cmd() -> None:
    """Start the internal MCP 2.x stdio server (`app.mcp_server.server.main`)."""
    from app.mcp_server.server import main as mcp_main

    mcp_main()


@app.command(name="route-matrix")
def route_matrix_cmd(
    provider: Annotated[
        str, typer.Option("--provider", "-p", help="Routing provider: osrm, graphhopper, or planar")
    ] = "osrm",
    profile: Annotated[str, typer.Option("--profile", help="Routing profile (driving or truck)")] = "driving",
    departure_minute: Annotated[
        float, typer.Option("--departure-minute", help="Departure minute for hourly cache bucketing")
    ] = 0.0,
    origins: Annotated[
        str | None,
        typer.Option("--origins", help="Comma-separated location IDs or JSON list of GeoPoint objects"),
    ] = None,
    destinations: Annotated[
        str | None,
        typer.Option("--destinations", help="Comma-separated location IDs or JSON list of GeoPoint objects"),
    ] = None,
    dataset: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
    base_url: Annotated[str | None, typer.Option("--base-url", help="Optional live OSRM/GraphHopper URL")] = None,
    cache_path: Annotated[
        Path | None, typer.Option("--cache-path", help="Persistent route matrix cache JSON path")
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Print full RouteMatrix as JSON")] = False,
) -> None:
    """Compute or replay a cached OSRM / GraphHopper / Planar origin-destination route matrix."""
    from app.routing.adapters import get_route_matrix

    valid_providers = {"osrm", "graphhopper", "planar", "planar_cached"}
    if provider.lower() not in valid_providers:
        console.print(
            f"[red]Unsupported routing provider:[/red] {provider}. Choose from osrm, graphhopper, planar."
        )
        raise typer.Exit(code=1)

    settings = load_app_settings()
    needs_dataset = (
        origins is None
        or destinations is None
        or not origins.strip().startswith("[")
        or not destinations.strip().startswith("[")
    )
    ds = _resolve_dataset(dataset, seed=42) if needs_dataset else None

    try:
        origin_pts = _parse_geopoints(origins, ds, default_hubs_only=True)
        dest_pts = _parse_geopoints(destinations, ds, default_hubs_only=False)
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        console.print(f"[red]Invalid route-matrix locations:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    resolved_cache = cache_path or (settings.artifacts_dir / "cache" / "route_cache.json")
    matrix = get_route_matrix(
        origins=origin_pts,
        destinations=dest_pts,
        provider=provider.lower(),
        profile=profile,
        departure_minute=departure_minute,
        base_url=base_url,
        cache_path=resolved_cache,
    )

    if json_output:
        console.print_json(matrix.model_dump_json())
        return

    table = Table(
        title=(
            f"Route Matrix ({matrix.provider} | {matrix.profile} | "
            f"cache_hit={matrix.cache_hit})"
        )
    )
    table.add_column("Origin")
    table.add_column("Destination")
    table.add_column("Distance (km)", justify="right")
    table.add_column("Duration (min)", justify="right")
    for i, orig_id in enumerate(matrix.origins):
        for j, dest_id in enumerate(matrix.destinations):
            table.add_row(
                orig_id,
                dest_id,
                f"{matrix.distances_km[i][j]:.3f}",
                f"{matrix.durations_minutes[i][j]:.2f}",
            )
    console.print(table)
    console.print(
        f"Provider={matrix.provider} | Profile={matrix.profile} | "
        f"CacheHit={matrix.cache_hit} | SHA256={matrix.matrix_sha256}"
    )
    source = str(matrix.raw_metadata.get("adapter") or matrix.raw_metadata.get("source") or "unknown")
    console.print(f"Source={source}")
    if "fallback" in source:
        console.print(
            "[yellow]No live routing server was used: values are the deterministic planar "
            "approximation. Pass --base-url to query a real OSRM/GraphHopper instance.[/yellow]"
        )


game_app = typer.Typer(
    name="game",
    help="Gamified failure-node tester: inject failures, try workarounds, stop at BREAKING_LOOP.",
    no_args_is_help=True,
)
app.add_typer(game_app, name="game")


def _resolve_specs(preset: str, spec: str | None) -> tuple[str, list[Any]]:
    """Resolve either a named preset or a raw `kind:entity:minute[:severity]` spec string."""
    from app.game.presets import resolve_specs

    try:
        return resolve_specs(preset, spec)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _specs_from_preset(name: str) -> list[Any]:
    return _resolve_specs(name, None)[1]


@game_app.command(name="failures")
def list_failures() -> None:
    """List every failure kind, its terminal status, and all workaround kinds."""
    from app.game import TERMINAL_FAILURE_KINDS, WORKAROUND_KINDS, FailureKind
    from app.game.presets import PRESETS

    table = Table(title="Failure Kinds")
    table.add_column("Kind")
    table.add_column("Terminal", justify="center")
    for kind in FailureKind:
        table.add_row(
            kind.value, "yes" if kind in TERMINAL_FAILURE_KINDS else "no"
        )
    console.print(table)

    wt = Table(title="Workaround Ladder")
    wt.add_column("#", justify="right")
    wt.add_column("Kind")
    for i, w in enumerate(WORKAROUND_KINDS, start=1):
        wt.add_row(str(i), w.value)
    console.print(wt)

    pt = Table(title="Presets")
    pt.add_column("Preset")
    for name in PRESETS:
        pt.add_row(name)
    console.print(pt)


@game_app.command()
def run(
    preset: Annotated[str, typer.Option("--preset", "-p", help="Failure preset to inject")] = "address_fail",
    spec: Annotated[
        str | None,
        typer.Option("--spec", help="Raw failure spec kind:entity:minute[:severity] (overrides preset)"),
    ] = None,
    scenario: Annotated[str, typer.Option("--scenario", "-s", help="Scenario label")] = "baseline_normal",
    seed: Annotated[int, typer.Option("--seed", help="Random seed")] = 42,
    data: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path (default: synthetic)")] = None,
    ai: Annotated[bool, typer.Option("--ai/--no-ai", help="Call AI reasoner on breaking loop")] = False,
) -> None:
    """Run one game: inject a failure, try workarounds, stop at BREAKING_LOOP, print report."""
    from app.game import loop_payload, run_game, suggest_from_loop

    ds = _resolve_dataset(data, seed=seed)
    label, specs = _resolve_specs(preset, spec)
    report = run_game(ds, specs, seed=seed, scenario_id=scenario)

    table = Table(title=f"Game Report: {label} | {scenario} | seed={seed}")
    table.add_column("Field")
    table.add_column("Value", justify="right")
    table.add_row("Status", report.status)
    table.add_row("Loop reason", report.loop_reason or "-")
    table.add_row("Failed node", report.failed_node_id or "-")
    table.add_row("Failed order", report.failed_order_id or "-")
    table.add_row("Failures injected", str(len(report.failures_injected)))
    table.add_row("Workarounds attempted", str(len(report.workarounds_attempted)))
    table.add_row("Multi-line splits", str(len(report.multi_line_splits)))
    console.print(table)

    if report.workarounds_attempted:
        wt = Table(title="Workaround Ladder Trace")
        wt.add_column("Kind")
        wt.add_column("Against")
        wt.add_column("Result")
        for w in report.workarounds_attempted:
            wt.add_row(w["kind"], w["against"], str(w["result"]))
        console.print(wt)

    if report.timeline:
        console.print("\n[bold]Timeline[/bold]")
        for ev in report.timeline:
            extra = ""
            if ev["event"] == "REROUTED":
                extra = f" {ev.get('from')} -> {ev.get('to')}"
            console.print(
                f"  t={ev['minute']:.0f}m  {ev['event']:<16} {ev.get('kind', '')}{extra}"
            )

    if ai and report.status == "BREAKING_LOOP":
        payload = loop_payload(report)
        res = suggest_from_loop(payload)
        console.print(f"\n[bold]AI Reasoner ({res['source']})[/bold]")
        console.print(res["markdown"])
    elif ai and report.status != "BREAKING_LOOP":
        console.print("\n[yellow]No breaking loop; skip AI reasoner call.[/yellow]")


@game_app.command()
def batch(
    presets: Annotated[
        str, typer.Option("--presets", help="Comma-separated preset names")
    ] = "vehicle_breakdown,warehouse_capacity_reduction,port_customs_delay,address_fail",
    scenario: Annotated[str, typer.Option("--scenario", "-s")] = "baseline_normal",
    seeds: Annotated[str, typer.Option("--seeds", help="Comma-separated seeds")] = "42,101,202",
    data: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
) -> None:
    """Run each preset across seeds; summarize resolution rate per failure kind."""
    from app.game import run_seeds, summarize

    ds = _resolve_dataset(data, seed=42)
    names = [n.strip() for n in presets.split(",") if n.strip()]
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
    all_reports: list[Any] = []
    for name in names:
        specs = _specs_from_preset(name)
        all_reports.extend(run_seeds(ds, specs, seeds=seed_list, scenario_id=scenario))

    summary = summarize(all_reports)
    console.print_json(data=summary)


@game_app.command()
def suggest(
    preset: Annotated[str, typer.Option("--preset", "-p")] = "address_fail",
    seed: Annotated[int, typer.Option("--seed")] = 42,
    data: Annotated[Path | None, typer.Option("--dataset", "-d", help="Dataset snapshot path")] = None,
) -> None:
    """Force AI reasoner call on a breaking-loop report to get new failure/workaround ideas."""
    from app.game import run_game, suggest_from_loop

    ds = _resolve_dataset(data, seed=seed)
    specs = _specs_from_preset(preset)
    report = run_game(ds, specs, seed=seed)
    if report.status != "BREAKING_LOOP":
        console.print(f"[yellow]Preset '{preset}' did not produce a breaking loop ({report.status}).[/yellow]")
        return
    payload = {
        "scenario_id": report.scenario_id,
        "loop_reason": report.loop_reason,
        "failed_node_id": report.failed_node_id,
        "failed_order_id": report.failed_order_id,
        "workarounds_attempted": report.workarounds_attempted,
        "failures_injected": report.failures_injected,
    }
    res = suggest_from_loop(payload)
    console.print(f"[bold]Source: {res['source']}[/bold]")
    console.print(res["markdown"])


if __name__ == "__main__":
    app()

"""FastAPI request and response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.api.security import (
    MAX_HORIZON_MINUTES,
    MAX_ORDERS_PER_DAY,
    MAX_POLICIES,
    MAX_ROUTE_POINTS,
    MAX_SCENARIOS,
    MAX_SEEDS,
    MAX_SOLVER_SECONDS,
    SAFE_ID_PATTERN,
)


class SyntheticDatasetRequest(BaseModel):
    seed: int = 42
    horizon_minutes: float = Field(default=4320.0, ge=720.0, le=MAX_HORIZON_MINUTES)
    orders_per_day: int = Field(default=110, ge=10, le=MAX_ORDERS_PER_DAY)
    dataset_id: str = Field(default="synthetic_reverse_v1", pattern=SAFE_ID_PATTERN)
    output_dir: str = "data/synthetic/default"
    routing_provider: str | None = None


class ValidateDatasetRequest(BaseModel):
    dataset_path: str = "data/synthetic/default"


class SimulateRequest(BaseModel):
    dataset_path: str | None = None
    scenario_id: str = "baseline_normal"
    policy_id: str = "ortools_optimizer"
    seed: int = 101
    experiment_name: str = Field(default="api_simulate", pattern=SAFE_ID_PATTERN)
    routing_provider: str | None = None


class BacktestRequest(BaseModel):
    dataset_path: str | None = None
    scenario_ids: list[str] = Field(
        default_factory=lambda: ["baseline_normal", "peak_surge_breakdown", "storm_tight_sla"],
        min_length=1,
        max_length=MAX_SCENARIOS,
    )
    policy_ids: list[str] = Field(
        default_factory=lambda: ["current_replay", "fifo_edf", "greedy_cost", "ortools_optimizer"],
        min_length=1,
        max_length=MAX_POLICIES,
    )
    seeds: list[int] = Field(
        default_factory=lambda: [101, 202, 303, 404, 505], min_length=1, max_length=MAX_SEEDS
    )
    experiment_name: str = Field(default="api_backtest", pattern=SAFE_ID_PATTERN)
    baseline_policy_id: str = "current_replay"
    routing_provider: str | None = None


class BacktestResponse(BaseModel):
    experiment_name: str
    run_count: int
    csv_path: str
    parquet_path: str
    html_path: str
    pdf_path: str
    summary: list[dict[str, Any]]
    comparison: list[dict[str, Any]]


class OptimizeRoutesRequest(BaseModel):
    orders: list[dict[str, Any]] = Field(max_length=MAX_ROUTE_POINTS)
    vehicles: list[dict[str, Any]] = Field(max_length=MAX_ROUTE_POINTS)
    timestamp_minute: float = 600.0
    solver_time_limit_sec: float = Field(default=1.0, gt=0, le=MAX_SOLVER_SECONDS)


class ScenarioCreateRequest(BaseModel):
    scenario_id: str = Field(pattern=SAFE_ID_PATTERN)
    name: str = Field(max_length=200)
    description: str = Field(default="", max_length=2000)
    overlays: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    horizon_minutes: float = Field(default=4320.0, gt=0, le=MAX_HORIZON_MINUTES)
    version: str = "1.0.0"


class AnalyzeRequest(BaseModel):
    experiment_name: str = Field(pattern=SAFE_ID_PATTERN)
    baseline_policy_id: str = "current_replay"
    question: str | None = Field(default=None, max_length=2000)
    model: str | None = Field(
        default=None, max_length=100
    )  # defaults to $GEMINI_MODEL, then the built-in default


class RouteMatrixRequest(BaseModel):
    origins: list[dict[str, Any]] = Field(max_length=MAX_ROUTE_POINTS)
    destinations: list[dict[str, Any]] = Field(max_length=MAX_ROUTE_POINTS)
    profile: str = "driving"
    provider: str = "osrm"
    departure_minute: float = 0.0


class GameRunRequest(BaseModel):
    preset: str = "address_fail"
    spec: str | None = Field(default=None, description="kind:entity:minute[:severity]; overrides preset")
    seed: int = 42
    scenario_id: str = Field(default="baseline_normal", pattern=SAFE_ID_PATTERN)
    dataset_path: str | None = None
    ai: bool = False


class GameBatchRequest(BaseModel):
    presets: list[str] | None = None
    seeds: list[int] | None = Field(default=None, min_length=1, max_length=MAX_SEEDS)
    scenario_id: str = Field(default="baseline_normal", pattern=SAFE_ID_PATTERN)
    dataset_path: str | None = None

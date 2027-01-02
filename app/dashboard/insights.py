"""Dashboard helpers with no UI framework: AI analyst with a bounded local fallback, and an
API health plus route-matrix check. Used by the Streamlit dashboard (`app/dashboard/main.py`)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

import httpx
import pandas as pd

from app.config import load_app_settings

API_BASE_URL = os.environ.get("LOGSIM_API_URL", "http://127.0.0.1:8000")
ANALYST_TIMEOUT_S = 9.0
MEAN_KPI_COLS = [
    "on_time_delivery_rate",
    "fill_rate",
    "total_cost",
    "cost_per_order",
    "net_cost_after_recovery",
    "resource_utilization",
    "empty_miles_km",
    "carbon_kg_co2",
    "constraint_violations",
]
ROUTING_PROVIDERS = ["osrm", "graphhopper", "planar"]


def _api_headers() -> dict[str, str]:
    """Send the API key when the local API server was started with LOGSIM_API_KEY."""
    key = os.environ.get("LOGSIM_API_KEY", "")
    return {"X-API-Key": key} if key else {}


def local_deterministic_analysis(
    experiment_name: str,
    baseline_policy_id: str,
    exp_df: pd.DataFrame,
    note: str,
) -> str:
    """Immediate deterministic summary from KPI rows, with no network calls."""
    if exp_df.empty:
        return (
            f"*Source: `deterministic_fallback` ({note})*\n\nNo runs found for `{experiment_name}`."
        )

    from app.evaluation.ai_analyst import _deterministic_fallback_summary
    from app.evaluation.statistics import compare_policies_paired

    cols = [c for c in MEAN_KPI_COLS if c in exp_df.columns]
    agg_df = exp_df.groupby("policy_id", as_index=False)[cols].mean().round(3)
    comp_df = compare_policies_paired(exp_df, baseline_policy_id=baseline_policy_id)
    summary_md = _deterministic_fallback_summary(
        experiment_name, baseline_policy_id, agg_df, comp_df, note=note
    )
    return f"*Source: `deterministic_fallback` ({note})*\n\n{summary_md}"


def ask_ai_analyst(
    experiment_name: str | None,
    baseline_policy: str | None,
    question: str,
    exp_df: pd.DataFrame,
) -> str:
    """Ask the FastAPI `/analyze` endpoint, else Gemini locally, else a deterministic summary.

    Every path is bounded by ~9 s so the dashboard never hangs on the network.
    """
    if not experiment_name:
        return "Select an experiment first."

    base_id = baseline_policy or "current_replay"
    payload = {
        "experiment_name": experiment_name,
        "baseline_policy_id": base_id,
        "question": question or None,
    }
    try:
        resp = httpx.post(
            f"{API_BASE_URL}/analyze",
            json=payload,
            headers=_api_headers(),
            timeout=ANALYST_TIMEOUT_S,
        )
        if resp.status_code == 200:
            data = resp.json()
            return f"*Source: `{data.get('source', 'api')}`*\n\n{data.get('markdown', '')}"
        return local_deterministic_analysis(
            experiment_name, base_id, exp_df, note=f"API /analyze returned HTTP {resp.status_code}"
        )
    except httpx.TimeoutException:
        return local_deterministic_analysis(
            experiment_name,
            base_id,
            exp_df,
            note=f"FastAPI /analyze timed out after {ANALYST_TIMEOUT_S}s",
        )
    except Exception as exc:
        api_unavailable_reason = f"FastAPI unreachable ({type(exc).__name__})"

    if exp_df.empty:
        return (
            f"*Source: `none` ({api_unavailable_reason})*\n\nNo runs found for `{experiment_name}`."
        )

    from app.evaluation.ai_analyst import analyze_experiment_with_gemini

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        analyze_experiment_with_gemini,
        experiment_name=experiment_name,
        exp_df=exp_df,
        baseline_policy_id=base_id,
        question=question or None,
    )
    try:
        res = future.result(timeout=ANALYST_TIMEOUT_S)
    except FuturesTimeoutError:
        executor.shutdown(wait=False, cancel_futures=True)
        return local_deterministic_analysis(
            experiment_name,
            base_id,
            exp_df,
            note=f"Local Gemini request timed out after {ANALYST_TIMEOUT_S}s",
        )
    except Exception as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        return local_deterministic_analysis(
            experiment_name, base_id, exp_df, note=f"Local Gemini error: {type(exc).__name__}"
        )
    executor.shutdown(wait=False)
    return f"*Source: `{res.get('source', 'local')}`*\n\n{res.get('markdown', '')}"


def check_api_health_and_route_matrix(routing_provider: str = "osrm") -> dict[str, Any]:
    """Query FastAPI `/health` and `/routing/matrix` when it runs, or compute the matrix locally."""
    sample_origins = [
        {"location_id": "HUB-NORTH", "x_km": 0.0, "y_km": 8.0},
        {"location_id": "HUB-SOUTH", "x_km": 4.0, "y_km": -10.0},
    ]
    sample_dests = [
        {"location_id": "ZONE-NW", "x_km": -18.0, "y_km": 19.0},
        {"location_id": "ZONE-CORE", "x_km": -2.0, "y_km": 1.0},
        {"location_id": "ZONE-EAST", "x_km": 22.0, "y_km": 2.0},
    ]
    provider = (routing_provider or "osrm").lower()
    if provider not in ROUTING_PROVIDERS:
        provider = "planar"

    api_health: dict[str, Any] = {"reachable": False, "url": API_BASE_URL}
    matrix_data: dict[str, Any] | None = None
    source = "local_routing_adapter"

    try:
        health_resp = httpx.get(f"{API_BASE_URL}/health", timeout=2.0)
        if health_resp.status_code == 200:
            api_health = {"reachable": True, "url": API_BASE_URL, **health_resp.json()}
            mat_resp = httpx.post(
                f"{API_BASE_URL}/routing/matrix",
                json={
                    "origins": sample_origins,
                    "destinations": sample_dests,
                    "provider": provider,
                    "profile": "driving",
                    "departure_minute": 0.0,
                },
                headers=_api_headers(),
                timeout=4.0,
            )
            if mat_resp.status_code == 200:
                matrix_data = mat_resp.json()
                source = "fastapi"
            else:
                api_health["routing_matrix_status"] = mat_resp.status_code
        else:
            api_health["status_code"] = health_resp.status_code
    except Exception as exc:
        api_health["status"] = f"offline_local_fallback ({type(exc).__name__})"

    if matrix_data is None:
        from app.routing.adapters import GeoPoint, get_route_matrix

        settings = load_app_settings()
        matrix = get_route_matrix(
            origins=[GeoPoint.model_validate(o) for o in sample_origins],
            destinations=[GeoPoint.model_validate(d) for d in sample_dests],
            provider=provider,
            profile="driving",
            departure_minute=0.0,
            cache_path=settings.artifacts_dir / "cache" / "route_cache.json",
        )
        matrix_data = matrix.model_dump(mode="json")

    return {
        "source": source,
        "api_health": api_health,
        "route_matrix": {
            key: matrix_data.get(key)
            for key in (
                "provider",
                "profile",
                "cache_hit",
                "matrix_sha256",
                "origins",
                "destinations",
                "distances_km",
                "durations_minutes",
                "raw_metadata",
            )
        },
    }

"""Persistent store of tuned policy parameters (`configs/tuned_policies.yaml`).

Every later backtest can reference an entry as `<policy_id>_tuned`, so improvements
accumulate across runs instead of being thrown away.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

TUNED_ENV_VAR = "LOGSIM_TUNED_POLICIES"
DEFAULT_TUNED_PATH = Path("configs/tuned_policies.yaml")


class TunedEntry(BaseModel):
    """Accepted parameters for one base policy plus the evidence for accepting them."""

    base_policy_id: str
    params: dict[str, float | int]
    generation: int = 1
    default_test_net_cost: float | None = None
    tuned_test_net_cost: float | None = None
    test_gain: float | None = Field(default=None, description="Positive = tuned beats default")
    test_seeds: list[int] = Field(default_factory=list)
    rounds_run: int = 0
    accepted_rounds: int = 0
    updated_at: str = ""
    assumptions: dict[str, Any] = Field(
        default_factory=dict,
        description="Simulator assumptions the parameters were tuned under (e.g. overflow cap)",
    )


def tuned_store_path() -> Path:
    return Path(os.environ.get(TUNED_ENV_VAR, str(DEFAULT_TUNED_PATH)))


def load_tuned(path: Path | None = None) -> dict[str, TunedEntry]:
    target = path or tuned_store_path()
    if not target.exists():
        return {}
    raw: dict[str, Any] = yaml.safe_load(target.read_text()) or {}
    return {k: TunedEntry.model_validate(v) for k, v in (raw.get("policies") or {}).items()}


def save_tuned(entries: dict[str, TunedEntry], path: Path | None = None) -> Path:
    target = path or tuned_store_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policies": {k: v.model_dump(mode="json") for k, v in sorted(entries.items())},
    }
    target.write_text(yaml.safe_dump(payload, sort_keys=False))
    return target


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

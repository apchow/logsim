"""Gamified failure-node tester: inject logistics failures, try workarounds, stop at BREAKING_LOOP."""

from app.game.engine import (
    DEFAULT_WORKAROUND_LADDER,
    GameConfig,
    GameReport,
    run_game,
    run_seeds,
    summarize,
)
from app.game.failures import (
    FAILURE_KINDS,
    RECOVERABLE_FAILURE_KINDS,
    TERMINAL_FAILURE_KINDS,
    WORKAROUND_KINDS,
    FailureKind,
    FailureSpec,
    WorkaroundKind,
    split_order_into_lines,
)
from app.game.network import GameNetwork
from app.game.presets import PRESETS, parse_spec_string, resolve_specs, specs_from_preset
from app.game.reasoner import loop_payload, suggest_from_loop

__all__ = [
    "DEFAULT_WORKAROUND_LADDER",
    "FAILURE_KINDS",
    "RECOVERABLE_FAILURE_KINDS",
    "TERMINAL_FAILURE_KINDS",
    "WORKAROUND_KINDS",
    "FailureKind",
    "FailureSpec",
    "PRESETS",
    "GameConfig",
    "GameNetwork",
    "GameReport",
    "WorkaroundKind",
    "loop_payload",
    "parse_spec_string",
    "resolve_specs",
    "run_game",
    "run_seeds",
    "specs_from_preset",
    "split_order_into_lines",
    "suggest_from_loop",
    "summarize",
]

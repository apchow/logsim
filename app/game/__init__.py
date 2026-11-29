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
from app.game.reasoner import suggest_from_loop

__all__ = [
    "DEFAULT_WORKAROUND_LADDER",
    "FAILURE_KINDS",
    "RECOVERABLE_FAILURE_KINDS",
    "TERMINAL_FAILURE_KINDS",
    "WORKAROUND_KINDS",
    "FailureKind",
    "FailureSpec",
    "GameConfig",
    "GameNetwork",
    "GameReport",
    "WorkaroundKind",
    "run_game",
    "run_seeds",
    "split_order_into_lines",
    "suggest_from_loop",
    "summarize",
]

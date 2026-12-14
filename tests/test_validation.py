"""Simulator validation: hand-computed cases, exact optimum, TSPLIB pr107, and a fresh docs page."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.validation.report import DOC_PATH, render, run_all

CHECKS = run_all()


@pytest.mark.parametrize("check", [c for c in CHECKS if not c.known_deviation], ids=lambda c: f"{c.case[:2]}-{c.quantity[:30]}")
def test_check_passes(check) -> None:
    assert check.ok, f"{check.case} / {check.quantity}: expected {check.relation} {check.expected}, got {check.actual}"


def test_known_deviations_are_still_deviations() -> None:
    """If an engine defect is fixed this fails: promote the check to a normal one and drop the note."""
    for c in (c for c in CHECKS if c.known_deviation):
        assert not c.ok, f"{c.case} now passes ({c.actual}); remove its known_deviation flag"


def test_storm_hos_is_a_normal_check() -> None:
    """The storm Hours-of-Service residual (I2) was fixed by the mid-route re-plan; it must stay fixed."""
    storm = [c for c in CHECKS if c.case.startswith("I2.")]
    assert storm and not storm[0].known_deviation and storm[0].ok, storm


def test_validation_page_is_up_to_date() -> None:
    page = Path(__file__).resolve().parents[1] / DOC_PATH
    assert page.read_text(encoding="utf-8") == render(CHECKS), "run `uv run python -m app.validation`"

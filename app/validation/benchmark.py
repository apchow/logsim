"""Published-benchmark and exact-solver validation of the engine's pickup-tour optimiser.

A vehicle tour in the simulator starts at the vehicle's location, visits every assigned stop and
returns to the hub (`ReverseLogisticsSimulator._optimize_stop_sequence`). With start = hub this is
a closed TSP tour, so TSPLIB instances with proven optima are a valid yardstick for it.

Scope (what this does NOT show): the simulator is not a CVRP/VRPTW solver. Capacity, time-window
and fleet-size aspects of benchmarks such as Solomon/CVRPLIB are not exercised here.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.simulation.engine import ReverseLogisticsSimulator
from app.validation.cases import Check

DATA_DIR = Path(__file__).parent / "data"

# Proven optimal tour length for TSPLIB pr107 (Padberg/Rinaldi), EUC_2D rounding.
# Source: TSPLIB95 solution table (http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/STSP.html).
PR107_OPTIMUM = 44303


def read_tsplib_euc2d(path: Path) -> dict[str, tuple[float, float]]:
    """Parse NODE_COORD_SECTION of an EUC_2D TSPLIB file."""
    coords: dict[str, tuple[float, float]] = {}
    in_section = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line == "NODE_COORD_SECTION":
            in_section = True
            continue
        if line in {"EOF", ""} or not in_section:
            continue
        idx, x, y = line.split()[:3]
        coords[f"N{idx}"] = (float(x), float(y))
    return coords


def _tsplib_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    """TSPLIB EUC_2D: Euclidean distance rounded to the nearest integer."""
    return float(int(math.hypot(a[0] - b[0], a[1] - b[1]) + 0.5))


def _sim_with_distances(dist: dict[tuple[str, str], float]) -> ReverseLogisticsSimulator:
    """Bare simulator carrying only the lane table the tour optimiser reads."""
    sim = object.__new__(ReverseLogisticsSimulator)
    sim.lane_distances = dist
    sim.locations = {}
    return sim


def engine_tour_length(
    nodes: dict[str, tuple[float, float]],
    depot: str,
    dist_fn: Callable[[tuple[float, float], tuple[float, float]], float] = _tsplib_dist,
) -> tuple[float, float, list[str]]:
    """Run the engine's own optimiser; return (closed tour length, seconds, visiting order)."""
    ids = list(nodes)
    dist = {(a, b): dist_fn(nodes[a], nodes[b]) for a in ids for b in ids if a != b}
    sim = _sim_with_distances(dist)
    stops = [
        SimpleNamespace(order=SimpleNamespace(order_id=f"O-{n}", origin_id=n, destination_hub_id=depot))
        for n in ids
        if n != depot
    ]
    t0 = time.perf_counter()
    seq = sim._optimize_stop_sequence(depot, stops, depot)  # type: ignore[arg-type]
    secs = time.perf_counter() - t0
    order = [s.order.origin_id for s in seq]
    path = [depot, *order, depot]
    return sum(dist[(a, b)] for a, b in itertools.pairwise(path)), secs, order


def brute_force_optimum(nodes: dict[str, tuple[float, float]], depot: str) -> float:
    ids = [n for n in nodes if n != depot]
    best = math.inf
    for perm in itertools.permutations(ids):
        path = [depot, *perm, depot]
        best = min(best, sum(math.dist(nodes[a], nodes[b]) for a, b in itertools.pairwise(path)))
    return best


def run_exact_comparison(n_instances: int = 30, n_stops: int = 7, seed: int = 20260101) -> list[Check]:
    """Engine tour vs exhaustive optimum on random small instances (exact, not heuristic)."""
    rng = np.random.default_rng(seed)
    gaps: list[float] = []
    for _ in range(n_instances):
        pts = rng.uniform(0, 100, size=(n_stops + 1, 2))
        nodes = {f"N{i}": (float(x), float(y)) for i, (x, y) in enumerate(pts)}
        eng, _, _ = engine_tour_length(nodes, "N0", dist_fn=lambda a, b: math.dist(a, b))
        opt = brute_force_optimum(nodes, "N0")
        gaps.append(eng / opt - 1.0)
    c = f"G. exact optimum ({n_instances} random instances, {n_stops} stops, seed {seed})"
    return [
        Check(c, "min gap to exact optimum (%)", 0.0, 100 * min(gaps), 1e-9,
              "a tour shorter than the exhaustive optimum would mean the check itself is broken",
              relation="≥"),
        Check(c, "mean gap to exact optimum (%)", 5.0, 100 * float(np.mean(gaps)), 0.0,
              "NN + 2-opt is a heuristic; pass threshold 5 %", relation="≤"),
        Check(c, "worst gap to exact optimum (%)", 15.0, 100 * max(gaps), 0.0,
              "worst single instance; pass threshold 15 %", relation="≤"),
    ]


def run_pr107() -> list[Check]:
    nodes = read_tsplib_euc2d(DATA_DIR / "pr107.tsp")
    assert len(nodes) == 107
    length, _secs, order = engine_tour_length(nodes, "N1")
    c = "H. TSPLIB pr107 (107 nodes, proven optimum 44303)"
    assert sorted(order) == sorted(n for n in nodes if n != "N1"), "tour must visit every stop once"
    return [
        Check(c, "stops visited exactly once", 106.0, float(len(set(order))), 0,
              "structural validity of the engine's sequence"),
        Check(c, "tour length", float(PR107_OPTIMUM), length, 0.0,
              "must not beat the proven optimum 44303 (would indicate a bug)", relation="≥"),
        Check(c, "gap to optimum (%)", 3.0, 100 * (length / PR107_OPTIMUM - 1), 0.0,
              f"engine NN+2-opt length {length:.0f} vs proven optimum 44303; pass threshold 3 % (NN alone gives 5.7 %)",
              relation="≤"),
    ]

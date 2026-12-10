"""Replay of a company's own dispatch history: the faithful baseline for a pilot.

The log says, for each order, which vehicle took it (or ``overflow`` for the third-party carrier)
and when. At each decision epoch the policy dispatches every visible order whose logged time has
come, to its logged vehicle, if the simulated vehicle can legally take it (available, capacity,
hazmat, driver hours). If it can't (in the simulation the vehicle is still out, or broken down),
the order waits and is retried at the next epoch, so the replay stays close to history without
breaking a hard constraint. Orders that are not in the log are never dispatched by this policy,
just as nobody dispatched them in the record. The exception is extra demand a stress scenario adds
by cloning a real order (``<order_id>-AUG<n>``): it is handled the way the operator handled the
original, with the same vehicle and the same delay after creation, and counted as ``derived``.

:meth:`fidelity` reports how closely the replay followed the record: how many logged dispatches
happened on time, late, or not at all. A pilot report prints it next to the results.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.domain.dispatch_log import AUGMENT_MARK, OVERFLOW, LoggedDispatch
from app.domain.enums import PolicyType
from app.policies.base import BasePolicy, EpochCapacityTracker
from app.simulation.engine import DecisionContext

__all__ = ["OVERFLOW", "HistoryReplayPolicy", "LoggedDispatch"]


class HistoryReplayPolicy(BasePolicy):
    policy_id = "history_replay"
    policy_type = PolicyType.CURRENT_REPLAY
    policy_version = "1.0.0"

    def __init__(self, log: dict[str, LoggedDispatch], decision_interval_minutes: float = 60.0) -> None:
        self.log = log
        self.interval = decision_interval_minutes
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        _ = seed
        self._dispatched: dict[str, float] = {}  # order_id -> sim minute it was dispatched
        self._derived: dict[str, LoggedDispatch] = {}  # scenario-added orders -> entry copied from the source
        self._blocked_attempts = 0

    def _entry(self, order_id: str, created_minute: float) -> LoggedDispatch | None:
        if order_id in self.log:
            return self.log[order_id]
        if order_id in self._derived:
            return self._derived[order_id]
        if AUGMENT_MARK in order_id:
            src = self.log.get(order_id.rsplit(AUGMENT_MARK, 1)[0])
            if src is not None:
                entry = LoggedDispatch(src.vehicle_id, created_minute + src.delay, src.delay)
                self._derived[order_id] = entry
                return entry
        return None

    def select_action(self, observation: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        _ = observation
        ctx: DecisionContext = info["context"]
        vehicle_ids: list[str] = info["vehicle_ids"]
        action = self.empty_action(info)
        tracker = EpochCapacityTracker(ctx, vehicle_ids)
        overflow_code = len(vehicle_ids) + 1
        due = []
        for slot, o in enumerate(ctx.visible_orders):
            entry = self._entry(o.order_id, o.created_minute)
            if entry is not None and entry.minute <= ctx.timestamp_minute + 1e-9:
                due.append((slot, o, entry))
        # The record's own order: earlier logged dispatches first.
        for slot, order, entry in sorted(due, key=lambda t: (t[2].minute, t[1].order_id)):
            if entry.vehicle_id == OVERFLOW:
                action[slot] = overflow_code
            elif entry.vehicle_id in tracker.veh_map and tracker.can_assign(entry.vehicle_id, order):
                action[slot] = tracker.commit(entry.vehicle_id, order)
            else:
                self._blocked_attempts += 1
                continue
            self._dispatched[order.order_id] = ctx.timestamp_minute
        return action

    def fidelity(self) -> dict[str, int]:
        """Logged dispatches reproduced within one decision interval, later, or never (this episode)."""
        on_time = late = 0
        for oid, minute in self._dispatched.items():
            if oid not in self.log:
                continue
            if minute - self.log[oid].minute < self.interval - 1e-9:
                on_time += 1
            else:
                late += 1
        return {
            "logged": len(self.log),
            "replayed_on_time": on_time,
            "replayed_late": late,
            "not_replayed": len(self.log) - on_time - late,
            "derived": len(self._derived),
            "derived_dispatched": sum(1 for oid in self._derived if oid in self._dispatched),
            "blocked_attempts": self._blocked_attempts,
        }

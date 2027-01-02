"""Return-to-origin (RTO) conventions shared by the engine and the Indian COD and returns pack.

An RTO parcel is a forward shipment that could not be delivered (a cash-on-delivery refusal, the
customer was unavailable, a bad address) and goes back to the seller unopened. At the hub it needs a
seal and label check, not a full grading, so its inspection is shorter than a customer return's.

This module has no third-party imports so the pack generator can run without the simulator.
"""

from __future__ import annotations

# `reported_condition` value that marks an unopened RTO parcel. Only data that uses this exact value
# is affected; no stock synthetic or example data uses it.
RTO_SEALED_CONDITION = "rto_sealed"

# Share of the SKU's full inspection time an unopened RTO parcel takes at the hub (seal, label and
# outer-packaging check instead of grading). ASSUMPTION, not measured: change it here and re-run.
RTO_SEALED_INSPECTION_FACTOR = 0.3

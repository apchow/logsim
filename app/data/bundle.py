"""Strict loader for a company's own network: a folder of CSV (or Parquet) tables.

The column names are the engine's own field names (see ``docs/bring-your-own-data.md``), so the
documented format and the code can't drift apart. Unlike the older demo loader in
``app/data/ingestion.py``, nothing is silently borrowed from the synthetic network:

* ``locations``, ``vehicles``, ``skus`` and ``orders`` are **required**;
* every optional table that is missing gets an explicit, named default that is reported in
  :class:`BundleReport` and printed at the top of the pilot report;
* unknown columns, dangling references and malformed values fail with the file and row.

An optional ``bundle.json`` may hold ``{"name": ..., "synthetic": true, "cost_rates": {...}}``; data are
treated as real (``is_synthetic=False``) unless it says otherwise. ``cost_rates`` replaces the simulator's
assumed cost and penalty rates (keys in :data:`COST_RATE_KEYS`) with the company's own.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
from pydantic import BaseModel, ValidationError

from app.data.ingestion import read_tabular_rows_strict
from app.data.normalization import _to_utc_datetime, dataset_content_sha256, normalize_orders_frame
from app.data.validation import validate_raw_order_rows
from app.domain.dispatch_log import OVERFLOW, LoggedDispatch
from app.domain.entities import (
    SKU,
    Driver,
    InventoryPosition,
    Lane,
    Location,
    NetworkDataset,
    Order,
    ResourceCalendar,
    Vehicle,
)
from app.domain.enums import LocationType

REQUIRED_TABLES = ("locations", "vehicles", "skus", "orders")
DISPATCH_LOG_COLUMNS = {"order_id", "vehicle_id", "dispatch_minute", "dispatched_at"}
OPTIONAL_TABLES = ("lanes", "drivers", "calendars", "inventory")

# Order columns accepted in addition to the Order model's own fields (timestamps instead of minutes).
_ORDER_TIMESTAMP_COLUMNS = {"created_at", "available_at", "promise_at", "promise_date", "schema_version"}

DEFAULT_SHIFT_MINUTES = 540.0

M = TypeVar("M", bound=BaseModel)


class BundleError(ValueError):
    """A bundle that can't be evaluated; the message names the file and row."""


# bundle.json "cost_rates" key -> what it prices (all in the bundle's cost units)
COST_RATE_KEYS: dict[str, str] = {
    "late_penalty_per_hour": "each hour a return is picked up late",
    "unserved_penalty_per_order": "each return not served by the end of the horizon",
    "violation_penalty_per_attempt": "each dispatch that breaks a hard constraint",
    "overflow_carrier_cost_per_order": "each return sent to the overflow carrier",
    "holding_cost_per_unit_hour": "each unit-hour of stock held at a hub",
    "stockout_penalty_per_unit": "each unit short of refurb kits",
    "empty_mile_cost_factor": "the share of a lane's cost charged for an empty leg",
}


def parse_cost_rates(raw: Any) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise BundleError('bundle.json: "cost_rates" must be an object of name: number')
    unknown = sorted(set(raw) - set(COST_RATE_KEYS))
    if unknown:
        raise BundleError(f"bundle.json: unknown cost_rates {unknown}; allowed: {sorted(COST_RATE_KEYS)}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
            raise BundleError(f"bundle.json: cost_rates.{k} must be a number >= 0, got {v!r}")
        out[k] = float(v)
    return dict(sorted(out.items()))


@dataclass
class BundleReport:
    """What was loaded from the customer's files and what was defaulted."""

    source_dir: str
    tables_loaded: list[str]
    defaults: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    dataset_sha256: str = ""
    order_span_minutes: float = 0.0
    synthetic: bool = False
    cost_rates: dict[str, float] = field(default_factory=dict)
    # order_id -> what the company actually did; empty when no dispatch_log table was given
    dispatch_log: dict[str, LoggedDispatch] = field(default_factory=dict)

    def dispatch_log_sha256(self) -> str | None:
        if not self.dispatch_log:
            return None
        rows = sorted((k, v.vehicle_id, round(v.minute, 4)) for k, v in self.dispatch_log.items())
        return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "tables_loaded": self.tables_loaded,
            "defaults": self.defaults,
            "counts": self.counts,
            "dataset_sha256": self.dataset_sha256,
            "order_span_minutes": self.order_span_minutes,
            "synthetic": self.synthetic,
            "cost_rates": self.cost_rates,
        }


def _find_table(bundle_dir: Path, name: str) -> Path | None:
    for suffix in (".csv", ".parquet"):
        p = bundle_dir / f"{name}{suffix}"
        if p.exists():
            return p
    return None


def _clean(value: Any) -> Any:
    """Blank cells mean 'use the model default'."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _read_rows(path: Path) -> list[dict[str, Any]]:
    df = read_tabular_rows_strict(path)
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _parse_models(path: Path, model: type[M], extra_ok: set[str] | None = None) -> list[M]:
    rows = _read_rows(path)
    allowed = set(model.model_fields) | (extra_ok or set())
    if rows:
        unknown = sorted(set(rows[0]) - allowed)
        if unknown:
            raise BundleError(
                f"{path.name}: unknown column(s) {unknown}. Allowed: {sorted(model.model_fields)}"
            )
    out: list[M] = []
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        data = {k: v for k, v in row.items() if v is not None and k in model.model_fields}
        try:
            out.append(model.model_validate(data))
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first["loc"])
            raise BundleError(f"{path.name} row {i} [{loc}]: {first['msg']}") from exc
    if not out:
        raise BundleError(f"{path.name}: no rows")
    return out


def _parse_orders(path: Path) -> list[Order]:
    df = read_tabular_rows_strict(path)
    allowed = set(Order.model_fields) | _ORDER_TIMESTAMP_COLUMNS
    unknown = sorted(set(df.columns) - allowed)
    if unknown:
        raise BundleError(f"{path.name}: unknown column(s) {unknown}. Allowed: {sorted(allowed)}")
    if df.empty:
        raise BundleError(f"{path.name}: no rows")
    df = df.replace({"": None})
    try:
        validate_raw_order_rows(df.where(pd.notna(df), None).to_dict(orient="records"))
        norm = normalize_orders_frame(df.fillna(""))
    except ValueError as exc:
        raise BundleError(f"{path.name}: {exc}") from exc
    orders: list[Order] = []
    for i, row in enumerate(norm.to_dicts(), start=2):
        data = {k: _clean(v) for k, v in row.items() if k in Order.model_fields}
        data = {k: v for k, v in data.items() if v is not None}
        data["is_synthetic"] = False
        try:
            orders.append(Order.model_validate(data))
        except ValidationError as exc:
            first = exc.errors()[0]
            raise BundleError(f"{path.name} row {i} [{first['loc'][0]}]: {first['msg']}") from exc
    return orders


def _orders_time_anchor(path: Path) -> datetime | None:
    """The instant minute 0 stands for when orders were given as timestamps (earliest created_at)."""
    df = read_tabular_rows_strict(path)
    if "created_minute" in df.columns or "created_at" not in df.columns:
        return None
    return min(_to_utc_datetime(v) for v in df["created_at"] if _clean(v) is not None)


def _parse_dispatch_log(
    path: Path, orders: list[Order], vehicles: list[Vehicle], anchor: datetime | None
) -> dict[str, LoggedDispatch]:
    rows = _read_rows(path)
    if not rows:
        raise BundleError(f"{path.name}: no rows")
    cols = set(rows[0])
    unknown = sorted(cols - DISPATCH_LOG_COLUMNS)
    if unknown:
        raise BundleError(f"{path.name}: unknown column(s) {unknown}. Allowed: {sorted(DISPATCH_LOG_COLUMNS)}")
    if not {"order_id", "vehicle_id"} <= cols or not cols & {"dispatch_minute", "dispatched_at"}:
        raise BundleError(f"{path.name}: needs order_id, vehicle_id and dispatch_minute or dispatched_at")
    by_order = {o.order_id: o for o in orders}
    vids = {v.vehicle_id for v in vehicles}
    out: dict[str, LoggedDispatch] = {}
    for i, row in enumerate(rows, start=2):
        oid, vid = row.get("order_id"), row.get("vehicle_id")
        oid = None if oid is None else str(oid)
        vid = None if vid is None else str(vid)
        if oid not in by_order:
            raise BundleError(f"{path.name} row {i}: order_id {oid!r} not in orders")
        if oid in out:
            raise BundleError(f"{path.name} row {i}: order {oid} dispatched twice (one row per order)")
        if vid != OVERFLOW and vid not in vids:
            raise BundleError(f"{path.name} row {i}: vehicle_id {vid!r} not in vehicles (or use 'overflow')")
        try:
            if row.get("dispatch_minute") is not None:
                minute = float(row["dispatch_minute"])
            elif row.get("dispatched_at") is not None:
                if anchor is None:
                    raise BundleError(
                        f"{path.name} row {i}: dispatched_at needs orders given as created_at timestamps; "
                        "use dispatch_minute with minute-based orders"
                    )
                minute = (_to_utc_datetime(row["dispatched_at"]) - anchor).total_seconds() / 60.0
            else:
                raise BundleError(f"{path.name} row {i}: no dispatch time")
        except (TypeError, ValueError) as exc:
            raise BundleError(f"{path.name} row {i}: bad dispatch time ({exc})") from exc
        if not math.isfinite(minute) or minute < by_order[oid].created_minute - 1e-6:
            raise BundleError(f"{path.name} row {i}: order {oid} dispatched before it was created")
        out[oid] = LoggedDispatch(
            vehicle_id=vid, minute=round(minute, 4), delay=round(minute - by_order[oid].created_minute, 4)
        )
    return out


def _default_calendars() -> list[ResourceCalendar]:
    return [
        ResourceCalendar(calendar_id="cal_driver_day", shift_start_hour=6, shift_end_hour=22, max_continuous_hours=10.0),
        ResourceCalendar(calendar_id="cal_hub_shift", shift_start_hour=6, shift_end_hour=23, max_continuous_hours=12.0),
        ResourceCalendar(calendar_id="cal_standard", shift_start_hour=0, shift_end_hour=24, max_continuous_hours=24.0),
    ]


def _check_references(
    locations: list[Location], vehicles: list[Vehicle], skus: list[SKU], orders: list[Order], lanes: list[Lane]
) -> None:
    loc_ids = {loc.location_id for loc in locations}
    hubs = {loc.location_id for loc in locations if loc.location_type == LocationType.RETURN_HUB}
    sku_ids = {s.sku_id for s in skus}
    if len(loc_ids) != len(locations):
        raise BundleError("locations: duplicate location_id")
    if not hubs:
        raise BundleError("locations: need at least one row with location_type=return_hub")
    problems: list[str] = []
    for v in vehicles:
        if v.home_hub_id not in hubs:
            problems.append(f"vehicles: {v.vehicle_id} home_hub_id {v.home_hub_id!r} is not a return_hub")
    seen: set[str] = set()
    for o in orders:
        if o.order_id in seen:
            problems.append(f"orders: duplicate order_id {o.order_id}")
        seen.add(o.order_id)
        if o.origin_id not in loc_ids:
            problems.append(f"orders: {o.order_id} origin_id {o.origin_id!r} not in locations")
        if o.destination_hub_id not in hubs:
            problems.append(
                f"orders: {o.order_id} destination_hub_id {o.destination_hub_id!r} is not a return_hub "
                "(logsim simulates returns: pickup at origin_id, delivery to a hub)"
            )
        if o.sku_id not in sku_ids:
            problems.append(f"orders: {o.order_id} sku_id {o.sku_id!r} not in skus")
    for ln in lanes:
        if ln.origin_id not in loc_ids or ln.destination_id not in loc_ids:
            problems.append(f"lanes: {ln.lane_id} references an unknown location")
    if problems:
        more = f" (+{len(problems) - 10} more)" if len(problems) > 10 else ""
        raise BundleError("; ".join(problems[:10]) + more)


def load_bundle(bundle_dir: str | Path, dataset_id: str | None = None) -> tuple[NetworkDataset, BundleReport]:
    """Load and validate a customer bundle; raise :class:`BundleError` on the first real problem."""
    src = Path(bundle_dir)
    if not src.is_dir():
        raise BundleError(f"{src} is not a directory")
    missing = [t for t in REQUIRED_TABLES if _find_table(src, t) is None]
    if missing:
        raise BundleError(
            f"{src}: missing required table(s) {missing} (as .csv or .parquet). "
            "See docs/bring-your-own-data.md and examples/byod_template/."
        )

    def path(name: str) -> Path:
        p = _find_table(src, name)
        assert p is not None
        return p

    loaded = list(REQUIRED_TABLES)
    defaults: list[str] = []
    locations = _parse_models(path("locations"), Location)
    vehicles = _parse_models(path("vehicles"), Vehicle)
    skus = _parse_models(path("skus"), SKU)
    orders = _parse_orders(path("orders"))

    lanes: list[Lane] = []
    if (p := _find_table(src, "lanes")) is not None:
        lanes = _parse_models(p, Lane)
        loaded.append("lanes")
    else:
        defaults.append(
            "lanes: not provided, so distances are straight-line x 1.18 between location coordinates at 42 km/h"
        )

    drivers: list[Driver]
    if (p := _find_table(src, "drivers")) is not None:
        drivers = _parse_models(p, Driver)
        loaded.append("drivers")
    else:
        drivers = [
            Driver(driver_id=f"DRV-{v.vehicle_id}", assigned_vehicle_id=v.vehicle_id, max_shift_minutes=DEFAULT_SHIFT_MINUTES)
            for v in vehicles
        ]
        defaults.append(f"drivers: not provided, so one driver per vehicle with a {DEFAULT_SHIFT_MINUTES:.0f}-minute shift cap")

    calendars: list[ResourceCalendar]
    if (p := _find_table(src, "calendars")) is not None:
        calendars = _parse_models(p, ResourceCalendar)
        loaded.append("calendars")
    else:
        calendars = _default_calendars()
        defaults.append("calendars: not provided, so drivers work 06:00-22:00 and hubs 06:00-23:00, every day")

    hubs = [loc for loc in locations if loc.location_type == LocationType.RETURN_HUB]
    inventory: list[InventoryPosition]
    if (p := _find_table(src, "inventory")) is not None:
        inventory = _parse_models(p, InventoryPosition)
        loaded.append("inventory")
    else:
        inventory = [
            InventoryPosition(timestamp_minute=0.0, location_id=h.location_id, sku_id=s.sku_id,
                              on_hand_restock_units=30, refurb_kit_units=35, reorder_point=10)
            for h in hubs
            for s in skus
        ]
        defaults.append("inventory: not provided, so every hub starts with 30 units and 35 refurb kits per SKU")

    _check_references(locations, vehicles, skus, orders, lanes)
    cal_ids = {c.calendar_id for c in calendars}
    for v in vehicles:
        if v.calendar_id not in cal_ids:
            raise BundleError(f"vehicles: {v.vehicle_id} calendar_id {v.calendar_id!r} not in calendars")

    manifest: dict[str, Any] = {}
    if (src / "bundle.json").exists():
        try:
            manifest = json.loads((src / "bundle.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BundleError(f"bundle.json: not valid JSON ({exc})") from exc
        if not isinstance(manifest, dict):
            raise BundleError("bundle.json: must be a JSON object")
    synthetic = bool(manifest.get("synthetic", False))
    cost_rates = parse_cost_rates(manifest.get("cost_rates"))
    dispatch_log: dict[str, LoggedDispatch] = {}
    if (p := _find_table(src, "dispatch_log")) is not None:
        dispatch_log = _parse_dispatch_log(p, orders, vehicles, _orders_time_anchor(path("orders")))
        loaded.append("dispatch_log")
    if not cost_rates:
        defaults.append(
            "cost rates: not provided in bundle.json, so the simulator's assumed rates are used "
            "(see the penalty rates in the impact section)"
        )
    if synthetic:
        orders = [o.model_copy(update={"is_synthetic": True}) for o in orders]

    resolved_id = dataset_id or str(manifest.get("name") or src.name)
    payload = json.dumps({"dataset_id": resolved_id, "n_orders": len(orders)}, sort_keys=True)
    dataset = NetworkDataset(
        dataset_id=resolved_id,
        snapshot_id=hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
        is_synthetic=synthetic,
        generated_at=datetime.now(UTC),
        skus=skus,
        locations=locations,
        lanes=lanes,
        orders=orders,
        initial_inventory=inventory,
        vehicles=vehicles,
        drivers=drivers,
        pickers=[],
        robots=[],
        calendars=calendars,
        constraints=[],
    )
    report = BundleReport(
        source_dir=str(src),
        tables_loaded=loaded,
        defaults=defaults,
        counts={
            "orders": len(orders),
            "locations": len(locations),
            "return_hubs": len(hubs),
            "vehicles": len(vehicles),
            "skus": len(skus),
            "lanes": len(lanes),
        },
        dataset_sha256=dataset_content_sha256(dataset),
        order_span_minutes=max(o.promise_window_end_minute for o in orders),
        synthetic=synthetic,
        cost_rates=cost_rates,
        dispatch_log=dispatch_log,
    )
    return dataset, report


def export_bundle(dataset: NetworkDataset, out_dir: str | Path, with_optional: bool = False) -> Path:
    """Write a dataset as a CSV bundle in the documented format (used to build the example)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def dump(name: str, rows: list[BaseModel], drop: set[str] | None = None) -> None:
        records = [r.model_dump(mode="json", exclude=drop or set()) for r in rows]
        for rec in records:
            for k, v in list(rec.items()):
                if isinstance(v, (list, dict)):
                    raise BundleError(f"{name}.{k} is not a flat column")
                if v is None:
                    rec[k] = ""
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)

    dump("locations", list(dataset.locations))
    dump("vehicles", list(dataset.vehicles))
    dump("skus", list(dataset.skus))
    dump("orders", list(dataset.orders), drop={"is_synthetic"})
    if with_optional:
        dump("lanes", list(dataset.lanes))
        dump("drivers", list(dataset.drivers))
    return out


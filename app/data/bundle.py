"""Strict loader for a company's own network: a folder of CSV (or Parquet) tables.

The column names are the engine's own field names (see ``docs/bring-your-own-data.md``), so the
documented format and the code can't drift apart. Unlike the older demo loader in
``app/data/ingestion.py``, nothing is silently borrowed from the synthetic network:

* ``locations``, ``vehicles``, ``skus`` and ``orders`` are **required**;
* every optional table that is missing gets an explicit, named default that is reported in
  :class:`BundleReport` and printed at the top of the pilot report;
* unknown columns, dangling references and malformed values fail with the file and row.

``locations`` may give ``lat``/``lon`` (degrees) instead of ``x_km``/``y_km``; they are projected to
planar km around the centroid (see :func:`_project_lat_lon`).

An optional ``bundle.json`` may hold ``{"name": ..., "synthetic": true}``; data are treated as real
(``is_synthetic=False``) unless it says otherwise.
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
from app.data.normalization import dataset_content_sha256, normalize_orders_frame
from app.data.validation import validate_raw_order_rows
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
OPTIONAL_TABLES = ("lanes", "drivers", "calendars", "inventory")

# Order columns accepted in addition to the Order model's own fields (timestamps instead of minutes).
_ORDER_TIMESTAMP_COLUMNS = {"created_at", "available_at", "promise_at", "promise_date", "schema_version"}

DEFAULT_SHIFT_MINUTES = 540.0

EARTH_RADIUS_KM = 6371.0

M = TypeVar("M", bound=BaseModel)


class BundleError(ValueError):
    """A bundle that can't be evaluated; the message names the file and row."""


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": self.source_dir,
            "tables_loaded": self.tables_loaded,
            "defaults": self.defaults,
            "counts": self.counts,
            "dataset_sha256": self.dataset_sha256,
            "order_span_minutes": self.order_span_minutes,
            "synthetic": self.synthetic,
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


def _parse_models(
    path: Path,
    model: type[M],
    extra_ok: set[str] | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> list[M]:
    if rows is None:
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


def _project_lat_lon(name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace ``lat``/``lon`` with planar ``x_km``/``y_km``.

    Equirectangular projection around the centroid: ``x = R * dlon * cos(lat0)`` and
    ``y = R * dlat``, with the origin at the mean latitude and the (circular) mean longitude.
    Over a city or metro area the straight-line distances stay well within 1 % of haversine.
    """
    if not {"lat", "lon"} <= set(rows[0]):
        raise BundleError(f"{name}: lat and lon must be given together")
    points: list[tuple[float, float]] = []
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        # Empty x_km/y_km cells (e.g. from the blank template) count as absent.
        if row.get("x_km") is not None or row.get("y_km") is not None:
            raise BundleError(f"{name} row {i}: give either x_km/y_km or lat/lon, not both")
        try:
            lat, lon = float(row["lat"]), float(row["lon"])
        except (TypeError, ValueError):
            raise BundleError(f"{name} row {i} [lat/lon]: need numbers in degrees") from None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise BundleError(f"{name} row {i} [lat/lon]: ({lat}, {lon}) is out of range")
        points.append((lat, lon))
    lat0 = sum(lat for lat, _ in points) / len(points)
    lon0 = math.degrees(
        math.atan2(
            sum(math.sin(math.radians(lon)) for _, lon in points),
            sum(math.cos(math.radians(lon)) for _, lon in points),
        )
    )
    x_scale = EARTH_RADIUS_KM * math.cos(math.radians(lat0))
    out: list[dict[str, Any]] = []
    for row, (lat, lon) in zip(rows, points, strict=True):
        dlon = (lon - lon0 + 180.0) % 360.0 - 180.0  # shortest way round, also across 180 deg
        projected = {k: v for k, v in row.items() if k not in ("lat", "lon")}
        projected["x_km"] = x_scale * math.radians(dlon)
        projected["y_km"] = EARTH_RADIUS_KM * math.radians(lat - lat0)
        out.append(projected)
    return out


def _parse_locations(path: Path) -> list[Location]:
    """Locations with planar ``x_km``/``y_km``, or with ``lat``/``lon`` projected to km."""
    rows = _read_rows(path)
    if rows and {"lat", "lon"} & set(rows[0]):
        rows = _project_lat_lon(path.name, rows)
    return _parse_models(path, Location, rows=rows)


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
    locations = _parse_locations(path("locations"))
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
        manifest = json.loads((src / "bundle.json").read_text(encoding="utf-8"))
    synthetic = bool(manifest.get("synthetic", False))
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


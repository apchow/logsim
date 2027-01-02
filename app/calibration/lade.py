"""Calibrate logsim on LaDe-P, Cainiao's public last-mile parcel-pickup dataset (Jilin split).

What this module does, in order:

1. :func:`fetch` downloads one pinned parquet file of ``Cainiao-AI/LaDe-P`` from Hugging Face (fixed revision,
   size and SHA-256) into a local folder. The raw data is never committed to the repository.
2. :func:`select_slice` picks the busiest ``region_id``, the 28 consecutive days with the most pickups there, and
   at most :data:`MAX_COURIERS` couriers (the simulator's observation holds 30 vehicles).
3. :func:`actual_figures` measures, from the data alone and without the engine, the on-time pickup rate, pickups
   per courier-day and working span per courier-day.
4. :func:`fit_parameters` fits the courier travel speed from consecutive pickups and measures the time between
   pickups at the same place, which stands in for the stop time.
5. :func:`write_bundle` turns the slice into a logsim bundle (one courier = one vehicle, the area-of-interest
   centroids as customer zones, a hub at the centroid of the couriers' accept-time GPS points) with a
   ``dispatch_log.csv`` that records which courier took each parcel and when they accepted it.
6. :func:`simulate` replays that log with the ``history_replay`` policy over several seeds and measures the same
   three figures from the simulated event log, plus how faithfully the log was replayed.
7. :func:`render_page` writes ``docs/calibration/lade_jilin.md``: simulated next to actual, the gap, every
   assumption and every tuning change with its reason. ``logisticsbt calibrate-lade --check`` regenerates it
   and fails if the committed page differs.

LaDe-P is parcel *pickup* from senders, not e-commerce returns, and it records no disposition, so the
recovery-value side of logsim is not scored here. The page says so.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------------------------
# Pinned source
# --------------------------------------------------------------------------------------------------------------

DATASET_REPO = "Cainiao-AI/LaDe-P"
DATASET_REVISION = "f1ddd8dd163028dd5a8ab7d7c83b198ebd2f2167"
DATASET_FILE = "data/pickup_jl-00000-of-00001-9b430a56a935f284.parquet"
DATASET_SHA256 = "043bdc91ff0c5906ac810e6097407226bc2c51da68bda6f40727f57aaf2737f9"
DATASET_SIZE = 20_772_658
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}/{DATASET_FILE}"
DATASET_LICENSE = "Apache-2.0 (dataset card metadata; the card's prose also says it is for research purposes)"
CITY = "Jilin"

RAW_COLUMNS = (
    "order_id", "region_id", "city", "courier_id", "accept_time", "time_window_start", "time_window_end",
    "lng", "lat", "aoi_id", "aoi_type", "pickup_time", "pickup_gps_time", "pickup_gps_lng", "pickup_gps_lat",
    "accept_gps_time", "accept_gps_lng", "accept_gps_lat", "ds",
)

# --------------------------------------------------------------------------------------------------------------
# Assumptions (each one is printed on the calibration page)
# --------------------------------------------------------------------------------------------------------------

# The data's timestamps are "MM-DD HH:MM:SS" with no year. The year only fixes weekdays, which the bundle does
# not use (couriers are available every day), so any non-leap year gives the same bundle.
ASSUMED_YEAR = 2021
UTC_OFFSET = "+08:00"  # China Standard Time, no daylight saving
WINDOW_DAYS = 28
MAX_COURIERS = 30  # the simulator's observation holds at most 30 vehicles
DECISION_INTERVAL_MINUTES = 30.0
# A parcel accepted long before its window opens is given to its courier this many minutes before the window
# opens (one decision interval), not at the accept time. See the tuning log.
HOLD_LEAD_MINUTES = 30.0
MAX_VISIBLE_ORDERS = 1000  # most orders the replay sees at one decision (the simulator's upper limit)
SHORT_HOP_FLOOR_KM = 1.5  # without lanes the simulator counts any hop between two places as at least this
ROAD_CIRCUITY = 1.18  # the simulator's default road-over-straight-line factor when no lanes are given
ENGINE_STOP_MINUTES = 4.0 + 1.5 * 1  # the simulator's fixed loading dwell for a one-parcel stop
MAX_LEG_GAP_MINUTES = 30.0  # longer gaps between pickups are treated as idle time, not travel
MIN_SPEED_KMPH, MAX_SPEED_KMPH = 10.0, 60.0  # the simulator floors speed at 10 km/h
EARTH_RADIUS_KM = 6371.0088
DEFAULT_SEEDS = (101, 202, 303, 404, 505)
FIDELITY_BAR = 0.80
DRIVER_DAY_HOURS = (6.0, 22.0)  # the simulator's default driver calendar
DEFAULT_SHIFT_MINUTES = 540.0  # the simulator's default driver shift cap (app.data.bundle)
DRIVER_DAY_MINUTES = (DRIVER_DAY_HOURS[1] - DRIVER_DAY_HOURS[0]) * 60.0

# Two-wheeler courier (scooter with a top box). Assumed, not in the data.
VEHICLE: dict[str, Any] = {
    "capacity_kg": 60.0,
    "capacity_m3": 0.3,
    "capacity_units": 40,
    "hazmat_certified": False,
    "cost_per_hour": 0.0,
    "cost_per_km": 0.0,
    "emission_kg_co2_per_km": 0.03,
    "calendar_id": "cal_driver_day",
}
PARCEL_SKU: dict[str, Any] = {
    "sku_id": "PARCEL",
    "name": "Picked-up parcel (LaDe-P records no item details)",
    "category": "parcel",
    "unit_weight_kg": 1.0,
    "unit_volume_m3": 0.005,
    "unit_value_usd": 0.0,
    "recovery_value_usd": 0.0,
    "handling_class": "standard",
    "inspection_minutes": 1.0,
    "restockable": True,
    "refurbishable": False,
    "refurb_kit_sku_id": "",
}

ASSUMPTIONS: tuple[str, ...] = (
    "LaDe-P is parcel pickup from senders, not e-commerce returns. Each pickup becomes one logsim order that a "
    "courier collects at its area of interest (AOI) and brings to one hub.",
    "LaDe-P records no item condition or disposition, so recovery value, inspection and triage are not scored. "
    "Every order uses one placeholder SKU (1 kg, no value).",
    f"Timestamps have no year: {ASSUMED_YEAR} is assumed with UTC{UTC_OFFSET}. Minute 0 is local midnight of the "
    "first day of the window.",
    f"Slice: the busiest region_id in the {CITY} file, the {WINDOW_DAYS} consecutive days with the most pickups "
    f"there, and its {MAX_COURIERS} busiest couriers in those days (the simulator's limit on vehicles).",
    "Locations are projected from longitude and latitude to kilometres with an equirectangular projection "
    "around the centroid of the couriers' accept-time GPS points; that centroid is also the hub.",
    "Each AOI becomes one customer zone at the mean coordinates of its parcels.",
    "One courier is one vehicle: a two-wheeler with 40 parcels, 60 kg and 0.3 m3 of space (assumed), driving "
    "the simulator's default day (06:00 to 22:00) with a driver shift cap fitted from the data (see the tuning log), and based at the hub.",
    "The dispatch log gives each parcel to its real courier at the real accept time, the only assignment time "
    f"the data records, or {HOLD_LEAD_MINUTES:g} minutes before its window opens when that is later (see the "
    "tuning log). Replayed on time is measured against these logged times.",
    f"Roads are straight-line distance x {ROAD_CIRCUITY} (the simulator's default factor) between zone centres, "
    "given to the simulator as lanes between every pair of places. Travel speed is fitted from the data (see the "
    "tuning log).",
    f"The simulator loads a one-parcel stop in a fixed {ENGINE_STOP_MINUTES:g} minutes; this has no setting, so "
    "it is compared with the data, not tuned.",
    f"Decisions every {DECISION_INTERVAL_MINUTES:g} minutes, with up to {MAX_VISIBLE_ORDERS} orders visible to "
    "the replay at each one (the simulator's limit), more than the longest backlog in these runs.",
    "Rows without an accept or pickup time, with a pickup before the accept time, or with a window that ends "
    "before it starts are dropped and counted.",
)

TUNING_LOG: tuple[tuple[str, str], ...] = (
    (
        "Courier speed set to the speed fitted from the data, for every vehicle",
        "The simulator's travel time is distance over vehicle speed, and nothing else in the data says how "
        "fast couriers move.",
    ),
    (
        "Driver shift cap set from the data: the 95th percentile courier-day counted the way the simulator "
        "counts a driver's day, rounded up to 30 minutes, between 540 and 960 minutes",
        "The first replay on this data ran couriers out of driver hours while the real ones were still picking "
        "up: many real courier-days run longer than the simulator's default 540-minute shift from first pickup "
        "to last (the share is under How faithfully the record was replayed). The data's day runs from the first "
        "pickup to the last, but the simulator's driver hours also count the trip out from the hub, the trip "
        "back and unloading, so each real courier-day is counted with those added (at the fitted speed and the "
        "simulator's unloading time). With the cap from the first-to-last span alone (660 minutes), used up driver "
        "hours were behind 30 % of the remaining waits; with the hub trips counted they are behind none, and on "
        "the 5 seeds pickups by the end of the window rose from 95.4 % to 95.9 % and inside the window from "
        "68.4 % to 69.0 %. The 06:00 to 22:00 driver day already covered the real pickups, so it is kept.",
    ),
    (
        f"Orders visible to the replay at each decision raised from 50 to {MAX_VISIBLE_ORDERS} (the simulator's "
        "upper limit was raised from 50 for this)",
        "The policy sees only the most urgent orders across all couriers. With 50, the backlog was longer than "
        "that, so couriers who were free could not see their own parcels that were due; this was 91 % of all "
        "the waits in the first replay.",
    ),
    (
        "Distances given to the simulator as lanes between every pair of zones and the hub",
        f"Without lanes the simulator counts every hop as at least {SHORT_HOP_FLOOR_KM:g} km, and many hops here "
        "are shorter (the share is under Fitted and measured settings), so each stop cost travel time real "
        "couriers don't spend.",
    ),
    (
        "Couriers can add pickups to the round they are on (the simulator's `add_stops_to_routes_under_way` "
        "switch, off by default and on only here)",
        "Without it a courier out on a round can't take a new parcel until they are back at the hub and "
        "unloaded, which was most of the waits left after the two changes above. Real couriers add parcels to "
        "the round they are on. A parcel is only added if the longer round still fits the driver's shift.",
    ),
    (
        f"A parcel accepted long before its window opens is logged to its courier {HOLD_LEAD_MINUTES:g} minutes "
        "(one decision interval) before the window opens, not at the accept time",
        "With dispatch at the accept time, about half the simulated pickups came before the window opened, "
        "against about a quarter in the data: real couriers take a parcel early and collect it near its window "
        "(the median accept-to-pickup time is under Fitted and measured settings). On seeds 101 and 202, "
        "logging at the window start put 93 % of pickups inside the window, 30 minutes before it 69 % and 60 "
        "minutes before it 50 %, against 75 % in the data; any lead under 30 minutes gives the same as none, "
        "because decisions come every 30 minutes. 30 minutes came closest to the data; 60 minutes picked up "
        "slightly more by the end of the window (96.3 % against 95.5 %) but put only half inside it.",
    ),
)

# Changes measured on the same 5 seeds and not kept, so the page says what was tried. Against the settings
# above: 95.9 % picked up by the end of the window and 69.0 % inside it (real 99.9 % and 75.4 %).
TRIED_NOT_KEPT: tuple[tuple[str, str], ...] = (
    (
        "A courier already heading back to the hub turns round for a new pickup instead of finishing the trip back",
        "By the end of the window 96.2 %, inside it 67.5 %, and logged dispatches replayed on time rose from 84.0 % "
        "to 88.4 %. Parcels go out sooner, but more are collected before their window opens, so the in-window "
        "figure moves away from the data.",
    ),
    (
        "Parcels accepted long before their window logged earlier, by the hour the window opens: the lead is how "
        "far before the window the latest tenth of real early pickups came (54 to 123 minutes by hour)",
        "By the end of the window 93.9 %, inside it 55.9 %. Logging the 09:00 windows at their accept time instead "
        "gave 97.5 % and 60.7 %, with 48.7 % of those parcels collected early against 23.0 % in the data. The "
        "morning's late pickups don't come from the single release before 09:00: the 30-minute lead already "
        "collects about as many early (28.7 %) as the data.",
    ),
    (
        f"Courier speed below the simulator's {MIN_SPEED_KMPH:g} km/h floor, at the fitted 6.1 km/h (the shift "
        "cap counted again at that speed: 780 minutes)",
        "By the end of the window 93.3 %, inside it 72.4 %. The morning's pickups spread out like the data's (22.3 % "
        "of the 09:00 windows collected early against 23.0 %), but more are late (6.8 % against 4.6 %). The "
        "fitted speed likely includes deliveries the pickup file doesn't record, so the floor is kept.",
    ),
    (
        "Stop time set to the data's 7.0 minutes per pickup at one area of interest instead of the simulator's 5.5",
        "By the end of the window 91.3 %, inside it 68.0 %; together with the 6.1 km/h speed, 86.9 % and 68.9 %. "
        "Worse on both figures, so the simulator's stop time is kept.",
    ),
)

_TIME_COLUMNS = ("accept_time", "time_window_start", "time_window_end", "pickup_time")


class LadeError(RuntimeError):
    """The LaDe-P file could not be fetched, verified or converted."""


# --------------------------------------------------------------------------------------------------------------
# Fetch
# --------------------------------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / Path(DATASET_FILE).name


def verify_raw(path: Path, sha256: str = DATASET_SHA256) -> None:
    """Raise :class:`LadeError` unless ``path`` is the pinned file."""
    got = _sha256(path)
    if got != sha256:
        raise LadeError(f"{path} has SHA-256 {got}, expected the pinned {sha256}")


def fetch(data_dir: str | Path, url: str = DATASET_URL, sha256: str = DATASET_SHA256, timeout: float = 120.0) -> Path:
    """Download the pinned LaDe-P Jilin parquet into ``data_dir`` (reused if already there and verified)."""
    if urllib.parse.urlparse(url).scheme != "https":
        raise LadeError(f"Refusing to download {url}: only https URLs are fetched")
    dest = raw_path(data_dir)
    if dest.exists():
        verify_raw(dest, sha256)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    tmp = Path(tmp_name)
    try:
        with open(fd, "wb") as out:
            req = urllib.request.Request(url, headers={"User-Agent": "logsim-calibration"})
            # The scheme is checked to be https above, so file: and custom schemes cannot reach urlopen.
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310  # nosec B310
                shutil.copyfileobj(resp, out)
        verify_raw(tmp, sha256)
        tmp.replace(dest)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        raise LadeError(
            f"Could not download {url} ({exc}). Download it by hand into {dest.parent} and run again; "
            f"its SHA-256 must be {sha256}."
        ) from exc
    except LadeError:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a LaDe-P table (the pinned parquet, or a CSV with the same columns for tests)."""
    p = Path(path)
    df = pd.read_csv(p, dtype=str, keep_default_na=False) if p.suffix == ".csv" else pd.read_parquet(p)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise LadeError(f"{p.name}: missing LaDe-P column(s) {missing}")
    return df


# --------------------------------------------------------------------------------------------------------------
# Cleaning and slicing
# --------------------------------------------------------------------------------------------------------------


def parse_local_time(value: Any, year: int = ASSUMED_YEAR) -> datetime | None:
    """Parse LaDe's ``MM-DD HH:MM:SS`` (no year) as naive local time in ``year``; None for blanks."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        dt: datetime = value.to_pydatetime()
        return dt.replace(year=year, tzinfo=None)
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "nat"}:
        return None
    return datetime.strptime(f"{year}-{s}", "%Y-%m-%d %H:%M:%S")


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


@dataclass
class CleanStats:
    rows_in: int = 0
    dropped_no_time: int = 0
    dropped_pickup_before_accept: int = 0
    dropped_bad_window: int = 0
    rows_out: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def clean(raw: pd.DataFrame, year: int = ASSUMED_YEAR) -> tuple[pd.DataFrame, CleanStats]:
    """Parse times and coordinates; drop rows that can't become an order, counting why."""
    st = CleanStats(rows_in=len(raw))
    df = raw.copy()
    for col in _TIME_COLUMNS:
        df[col] = [parse_local_time(v, year) for v in df[col]]
    for col in ("lng", "lat", "pickup_gps_lng", "pickup_gps_lat", "accept_gps_lng", "accept_gps_lat"):
        df[col] = [_num(v) for v in df[col]]
    for col in ("order_id", "region_id", "courier_id", "aoi_id"):
        df[col] = df[col].astype(str).str.strip()
    no_time = df[list(_TIME_COLUMNS)].isna().any(axis=1) | df["lng"].isna() | df["lat"].isna()
    st.dropped_no_time = int(no_time.sum())
    df = df[~no_time]
    before = df["pickup_time"] < df["accept_time"]
    st.dropped_pickup_before_accept = int(before.sum())
    df = df[~before]
    bad = df["time_window_end"] < df["time_window_start"]
    st.dropped_bad_window = int(bad.sum())
    df = df[~bad]
    df = df.sort_values(["accept_time", "order_id"], kind="mergesort").reset_index(drop=True)
    st.rows_out = len(df)
    return df, st


@dataclass
class Slice:
    rows: pd.DataFrame
    region_id: str
    first_day: datetime
    days: int
    couriers_in_region_window: int
    couriers_kept: int
    pickups_in_region_window: int
    pickups_kept: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "first_day": self.first_day.date().isoformat(),
            "last_day": (self.first_day + timedelta(days=self.days - 1)).date().isoformat(),
            "days": self.days,
            "couriers_in_region_window": self.couriers_in_region_window,
            "couriers_kept": self.couriers_kept,
            "pickups_in_region_window": self.pickups_in_region_window,
            "pickups_kept": self.pickups_kept,
        }


def select_slice(
    df: pd.DataFrame, region_id: str | None = None, days: int = WINDOW_DAYS, max_couriers: int = MAX_COURIERS
) -> Slice:
    """Busiest region, then its busiest ``days``-day run (by accept day), then its busiest couriers."""
    if df.empty:
        raise LadeError("no usable rows")
    if region_id is None:
        counts = df.groupby("region_id").size()
        region_id = str(min(counts[counts == counts.max()].index, key=lambda r: (len(r), r)))
    reg = df[df["region_id"] == region_id]
    if reg.empty:
        raise LadeError(f"region_id {region_id!r} has no usable rows")
    day = reg["accept_time"].map(lambda t: t.replace(hour=0, minute=0, second=0, microsecond=0))
    per_day = day.value_counts()
    first, last = min(per_day.index), max(per_day.index)
    span = (last - first).days + 1
    n = min(days, span)
    best_start, best = first, -1
    for k in range(span - n + 1):
        start = first + timedelta(days=k)
        total = int(sum(per_day.get(start + timedelta(days=j), 0) for j in range(n)))
        if total > best:
            best_start, best = start, total
    end = best_start + timedelta(days=n)
    win = reg[(day >= best_start) & (day < end)]
    by_courier = win.groupby("courier_id").size().reset_index(name="n")
    by_courier = by_courier.sort_values(["n", "courier_id"], ascending=[False, True], kind="mergesort")
    keep = set(by_courier["courier_id"].head(max_couriers))
    rows = win[win["courier_id"].isin(keep)].reset_index(drop=True)
    return Slice(
        rows=rows,
        region_id=region_id,
        first_day=best_start,
        days=n,
        couriers_in_region_window=int(win["courier_id"].nunique()),
        couriers_kept=len(keep),
        pickups_in_region_window=len(win),
        pickups_kept=len(rows),
    )


# --------------------------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------------------------


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class Projection:
    """Equirectangular projection to kilometres around (lon0, lat0)."""

    lon0: float
    lat0: float

    def to_km(self, lon: float, lat: float) -> tuple[float, float]:
        x = math.radians(lon - self.lon0) * math.cos(math.radians(self.lat0)) * EARTH_RADIUS_KM
        y = math.radians(lat - self.lat0) * EARTH_RADIUS_KM
        return x, y


def hub_projection(rows: pd.DataFrame) -> Projection:
    """Centroid of the accept-time GPS points (parcel coordinates where a row has none)."""
    lon = rows["accept_gps_lng"].where(rows["accept_gps_lng"].notna(), rows["lng"]).astype(float)
    lat = rows["accept_gps_lat"].where(rows["accept_gps_lat"].notna(), rows["lat"]).astype(float)
    return Projection(lon0=float(lon.mean()), lat0=float(lat.mean()))


# --------------------------------------------------------------------------------------------------------------
# Actual figures and fitted parameters (no engine)
# --------------------------------------------------------------------------------------------------------------


def _minutes(t: datetime, anchor: datetime) -> float:
    return round((t - anchor).total_seconds() / 60.0, 4)


def _dist_summary(values: Iterable[float]) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p25": float("nan"), "p75": float("nan")}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
    }


def _day_figures(pickups: pd.DataFrame) -> dict[str, Any]:
    """Shared by actual and simulated: ``pickups`` has columns unit, minute, start, end (minutes)."""
    n = len(pickups)
    done = pickups[pickups["minute"].notna()]
    by_end = int((done["minute"] <= done["end"] + 1e-9).sum())
    inside = int(((done["minute"] >= done["start"] - 1e-9) & (done["minute"] <= done["end"] + 1e-9)).sum())
    day = (done["minute"] // 1440).astype(int)
    grp = done.assign(day=day).groupby(["unit", "day"])["minute"]
    return {
        "orders": n,
        "picked_up": len(done),
        "on_time_by_window_end": round(by_end / n, 4) if n else float("nan"),
        "inside_window": round(inside / n, 4) if n else float("nan"),
        "pickups_per_courier_day": _dist_summary(grp.size().to_numpy()),
        "span_minutes_per_courier_day": _dist_summary((grp.max() - grp.min()).to_numpy()),
    }


def actual_figures(sl: Slice) -> dict[str, Any]:
    """On-time pickup rate, pickups and working span per courier-day, straight from the data."""
    r = sl.rows
    anchor = sl.first_day
    pickups = pd.DataFrame({
        "unit": r["courier_id"],
        "minute": [_minutes(t, anchor) for t in r["pickup_time"]],
        "start": [_minutes(t, anchor) for t in r["time_window_start"]],
        "end": [_minutes(t, anchor) for t in r["time_window_end"]],
    })
    out = _day_figures(pickups)
    lag = [(p - a).total_seconds() / 60.0 for p, a in zip(r["pickup_time"], r["accept_time"], strict=True)]
    out["accept_to_pickup_minutes"] = _dist_summary(lag)
    hours = [t.hour + t.minute / 60.0 for t in r["pickup_time"]]
    out["pickups_outside_driver_day"] = round(
        sum(1 for h in hours if h < DRIVER_DAY_HOURS[0] or h >= DRIVER_DAY_HOURS[1]) / len(hours), 4
    ) if hours else float("nan")
    out["courier_days_over_shift_cap"] = _share_over(pickups, DEFAULT_SHIFT_MINUTES)
    return out


def _share_over(pickups: pd.DataFrame, cap: float) -> float:
    """Share of courier-days whose span from first to last pickup is longer than ``cap`` minutes."""
    p = pickups.dropna(subset=["minute"])
    if p.empty:
        return float("nan")
    day = (p["minute"] // 1440).astype(int)
    g = p.groupby([p["unit"], day])["minute"]
    span = g.max() - g.min()
    return round(float((span > cap).mean()), 4)


def _pickup_lonlat(row: Any) -> tuple[float, float]:
    if row.pickup_gps_lng is not None and row.pickup_gps_lat is not None and not (
        math.isnan(row.pickup_gps_lng) or math.isnan(row.pickup_gps_lat)
    ):
        return float(row.pickup_gps_lng), float(row.pickup_gps_lat)
    return float(row.lng), float(row.lat)


def fit_parameters(sl: Slice) -> dict[str, Any]:
    """Courier speed from consecutive pickups at different AOIs; same-AOI gaps as the measured stop time.

    Speed of a leg = road distance (straight line x circuity) over (gap - the simulator's stop time), using only
    gaps of at most :data:`MAX_LEG_GAP_MINUTES` (longer ones hold idle time). The median leg speed, clipped to
    the simulator's range, becomes every vehicle's speed.
    """
    r = sl.rows.sort_values(["courier_id", "pickup_time", "order_id"], kind="mergesort")
    speeds: list[float] = []
    same_aoi_gaps: list[float] = []
    prev: Any = None
    for row in r.itertuples(index=False):
        if prev is not None and prev.courier_id == row.courier_id and prev.pickup_time.date() == row.pickup_time.date():
            gap = (row.pickup_time - prev.pickup_time).total_seconds() / 60.0
            if 0 < gap <= MAX_LEG_GAP_MINUTES:
                if row.aoi_id == prev.aoi_id:
                    same_aoi_gaps.append(gap)
                elif gap > ENGINE_STOP_MINUTES + 1.0:
                    (lo1, la1), (lo2, la2) = _pickup_lonlat(prev), _pickup_lonlat(row)
                    km = haversine_km(lo1, la1, lo2, la2) * ROAD_CIRCUITY
                    if km >= 0.05:
                        speeds.append(km / ((gap - ENGINE_STOP_MINUTES) / 60.0))
        prev = row
    raw_speed = float(np.median(speeds)) if speeds else float("nan")
    fitted = MIN_SPEED_KMPH if math.isnan(raw_speed) else min(MAX_SPEED_KMPH, max(MIN_SPEED_KMPH, raw_speed))
    spans = _courier_day_spans(sl)
    on_duty = _courier_day_on_duty_minutes(sl, fitted)
    return {
        "shift_span_p95_minutes": round(float(np.percentile(spans, 95)), 4) if spans else float("nan"),
        "shift_on_duty_p95_minutes": round(float(np.percentile(on_duty, 95)), 4) if on_duty else float("nan"),
        "shift_cap_minutes": shift_cap_minutes(on_duty),
        "speed_legs": len(speeds),
        "speed_median_kmph": round(raw_speed, 4),
        "speed_p25_kmph": round(float(np.percentile(speeds, 25)), 4) if speeds else float("nan"),
        "speed_p75_kmph": round(float(np.percentile(speeds, 75)), 4) if speeds else float("nan"),
        "speed_fitted_kmph": round(fitted, 2),
        "speed_clipped": bool(not math.isnan(raw_speed) and fitted != round(raw_speed, 2) and fitted in (MIN_SPEED_KMPH, MAX_SPEED_KMPH)),
        "same_aoi_gap_minutes": _dist_summary(same_aoi_gaps),
        "engine_stop_minutes": ENGINE_STOP_MINUTES,
    }


def _courier_day_spans(sl: Slice) -> list[float]:
    """Minutes from each courier-day's first pickup to its last."""
    r = sl.rows
    day = [t.date() for t in r["pickup_time"]]
    mins = [_minutes(t, sl.first_day) for t in r["pickup_time"]]
    g = pd.DataFrame({"c": r["courier_id"].astype(str).to_numpy(), "d": day, "m": mins}).groupby(["c", "d"])["m"]
    return [float(x) for x in (g.max() - g.min())]


def _courier_day_on_duty_minutes(sl: Slice, speed_kmph: float) -> list[float]:
    """Each courier-day as the simulator counts a driver's day: the span from first pickup to last, plus the
    trip from the hub to the first pickup's zone and from the last pickup's zone back, at ``speed_kmph`` over
    the same road distances the bundle gives the simulator, plus one unload of the day's parcels at the
    simulator's fixed unloading time (6 minutes plus 2 per parcel).

    The data's span starts at the first pickup and ends at the last; the simulator's driver hours also count
    the time getting there from the hub, coming back and unloading, which the data does not record.
    """
    r = sl.rows
    proj = hub_projection(r)
    aoi = r.groupby("aoi_id", sort=True)[["lng", "lat"]].mean()
    to_hub_min: dict[Any, float] = {}
    for aoi_id, ll in aoi.iterrows():
        x, y = proj.to_km(float(ll["lng"]), float(ll["lat"]))
        to_hub_min[aoi_id] = math.hypot(x, y) * ROAD_CIRCUITY / speed_kmph * 60.0
    g = pd.DataFrame({
        "c": r["courier_id"].astype(str).to_numpy(),
        "d": [t.date() for t in r["pickup_time"]],
        "m": [_minutes(t, sl.first_day) for t in r["pickup_time"]],
        "a": r["aoi_id"].to_numpy(),
        "o": r["order_id"].astype(str).to_numpy(),
    }).sort_values(["c", "d", "m", "o"], kind="mergesort").groupby(["c", "d"], sort=True)
    out: list[float] = []
    for _, day in g:
        span = float(day["m"].iloc[-1] - day["m"].iloc[0])
        legs = to_hub_min[day["a"].iloc[0]] + to_hub_min[day["a"].iloc[-1]]
        out.append(span + legs + 6.0 + 2.0 * len(day))
    return out


def shift_cap_minutes(spans: list[float]) -> float:
    """Driver shift cap: the 95th percentile courier-day (as the simulator counts it, see
    :func:`_courier_day_on_duty_minutes`) rounded up to 30 minutes, kept between the simulator's default (540)
    and its 06:00 to 22:00 driver day (960)."""
    if not spans:
        return DEFAULT_SHIFT_MINUTES
    p95 = float(np.percentile(spans, 95))
    return float(min(DRIVER_DAY_MINUTES, max(DEFAULT_SHIFT_MINUTES, math.ceil(p95 / 30.0) * 30.0)))


# --------------------------------------------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------------------------------------------


def _fmt(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".") if x != 0 else "0"


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    pd.DataFrame(rows, columns=header).to_csv(path, index=False, lineterminator="\n")


def write_bundle(sl: Slice, speed_kmph: float, out_dir: str | Path,
                 shift_minutes: float = DEFAULT_SHIFT_MINUTES,
                 hold_lead_minutes: float | None = HOLD_LEAD_MINUTES) -> dict[str, Any]:
    """Write the slice as a logsim bundle with a dispatch log; return what was written.

    Each parcel is logged to its real courier at the real accept time or, when that is earlier,
    ``hold_lead_minutes`` before its window opens. ``None`` logs every parcel at its accept time.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r = sl.rows
    proj = hub_projection(r)
    anchor = sl.first_day
    hub_id = f"HUB-R{sl.region_id}"

    aoi = r.groupby("aoi_id", sort=True)[["lng", "lat"]].mean()
    loc_rows: list[list[Any]] = [[hub_id, f"Region {sl.region_id} hub", "return_hub", "0", "0", 4, 4, 0, 100000,
                                  "cal_hub_shift"]]
    points: dict[str, tuple[float, float]] = {hub_id: (0.0, 0.0)}
    for aoi_id, ll in aoi.iterrows():
        x, y = proj.to_km(float(ll["lng"]), float(ll["lat"]))
        points[f"AOI-{aoi_id}"] = (round(x, 4), round(y, 4))
        loc_rows.append([f"AOI-{aoi_id}", f"AOI {aoi_id}", "customer_zone", _fmt(round(x, 4)), _fmt(round(y, 4)),
                         0, 0, 0, 0, "cal_standard"])
    _write_csv(out / "locations.csv", ["location_id", "name", "location_type", "x_km", "y_km", "dock_count",
               "inspection_bays", "robot_units", "storage_capacity_units", "calendar_id"], loc_rows)

    couriers = sorted(r["courier_id"].unique(), key=lambda c: (len(c), c))
    _write_csv(out / "vehicles.csv", ["vehicle_id", "home_hub_id", "capacity_kg", "capacity_m3", "capacity_units",
               "hazmat_certified", "speed_kmph", "cost_per_hour", "cost_per_km", "emission_kg_co2_per_km",
               "calendar_id"],
               [[f"C{c}", hub_id, _fmt(VEHICLE["capacity_kg"]), _fmt(VEHICLE["capacity_m3"]), VEHICLE["capacity_units"],
                 VEHICLE["hazmat_certified"], _fmt(speed_kmph), _fmt(VEHICLE["cost_per_hour"]),
                 _fmt(VEHICLE["cost_per_km"]), _fmt(VEHICLE["emission_kg_co2_per_km"]), VEHICLE["calendar_id"]]
                for c in couriers])
    _write_csv(out / "skus.csv", list(PARCEL_SKU), [[_fmt(v) if isinstance(v, float) else v
                                                    for v in PARCEL_SKU.values()]])

    order_rows: list[list[Any]] = []
    log_rows: list[list[Any]] = []
    held = 0
    for row in r.itertuples(index=False):
        oid = f"P{row.order_id}"
        created = _minutes(row.accept_time, anchor)
        start = _minutes(row.time_window_start, anchor)
        end = _minutes(row.time_window_end, anchor)
        order_rows.append([oid, "PARCEL", 1, f"AOI-{row.aoi_id}", hub_id, _fmt(created), _fmt(max(0.0, start)),
                           _fmt(max(0.0, end, start)), "parcel_pickup", "sealed_parcel", 1])
        dispatch = created if hold_lead_minutes is None else max(created, start - hold_lead_minutes)
        held += dispatch > created
        log_rows.append([oid, f"C{row.courier_id}", _fmt(dispatch)])
    _write_csv(out / "orders.csv", ["order_id", "sku_id", "quantity", "origin_id", "destination_hub_id",
               "created_minute", "promise_window_start_minute", "promise_window_end_minute", "return_reason",
               "reported_condition", "priority"], order_rows)
    _write_csv(out / "drivers.csv", ["driver_id", "assigned_vehicle_id", "max_shift_minutes", "calendar_id"],
               [[f"DRV-C{c}", f"C{c}", _fmt(shift_minutes), "cal_driver_day"] for c in couriers])
    lane_rows: list[list[Any]] = []
    lane_km: list[float] = []
    ids = sorted(points)
    for a in ids:
        for b in ids:
            if a == b:
                continue
            km = round(math.hypot(points[a][0] - points[b][0], points[a][1] - points[b][1]) * ROAD_CIRCUITY, 3)
            lane_km.append(km)
            lane_rows.append([f"L-{a}-{b}", a, b, _fmt(km), _fmt(round(km / speed_kmph * 60.0, 3)), "0"])
    _write_csv(out / "lanes.csv", ["lane_id", "origin_id", "destination_id", "distance_km",
               "base_transit_minutes", "cost_per_km"], lane_rows)
    _write_csv(out / "dispatch_log.csv", ["order_id", "vehicle_id", "dispatch_minute"], log_rows)
    manifest = {
        "name": f"lade_p_jilin_region{sl.region_id}",
        "synthetic": False,
        "source": {"repo": DATASET_REPO, "revision": DATASET_REVISION, "file": DATASET_FILE,
                   "sha256": DATASET_SHA256, "license": DATASET_LICENSE},
        "slice": sl.as_dict(),
        "projection": {"lon0": round(proj.lon0, 6), "lat0": round(proj.lat0, 6), "method": "equirectangular"},
        "time": {"assumed_year": ASSUMED_YEAR, "utc_offset": UTC_OFFSET,
                 "minute_zero": anchor.isoformat() + UTC_OFFSET},
        "speed_kmph": speed_kmph,
        "assumptions": list(ASSUMPTIONS),
    }
    (out / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    arr = np.asarray(lane_km, dtype=float)
    return {"hub_id": hub_id, "zones": len(aoi), "vehicles": len(couriers), "orders": len(order_rows),
            "held_until_window": held, "hold_lead_minutes": hold_lead_minutes,
            "lanes": len(lane_rows),
            "lane_km_median": round(float(np.median(arr)), 3) if arr.size else float("nan"),
            "lanes_under_hop_floor": round(float((arr < SHORT_HOP_FLOOR_KM).mean()), 4) if arr.size else float("nan"),
            "projection": manifest["projection"]}


# --------------------------------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------------------------------


def simulated_pickups(events: pd.DataFrame, orders: pd.DataFrame, stop_minutes: float = ENGINE_STOP_MINUTES) -> pd.DataFrame:
    """Pickup minute of every order in one simulated run, read from its event log.

    ``events`` needs event_type, timestamp_minute, location_id, order_id, resource_id; ``orders`` needs
    order_id, origin_id, promise_window_start_minute, promise_window_end_minute. An order's pickup is the
    first arrival of its vehicle at the order's zone at or after the order was dispatched, plus the stop time
    (orders at the same zone in one tour share that arrival; the few minutes between them are ignored).
    Orders never dispatched have no pickup minute.
    """
    disp = events[events["event_type"] == "shipment_dispatched"]
    arr = events[(events["event_type"] == "vehicle_arrived") & events["order_id"].notna()]
    arrivals: dict[tuple[str, str], list[float]] = {}
    for veh, loc, t in zip(arr["resource_id"], arr["location_id"], arr["timestamp_minute"], strict=True):
        arrivals.setdefault((str(veh), str(loc)), []).append(float(t))
    for v in arrivals.values():
        v.sort()
    dispatched = {str(o): (str(v), float(t)) for o, v, t in zip(disp["order_id"], disp["resource_id"],
                                                                 disp["timestamp_minute"], strict=True)}
    minute: list[float | None] = []
    unit: list[str | None] = []
    for oid, origin in zip(orders["order_id"], orders["origin_id"], strict=True):
        d = dispatched.get(str(oid))
        if d is None:
            minute.append(None)
            unit.append(None)
            continue
        times = arrivals.get((d[0], str(origin)), [])
        i = bisect.bisect_left(times, d[1] - 1e-9)
        minute.append(round(times[i] + stop_minutes, 4) if i < len(times) else None)
        unit.append(d[0])
    return pd.DataFrame({
        "unit": unit,
        "minute": pd.array(minute, dtype="Float64").astype(float),
        "start": orders["promise_window_start_minute"].astype(float).to_numpy(),
        "end": orders["promise_window_end_minute"].astype(float).to_numpy(),
    })


WAIT_REASONS = (
    ("beyond_visible", "the backlog was longer than the orders the policy can see, and it was not among them"),
    ("not_released", "the simulator had not released the order yet (it is created at the decision itself)"),
    ("courier_out", "the courier was still out on an earlier trip"),
    ("off_shift", "it was outside the courier's 06:00 to 22:00 day"),
    ("out_of_hours", "the courier had used up the day's driver hours"),
    ("trip_too_long", "the trip would have run past the driver's hours or the courier was full"),
)


def _diagnosed_replay(log: dict[str, Any], interval: float) -> Any:
    """``history_replay`` that also counts, at every decision, why each logged parcel that was due still waited.

    The count is in parcel-decisions: a parcel that waits through three decisions counts three times. Dispatching
    is unchanged, so the run is the same as plain ``history_replay`` on the same seed.
    """
    from app.policies.rules.history import HistoryReplayPolicy

    class DiagnosedReplay(HistoryReplayPolicy):
        def reset(self, seed: int | None = None) -> None:
            super().reset(seed)
            self.waits = {k: 0 for k, _ in WAIT_REASONS}
            self.waits_hidden_courier_free = 0
            self.max_backlog = 0

        def select_action(self, observation: np.ndarray, info: dict[str, Any]) -> np.ndarray:
            ctx = info["context"]
            action = super().select_action(observation, info)
            now = ctx.timestamp_minute
            self.max_backlog = max(self.max_backlog, ctx.total_pending_backlog)
            visible = {o.order_id for o in ctx.visible_orders}
            vehicles = {v.vehicle_id: v for v in ctx.vehicles}
            day_hour = (now % 1440) / 60.0
            for oid, entry in self.log.items():
                if oid in self._dispatched or entry.minute > now + 1e-9:
                    continue
                if oid not in visible:
                    over = ctx.total_pending_backlog > len(ctx.visible_orders)
                    self.waits["beyond_visible" if over else "not_released"] += 1
                    v = vehicles.get(entry.vehicle_id)
                    if over and v is not None and v.available:
                        self.waits_hidden_courier_free += 1
                    continue
                v = vehicles.get(entry.vehicle_id)
                if v is None:
                    continue
                if v.available:
                    self.waits["trip_too_long"] += 1
                elif v.remaining_shift_minutes <= 15.0:
                    self.waits["out_of_hours"] += 1
                elif day_hour < DRIVER_DAY_HOURS[0] or day_hour >= DRIVER_DAY_HOURS[1]:
                    self.waits["off_shift"] += 1
                else:
                    self.waits["courier_out"] += 1
            return action

    return DiagnosedReplay(log, interval)


@dataclass
class SimResult:
    per_seed: list[dict[str, Any]] = field(default_factory=list)
    fidelity: dict[str, int] = field(default_factory=dict)
    waits: dict[str, int] = field(default_factory=dict)
    horizon_minutes: float = 0.0


def simulate(bundle_dir: Path, seeds: tuple[int, ...], work_dir: Path,
             max_visible: int = MAX_VISIBLE_ORDERS, add_stops: bool = True,
             heading_back: bool = False) -> SimResult:
    """Replay the bundle's dispatch log with ``history_replay`` on each seed and measure the three figures."""
    from app.data.bundle import load_bundle
    from app.experiments.benchmark import bench_settings
    from app.experiments.evaluate import adapt_scenarios, auto_horizon
    from app.experiments.runner import run_single_episode

    ds, report = load_bundle(bundle_dir)
    horizon = auto_horizon(report)
    scenario = adapt_scenarios(("baseline_normal",), ds, horizon).scenarios[0]
    settings, _ = bench_settings(work_dir)
    settings = settings.model_copy(update={"simulation": settings.simulation.model_copy(update={
        "horizon_minutes": horizon,
        "decision_interval_minutes": DECISION_INTERVAL_MINUTES,
        "max_visible_orders": max_visible,
        "add_stops_to_routes_under_way": add_stops,
        "add_stops_while_heading_back": add_stops and heading_back,
        "max_vehicles_in_obs": MAX_COURIERS,
    })})
    orders = pd.DataFrame([o.model_dump(include={"order_id", "origin_id", "promise_window_start_minute",
                                                 "promise_window_end_minute"}) for o in ds.orders])
    res = SimResult(horizon_minutes=horizon)
    for seed in seeds:
        policy = _diagnosed_replay(report.dispatch_log, DECISION_INTERVAL_MINUTES)
        run_single_episode(dataset=ds, scenario=scenario, policy=policy, seed=seed, settings=settings,
                           experiment_name="lade_calibration", registry=None, persist_events_to_db=False)
        ev_path = (work_dir / "events" / f"scenario_id={scenario.scenario_id}" / f"policy_id={policy.policy_id}"
                   / f"seed={seed}" / "events.parquet")
        events = pd.read_parquet(ev_path, columns=["event_type", "timestamp_minute", "location_id", "order_id",
                                                   "resource_id"])
        figs = _day_figures(simulated_pickups(events, orders))
        figs["seed"] = seed
        fid = policy.fidelity()
        figs["fidelity"] = fid
        figs["max_backlog"] = int(policy.max_backlog)
        figs["hidden_while_courier_free"] = int(policy.waits_hidden_courier_free)
        res.per_seed.append(figs)
        for k, v in fid.items():
            res.fidelity[k] = res.fidelity.get(k, 0) + int(v)
        for k, v in policy.waits.items():
            res.waits[k] = res.waits.get(k, 0) + int(v)
    return res


def _mean_ci(values: list[float]) -> dict[str, float]:
    from scipy import stats

    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    half = float(stats.t.ppf(0.975, df=len(arr) - 1) * arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("nan")
    return {"mean": round(mean, 4), "ci95_half_width": round(half, 4)}


COMPARED = (
    ("on_time_by_window_end", "Picked up by the end of the window", "share"),
    ("inside_window", "Picked up inside the window", "share"),
    ("pickups_per_courier_day.mean", "Pickups per courier-day (mean)", "count"),
    ("pickups_per_courier_day.median", "Pickups per courier-day (median)", "count"),
    ("span_minutes_per_courier_day.mean", "Working span per courier-day, minutes (mean)", "minutes"),
    ("span_minutes_per_courier_day.median", "Working span per courier-day, minutes (median)", "minutes"),
)


def _get(d: dict[str, Any], dotted: str) -> float:
    cur: Any = d
    for part in dotted.split("."):
        cur = cur[part]
    return float(cur)


def compare(actual: dict[str, Any], sim: SimResult) -> list[dict[str, Any]]:
    rows = []
    for key, label, kind in COMPARED:
        a = _get(actual, key)
        s = _mean_ci([_get(p, key) for p in sim.per_seed])
        rows.append({"metric": key, "label": label, "kind": kind, "actual": round(a, 4), "simulated": s,
                     "gap": round(s["mean"] - a, 4)})
    return rows


def run_calibration(raw_file: Path, work_dir: Path, seeds: tuple[int, ...] = DEFAULT_SEEDS,
                    region_id: str | None = None) -> dict[str, Any]:
    """Everything from the raw file to the result dictionary the page is rendered from."""
    raw = load_raw(raw_file)
    df, stats = clean(raw)
    sl = select_slice(df, region_id=region_id)
    actual = actual_figures(sl)
    fit = fit_parameters(sl)
    bundle_dir = work_dir / "bundle"
    written = write_bundle(sl, fit["speed_fitted_kmph"], bundle_dir, fit["shift_cap_minutes"])
    sim = simulate(bundle_dir, seeds, work_dir / "runs")
    fid = sim.fidelity
    share = fid["replayed_on_time"] / fid["logged"] if fid.get("logged") else float("nan")
    return {
        "source": {"repo": DATASET_REPO, "revision": DATASET_REVISION, "file": DATASET_FILE,
                   "sha256": DATASET_SHA256, "size_bytes": DATASET_SIZE, "license": DATASET_LICENSE},
        "cleaning": stats.as_dict(),
        "slice": sl.as_dict(),
        "bundle": written,
        "fitted": fit,
        "actual": actual,
        "simulation": {
            "seeds": list(seeds),
            "policy": "history_replay",
            "scenario": "baseline_normal",
            "horizon_minutes": sim.horizon_minutes,
            "decision_interval_minutes": DECISION_INTERVAL_MINUTES,
            "max_visible_orders": MAX_VISIBLE_ORDERS,
            "max_backlog": max((int(p.get("max_backlog", 0)) for p in sim.per_seed), default=0),
            "per_seed": sim.per_seed,
        },
        "fidelity": {**fid, "replayed_on_time_share": round(share, 4), "bar": FIDELITY_BAR,
                     "meets_bar": bool(share >= FIDELITY_BAR)},
        "waits": sim.waits,
        "comparison": compare(actual, sim),
        "assumptions": list(ASSUMPTIONS),
        "tuning_log": [{"change": c, "reason": r} for c, r in TUNING_LOG],
        "tried_not_kept": [{"change": c, "result": r} for c, r in TRIED_NOT_KEPT],
    }


# --------------------------------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------------------------------


def _show(x: float, kind: str) -> str:
    if isinstance(x, float) and math.isnan(x):
        return "n/a"
    if kind == "share":
        return f"{100 * x:.1f} %"
    if kind == "count":
        return f"{x:.2f}"
    return f"{x:.1f}"


def _show_ci(s: dict[str, float], kind: str) -> str:
    half = s["ci95_half_width"]
    if math.isnan(half):
        return _show(s["mean"], kind)
    return f"{_show(s['mean'], kind)} ± {_show(half, kind)}"


def _show_gap(x: float, kind: str) -> str:
    if kind == "share":
        return f"{100 * x:+.1f} pts"
    return f"{x:+.2f}" if kind == "count" else f"{x:+.1f}"


def render_page(res: dict[str, Any]) -> str:
    sl, fid, fit, act, cl = res["slice"], res["fidelity"], res["fitted"], res["actual"], res["cleaning"]
    sim = res["simulation"]
    share = fid["replayed_on_time_share"]
    lines = [
        "# Calibration on real data: LaDe-P, Jilin",
        "",
        "<!-- Generated by `uv run logisticsbt calibrate-lade`; do not edit by hand. "
        "`uv run logisticsbt calibrate-lade --check` regenerates it and fails if it differs. -->",
        "",
        "This page compares logsim with one real dataset: parcel pickups by Cainiao couriers in Jilin, China, from "
        "the public LaDe-P dataset. It is **parcel pickup from senders, not e-commerce returns**, and it records no "
        "item condition, so only the pickup side of logsim (dispatch, travel, stops, driver days) is compared here. "
        "Recovery value and triage are not scored.",
        "",
        "## Source",
        "",
        f"- Dataset: `{res['source']['repo']}` on Hugging Face, revision `{res['source']['revision']}`",
        f"- File: `{res['source']['file']}` ({res['source']['size_bytes']:,} bytes), "
        f"SHA-256 `{res['source']['sha256']}`",
        f"- Licence: {res['source']['license']}",
        "- The raw file is not in this repository; `logisticsbt calibrate-lade` downloads and checks it.",
        "",
        "## Slice",
        "",
        f"- Rows in the file: {cl['rows_in']:,}. Dropped: {cl['dropped_no_time']:,} without an accept time, pickup "
        f"time, window or coordinates; {cl['dropped_pickup_before_accept']:,} picked up before they were accepted; "
        f"{cl['dropped_bad_window']:,} whose window ends before it starts.",
        f"- Region `{sl['region_id']}` (the busiest), {sl['first_day']} to {sl['last_day']} ({sl['days']} days, "
        f"year assumed), {sl['pickups_in_region_window']:,} pickups by {sl['couriers_in_region_window']} couriers.",
        f"- Kept: the {sl['couriers_kept']} busiest couriers, {sl['pickups_kept']:,} pickups "
        f"({100 * sl['pickups_kept'] / max(1, sl['pickups_in_region_window']):.1f} % of the region's pickups in "
        "those days).",
        f"- Bundle: {res['bundle']['zones']} customer zones (areas of interest), {res['bundle']['vehicles']} "
        f"couriers, {res['bundle']['orders']:,} orders, one hub.",
        "",
        "## Simulated against actual",
        "",
        f"Actual figures are measured from the data without the simulator. Simulated figures replay the real "
        f"courier assignments with the `history_replay` policy on {len(sim['seeds'])} seeds "
        f"({', '.join(str(s) for s in sim['seeds'])}); each is the mean across seeds with its 95 % interval. "
        "A courier-day is one courier on one day with at least one pickup; its working span is the time from its "
        "first pickup to its last.",
        "",
        "| Figure | Actual | Simulated | Gap (simulated - actual) |",
        "|---|---:|---:|---:|",
    ]
    for row in res["comparison"]:
        lines.append(f"| {row['label']} | {_show(row['actual'], row['kind'])} | "
                     f"{_show_ci(row['simulated'], row['kind'])} | {_show_gap(row['gap'], row['kind'])} |")
    lag = act["accept_to_pickup_minutes"]
    lines += [
        "",
        f"In the data, a courier picks a parcel up a median {lag['median']:.0f} minutes after accepting it "
        f"(middle half {lag['p25']:.0f} to {lag['p75']:.0f} minutes). In the simulation the parcel is handed to "
        "the courier at the first decision after it is accepted, so how soon the simulated courier gets there "
        "depends on whether they are free, the travel time and the stop time.",
        "",
        "## How faithfully the record was replayed",
        "",
        f"Over all seeds, {fid['replayed_on_time']:,} of {fid['logged']:,} logged dispatches "
        f"({100 * share:.1f} %) were reproduced within one decision interval "
        f"({sim['decision_interval_minutes']:g} minutes), {fid['replayed_late']:,} later and "
        f"{fid['not_replayed']:,} never. The policy tried and was refused {fid['blocked_attempts']:,} times "
        "(courier still out, over capacity or out of driver hours).",
        "",
    ]
    if fid["meets_bar"]:
        lines.append(f"This meets the {100 * fid['bar']:.0f} % bar the plan set for a faithful replay.")
    else:
        lines.append(
            f"**This is below the {100 * fid['bar']:.0f} % bar the plan set for a faithful replay.** Only the "
            "settings in the tuning log were changed. The table below shows why the rest of the parcels waited."
        )
    waits = res.get("waits", {})
    total = sum(waits.values())
    if total:
        lines += [
            "",
            "Why parcels waited past their logged dispatch time, counted at every decision a parcel was due and "
            f"still waiting ({total:,} parcel-decisions over all seeds):",
            "",
            "| Reason | Parcel-decisions | Share |",
            "|---|---:|---:|",
        ]
        for key, label in WAIT_REASONS:
            n = waits.get(key, 0)
            lines.append(f"| {label[0].upper()}{label[1:]} | {n:,} | {100 * n / total:.1f} % |")
    top = max(WAIT_REASONS, key=lambda kv: waits.get(kv[0], 0))[0] if total else ""
    if top == "courier_out":
        lines += [
            "",
            "Most waits left were a courier out on a round that could not take the parcel: the round was "
            "already heading back to the hub, or adding the stop would have run past the driver's shift.",
        ]
    lines += [
        "",
        f"The longest backlog at any decision was {sim.get('max_backlog', 0):,} orders; the replay could see up "
        f"to {sim['max_visible_orders']:,}.",
    ]
    lines += [
        "",
        f"In the data, {100 * act['pickups_outside_driver_day']:.1f} % of pickups fall outside the simulator's "
        f"06:00 to 22:00 driver day, and {100 * act['courier_days_over_shift_cap']:.1f} % of courier-days run "
        f"longer than its {DEFAULT_SHIFT_MINUTES:.0f}-minute driver shift from first pickup to last.",
    ]
    lines += [
        "",
        "## Fitted and measured settings",
        "",
        f"- Courier speed: median {_show(fit['speed_median_kmph'], 'minutes')} km/h over "
        f"{fit['speed_legs']:,} legs between pickups at different areas of interest at most "
        f"{MAX_LEG_GAP_MINUTES:g} minutes apart (middle half {_show(fit['speed_p25_kmph'], 'minutes')} to "
        f"{_show(fit['speed_p75_kmph'], 'minutes')} km/h). Set to **{fit['speed_fitted_kmph']:g} km/h**"
        + (" (clipped to the simulator's range)" if fit["speed_clipped"] else "") + ".",
        f"- Time between two pickups at the same area of interest: median "
        f"{_show(fit['same_aoi_gap_minutes']['median'], 'minutes')} minutes over "
        f"{fit['same_aoi_gap_minutes']['n']:,} pairs; the simulator uses a fixed {fit['engine_stop_minutes']:g} "
        "minutes per one-parcel stop and has no setting to change it.",
        f"- Driver shift: 95 % of real courier-days span at most "
        f"{_show(fit['shift_span_p95_minutes'], 'minutes')} minutes from first pickup to last, and at most "
        f"{_show(fit['shift_on_duty_p95_minutes'], 'minutes')} minutes with the trips to and from the hub and the "
        f"unloading that the simulator also counts. Cap set to **{fit['shift_cap_minutes']:g} minutes** (the "
        f"simulator's default is {DEFAULT_SHIFT_MINUTES:g}).",
        f"- Distances: {res['bundle']['lanes']:,} lanes between the zones and the hub, median "
        f"{res['bundle']['lane_km_median']:.2f} km; {100 * res['bundle']['lanes_under_hop_floor']:.1f} % are under "
        f"{SHORT_HOP_FLOOR_KM:g} km, which the simulator would count as {SHORT_HOP_FLOOR_KM:g} km without lanes.",
    ]
    held = res["bundle"].get("held_until_window")
    if held is not None and res["bundle"].get("hold_lead_minutes") is not None:
        lead = res["bundle"]["hold_lead_minutes"]
        lines += [
            f"- Accept to pickup: median {_show(res['actual']['accept_to_pickup_minutes']['median'], 'minutes')} "
            f"minutes in the data. {held:,} of {res['bundle']['orders']:,} parcels "
            f"({100 * held / res['bundle']['orders']:.1f} %) were accepted more than {lead:g} minutes before their "
            f"window opened and are logged {lead:g} minutes before it.",
        ]
    lines += [
        "",
        "## Tuning log",
        "",
        "Every change made to fit the data, with its reason. Nothing else was tuned.",
        "",
    ]
    for i, t in enumerate(res["tuning_log"], start=1):
        lines.append(f"{i}. {t['change']}. {t['reason']}")
    if res.get("tried_not_kept"):
        lines += ["", "## Tried and not kept", "",
                  "Changes measured on the same seeds that fitted the data worse on one figure or both, so they "
                  "are not in the settings above.", ""]
        for i, t in enumerate(res["tried_not_kept"], start=1):
            lines.append(f"{i}. {t['change']}. {t['result']}")
    lines += ["", "## Assumptions", ""]
    lines += [f"- {a}" for a in res["assumptions"]]
    lines += [
        "",
        "## Not checked here",
        "",
        "- Recovery value, inspection and disposition (the data has none).",
        "- Delivery, the other half of LaDe; only the pickup file is used.",
        "- Other cities and regions, and other four-week windows.",
        "- Policy comparisons on this data; they come after this calibration.",
        "",
        "## Reproduce",
        "",
        "```",
        "uv run logisticsbt calibrate-lade            # download, check the SHA-256, rebuild this page",
        "uv run logisticsbt calibrate-lade --check    # fail if this page is out of date",
        "```",
        "",
    ]
    return "\n".join(lines)


def results_json(res: dict[str, Any]) -> str:
    return json.dumps(res, indent=2, sort_keys=True, allow_nan=True) + "\n"

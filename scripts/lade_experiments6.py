"""Scratch: turning round on the way back, and the 11:00 windows, on LaDe-P (not on main)."""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from app.calibration import lade
from app.data.bundle import load_bundle

raw = lade.fetch("data/raw/lade_p")
df, _ = lade.clean(lade.load_raw(raw))
sl = lade.select_slice(df)
fit = lade.fit_parameters(sl)
seeds = tuple(int(s) for s in sys.argv[2].split(","))
name = sys.argv[1]
hb = name.startswith("HB")


def by_end_hour(pk):
    done = pk[pk["minute"].notna()]
    h = ((done["end"] % 1440) // 60).astype(int)
    ins = (done["minute"] >= done["start"] - 1e-9) & (done["minute"] <= done["end"] + 1e-9)
    late = done["minute"] > done["end"] + 1e-9
    early = done["minute"] < done["start"] - 1e-9
    g = pd.DataFrame({"h": h, "ins": ins, "late": late, "early": early}).groupby("h")
    return {int(k): {"n": int(len(v)), "inside": round(float(v["ins"].mean()), 4),
                     "late": round(float(v["late"].mean()), 4), "early": round(float(v["early"].mean()), 4)}
            for k, v in g}


t0 = time.time()
work = Path(f"/tmp/exp/{name}")
w = lade.write_bundle(sl, fit["speed_fitted_kmph"], work / "bundle", fit["shift_cap_minutes"])
sim = lade.simulate(work / "bundle", seeds, work / "runs", heading_back=hb)
out = {"variant": name, "seeds": seeds, "secs": round(time.time() - t0), "cap": fit["shift_cap_minutes"],
       "fidelity": sim.fidelity, "waits": sim.waits}
for k in ("on_time_by_window_end", "inside_window"):
    out[k] = [p[k] for p in sim.per_seed]
for k in ("pickups_per_courier_day", "span_minutes_per_courier_day"):
    out[k] = [{"mean": p[k]["mean"], "median": p[k]["median"]} for p in sim.per_seed]
r = sl.rows
real = pd.DataFrame({"unit": r["courier_id"],
                     "minute": [lade._minutes(t, sl.first_day) for t in r["pickup_time"]],
                     "start": [lade._minutes(t, sl.first_day) for t in r["time_window_start"]],
                     "end": [lade._minutes(t, sl.first_day) for t in r["time_window_end"]]})
out["real_by_end_hour"] = by_end_hour(real)
ds, report = load_bundle(work / "bundle")
orders = pd.DataFrame([o.model_dump(include={"order_id", "origin_id", "promise_window_start_minute",
                                             "promise_window_end_minute", "created_minute"}) for o in ds.orders])
evs = sorted((work / "runs" / "events").rglob(f"seed={seeds[0]}/events.parquet"))
if evs:
    events = pd.read_parquet(evs[0], columns=["event_type", "timestamp_minute", "location_id", "order_id", "resource_id"])
    pk = lade.simulated_pickups(events, orders)
    out["sim_by_end_hour"] = by_end_hour(pk)
    # when are the 11:00-window parcels released to dispatch, relative to their window start
    log = report.dispatch_log
    o11 = orders[((orders["promise_window_end_minute"] % 1440) // 60).astype(int) == 11]
    rel = []
    for oid, st in zip(o11["order_id"], o11["promise_window_start_minute"]):
        e = log.get(oid) if isinstance(log, dict) else None
        m = getattr(e, "minute", None) if e is not None else None
        if m is None and isinstance(e, dict):
            m = e.get("minute")
        if m is not None:
            rel.append(m - st)
    if rel:
        out["w11_dispatch_minus_start_q"] = [round(float(x), 1) for x in np.percentile(rel, [10, 25, 50, 75, 90])]
print("RESULT", json.dumps(out, default=str), flush=True)

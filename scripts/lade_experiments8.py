"""Scratch: courier pace (speed floor and stop time fitted from the data) on LaDe-P (not on main)."""
import json, os, sys, time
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
out = {"variant": name, "env": {k: v for k, v in os.environ.items() if k.startswith("SCRATCH_")},
       "fit": {k: fit[k] for k in ("speed_fitted_kmph", "speed_median_kmph", "speed_clipped", "shift_cap_minutes",
                                   "engine_stop_minutes", "same_aoi_gap_minutes")}}
r = sl.rows
M = lambda col: np.array([lade._minutes(t, sl.first_day) for t in r[col]], dtype=float)
st, pu = M("time_window_start"), M("pickup_time")
bins = np.arange(6 * 60, 22 * 60 + 1, 30)
out["real_all_hist_from_0600_by30"] = np.histogram(pu % 1440, bins)[0].tolist()
out["real_w09_hist_from_0600_by30"] = np.histogram(pu[((st % 1440) // 60) == 9] % 1440, bins)[0].tolist()
t0 = time.time()
work = Path(f"/tmp/exp/{name}")
lade.write_bundle(sl, fit["speed_fitted_kmph"], work / "bundle", fit["shift_cap_minutes"])
sim = lade.simulate(work / "bundle", seeds, work / "runs")
out.update({"secs": round(time.time() - t0), "fidelity": sim.fidelity, "waits": sim.waits})
for k in ("on_time_by_window_end", "inside_window"):
    out[k] = [p[k] for p in sim.per_seed]
for k in ("pickups_per_courier_day", "span_minutes_per_courier_day"):
    out[k] = [{"mean": p[k]["mean"], "median": p[k]["median"]} for p in sim.per_seed]
ds, _ = load_bundle(work / "bundle")
orders = pd.DataFrame([o.model_dump(include={"order_id", "origin_id", "promise_window_start_minute",
                                             "promise_window_end_minute", "created_minute"}) for o in ds.orders])
evs = sorted((work / "runs" / "events").rglob(f"seed={seeds[0]}/events.parquet"))
if evs:
    events = pd.read_parquet(evs[0], columns=["event_type", "timestamp_minute", "location_id", "order_id", "resource_id"])
    pk = lade.simulated_pickups(events, orders)
    done = pk[pk["minute"].notna()]
    h = ((done["start"] % 1440) // 60).astype(int)
    g = pd.DataFrame({"h": h, "ins": (done["minute"] >= done["start"] - 1e-9) & (done["minute"] <= done["end"] + 1e-9),
                      "late": done["minute"] > done["end"] + 1e-9, "early": done["minute"] < done["start"] - 1e-9}).groupby("h")
    out["sim_by_start_hour"] = {int(k): [round(float(v["ins"].mean()), 4), round(float(v["late"].mean()), 4),
                                         round(float(v["early"].mean()), 4), int(len(v))] for k, v in g}
    out["sim_all_hist_from_0600_by30"] = np.histogram(done["minute"] % 1440, bins)[0].tolist()
    out["sim_w09_hist_from_0600_by30"] = np.histogram(done[h == 9]["minute"] % 1440, bins)[0].tolist()
print("RESULT", json.dumps(out, default=str), flush=True)

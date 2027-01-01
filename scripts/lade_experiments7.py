"""Scratch: when are the 09:00-11:00 parcels picked up, and releasing held parcels earlier (not on main)."""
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
r = sl.rows
M = lambda col: np.array([lade._minutes(t, sl.first_day) for t in r[col]], dtype=float)
acc, st, en, pu = M("accept_time"), M("time_window_start"), M("time_window_end"), M("pickup_time")
sh = ((st % 1440) // 60).astype(int)
early_by = (st - pu)  # >0 means picked up before the window opened
out = {"variant": name, "seeds": seeds, "cap": fit["shift_cap_minutes"]}

# Real: per window-start hour, how far before the window start the early pickups are (minutes)
lead_p90 = {}
real_h = {}
for h in sorted(set(sh.tolist())):
    m = sh == h
    e = early_by[m & (early_by > 0)]
    real_h[int(h)] = {"n": int(m.sum()), "early_share": round(float((early_by[m] > 0).mean()), 4),
                      "early_lead_q50_q90": [round(float(x), 1) for x in np.percentile(e, [50, 90])] if e.size else None,
                      "accepted_before_start_minus30": round(float((acc[m] < st[m] - 30).mean()), 4)}
    if e.size >= 50:
        lead_p90[int(h)] = float(np.percentile(e, 90))
out["real_by_start_hour"] = real_h
m9 = sh == 9
bins = np.arange(6 * 60, 12 * 60 + 1, 15)
tod = lambda a: a % 1440
out["w09_real_pickup_hist_from_0600_by15"] = np.histogram(tod(pu[m9]), bins)[0].tolist()
out["w09_accept_hist_from_0600_by15"] = np.histogram(tod(acc[m9]), bins)[0].tolist()

# courier-day first real pickup
day = (pu // 1440).astype(int)
first = pd.Series(pu).groupby([r["courier_id"].to_numpy(), day]).transform("min").to_numpy()
out["real_courier_day_first_pickup_q"] = [round(float(x), 1) for x in np.percentile(tod(pd.Series(pu).groupby([r["courier_id"].to_numpy(), day]).min().to_numpy()), [10, 25, 50, 75, 90])]

t0 = time.time()
work = Path(f"/tmp/exp/{name}")
w = lade.write_bundle(sl, fit["speed_fitted_kmph"], work / "bundle", fit["shift_cap_minutes"])
if name != "base":
    if name == "P90":
        lead = np.array([max(lade.HOLD_LEAD_MINUTES, lead_p90.get(int(h), lade.HOLD_LEAD_MINUTES)) for h in sh])
    elif name == "P90_09":
        lead = np.where(m9, max(lade.HOLD_LEAD_MINUTES, lead_p90.get(9, 30.0)), lade.HOLD_LEAD_MINUTES)
    elif name == "ACC_09":
        lead = np.where(m9, 1e9, lade.HOLD_LEAD_MINUTES)
    disp = np.maximum(acc, st - lead)
    logp = work / "bundle" / "dispatch_log.csv"
    log = pd.read_csv(logp)
    assert list(log["order_id"]) == [f"P{o}" for o in r["order_id"]]
    log["dispatch_minute"] = [lade._fmt(float(x)) for x in disp]
    log.to_csv(logp, index=False, lineterminator="\n")
    out["lead_used_by_start_hour"] = {int(h): round(float(lead[sh == h][0]), 1) for h in sorted(set(sh.tolist()))}
out["lead_p90_by_start_hour"] = {k: round(v, 1) for k, v in lead_p90.items()}
sim = lade.simulate(work / "bundle", seeds, work / "runs")
out.update({"secs": round(time.time() - t0), "fidelity": sim.fidelity, "waits": sim.waits})
for k in ("on_time_by_window_end", "inside_window"):
    out[k] = [p[k] for p in sim.per_seed]
ds, report = load_bundle(work / "bundle")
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
    out["sim_by_start_hour"] = {int(k): {"n": int(len(v)), "inside": round(float(v["ins"].mean()), 4),
                                         "late": round(float(v["late"].mean()), 4), "early": round(float(v["early"].mean()), 4)} for k, v in g}
    d9 = done[h == 9]
    out["w09_sim_pickup_hist_from_0600_by15"] = np.histogram(d9["minute"] % 1440, bins)[0].tolist()
print("RESULT", json.dumps(out, default=str), flush=True)

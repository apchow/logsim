"""Scratch round 4: couriers hold a parcel until near its window opens."""
import csv
import json
import sys
import time
from pathlib import Path

from app.calibration import lade

raw = lade.fetch("data/raw/lade_p")
df, _ = lade.clean(lade.load_raw(raw))
sl = lade.select_slice(df)
fit = lade.fit_parameters(sl)
seeds = (101, 202)
name = sys.argv[1]
lead = {"N_hold0": 0.0, "N_hold15": 15.0, "N_hold20": 20.0, "N_hold25": 25.0, "N_hold30": 30.0, "N_hold60": 60.0}.get(name)
t0 = time.time()
work = Path(f"/tmp/exp/{name}")
b = work / "bundle"
lade.write_bundle(sl, fit["speed_fitted_kmph"], b, fit["shift_cap_minutes"])
if lead is not None:
    with open(b / "orders.csv") as f:
        start = {r["order_id"]: float(r["promise_window_start_minute"]) for r in csv.DictReader(f)}
    with open(b / "dispatch_log.csv") as f:
        rows = list(csv.DictReader(f))
    moved = 0
    for r in rows:
        t = float(r["dispatch_minute"])
        nt = max(t, start[r["order_id"]] - lead)
        moved += nt > t
        r["dispatch_minute"] = f"{nt:.4f}"
    with open(b / "dispatch_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["order_id", "vehicle_id", "dispatch_minute"])
        w.writeheader()
        w.writerows(rows)
    print("MOVED", moved, len(rows), flush=True)
sim = lade.simulate(b, seeds, work / "runs")
out = {"variant": name, "secs": round(time.time() - t0), "fidelity": sim.fidelity, "waits": sim.waits}
for k in ("on_time_by_window_end", "inside_window", "max_backlog", "picked_up"):
    out[k] = [p.get(k) for p in sim.per_seed]
for k in ("pickups_per_courier_day", "span_minutes_per_courier_day"):
    out[k] = [{"mean": p[k]["mean"], "median": p[k]["median"]} for p in sim.per_seed]
print("RESULT", json.dumps(out), flush=True)

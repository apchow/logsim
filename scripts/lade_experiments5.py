"""Scratch: lateness diagnosis, driver-hours fit and decision interval variants on LaDe-P (not on main)."""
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
seeds = (101, 202)
V = {"B": (30.0, 30.0, None), "C690": (30.0, 30.0, 690.0), "D15h15": (15.0, 15.0, None),
     "D15h30": (15.0, 30.0, None), "D15h15c690": (15.0, 15.0, 690.0), "B_c600": (30.0, 30.0, 600.0)}
for name in sys.argv[1:]:
    dec, hold, cap = V[name]
    lade.DECISION_INTERVAL_MINUTES = dec
    t0 = time.time()
    work = Path(f"/tmp/exp/{name}")
    w = lade.write_bundle(sl, fit["speed_fitted_kmph"], work / "bundle", cap or fit["shift_cap_minutes"], hold_lead_minutes=hold)
    sim = lade.simulate(work / "bundle", seeds, work / "runs")
    out = {"variant": name, "secs": round(time.time() - t0), "fidelity": sim.fidelity, "waits": sim.waits}
    for k in ("on_time_by_window_end", "inside_window"):
        out[k] = [p[k] for p in sim.per_seed]
    for k in ("pickups_per_courier_day", "span_minutes_per_courier_day"):
        out[k] = [{"mean": p[k]["mean"], "median": p[k]["median"]} for p in sim.per_seed]
    # lateness diagnosis on the first seed
    ds, report = load_bundle(work / "bundle")
    orders = pd.DataFrame([o.model_dump(include={"order_id", "origin_id", "promise_window_start_minute",
                                                 "promise_window_end_minute", "created_minute"}) for o in ds.orders])
    log = {k: v for k, v in report.dispatch_log.items()} if isinstance(report.dispatch_log, dict) else {}
    evs = sorted((work / "runs" / "events").rglob("seed=101/events.parquet"))
    if evs:
        events = pd.read_parquet(evs[0], columns=["event_type", "timestamp_minute", "location_id", "order_id", "resource_id"])
        pk = lade.simulated_pickups(events, orders)
        pk["len"] = pk["end"] - pk["start"]
        late = pk[pk["minute"] > pk["end"] + 1e-9]
        early = pk[pk["minute"] < pk["start"] - 1e-9]
        q = lambda s: [round(float(x), 1) for x in np.nanpercentile(s, [25, 50, 75])] if len(s) else None
        out["diag"] = {"n": int(len(pk)), "late": int(len(late)), "early": int(len(early)),
                       "late_by_min_q": q(late["minute"] - late["end"]), "early_by_min_q": q(early["start"] - early["minute"]),
                       "window_len_all_q": q(pk["len"]), "window_len_late_q": q(late["len"]),
                       "late_hour_of_day": {int(h): int(c) for h, c in ((late["end"] % 1440) // 60).value_counts().sort_index().items()},
                       "real_window_len_q": None}
    print("RESULT", json.dumps(out), flush=True)

"""Scratch: route-wait variants on the real LaDe-P file (not committed to main)."""
import json, sys, time
from pathlib import Path
from app.calibration import lade

raw = lade.fetch("data/raw/lade_p")
df, _ = lade.clean(lade.load_raw(raw))
sl = lade.select_slice(df)
fit = lade.fit_parameters(sl)
seeds = (101, 202)
variants = {"W0": (0.0, None), "W30": (30.0, None), "W60": (60.0, None), "W120": (120.0, None),
            "W60_cap720": (60.0, 720.0), "W0_cap720": (0.0, 720.0)}
for name in sys.argv[1:]:
    wait, cap = variants[name]
    t0 = time.time()
    work = Path(f"/tmp/exp/{name}")
    lade.write_bundle(sl, fit["speed_fitted_kmph"], work / "bundle", cap or fit["shift_cap_minutes"])
    sim = lade.simulate(work / "bundle", seeds, work / "runs", route_wait=wait)
    out = {"variant": name, "secs": round(time.time() - t0), "fidelity": sim.fidelity, "waits": sim.waits}
    for k in ("on_time_by_window_end", "inside_window"):
        out[k] = [p[k] for p in sim.per_seed]
    for k in ("pickups_per_courier_day", "span_minutes_per_courier_day"):
        out[k] = [{"mean": p[k]["mean"], "median": p[k]["median"]} for p in sim.per_seed]
    print("RESULT", json.dumps(out), flush=True)

"""Is the simulator like the real car? The same numbers for real runs and simulated runs, side by side.

    python -m src.compare_sim_real                       # 6 simulated runs of 100 s, against the last real runs
    python -m src.compare_sim_real --seeds 12 --seconds 200
    python -m src.compare_sim_real --set corner_speed=32 # try a controller setting in the realistic simulator

The simulated car is driven by the same detector, controller and config/profiles.json ("real") as the real car.
Use it after every real test: when a real number leaves the simulated range, the simulator (sim/real_car.py) has
to be measured again. How the simulator was measured: docs/real-simulator.md
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.analyze_run import find_events, summarize

# real runs with the center mode / turn commitment controller, the closest to today's
REAL_RUNS = ["real_20261222_012117", "real_20261222_012913"]
ROWS = ["fps", "lost_percent", "line_lost_per_min", "full_lock_percent", "low_confidence_percent", "weak_view_percent",
        "mean_throttle", "looks_changed_per_s"]


def measure(rows) -> dict:
    """The comparison numbers of one run. Only frames where the car is driving count (state not stop / e-stop)."""
    rows = [r for r in rows if r["state"] in ("drive", "hold", "search")]
    t = np.array([float(r["time"]) for r in rows])
    dt = np.diff(t)
    keep = dt < 2.5                                     # longer gaps: the operator paused the run
    minutes = dt[keep].sum() / 60
    f = lambda key: np.array([float(r[key] or 0) for r in rows])
    lost = np.array([r["state"] != "drive" for r in rows])
    look = f("lookahead")
    summary = summarize(rows, find_events(rows))
    return {"fps": round(keep.sum() / (minutes * 60), 1),
            "lost_percent": round(100 * lost.mean(), 1),
            "line_lost_per_min": round(summary["line_lost"] / minutes, 1),
            "full_lock_percent": round(100 * (np.abs(f("wheel") - 50) >= 45).mean(), 1),
            "low_confidence_percent": round(100 * (f("confidence") < 0.4).mean(), 1),
            "weak_view_percent": round(100 * (f("n_dashes") < 3).mean(), 1),
            "mean_throttle": round(float(np.mean(f("throttle_byte") - 128)), 1),
            "looks_changed_per_s": round(float(np.abs(np.diff(look)[keep]).sum() / (minutes * 60)), 2)}


def simulate(job):
    """One simulated drive with the real car's settings; returns the same numbers as a real run."""
    seed, seconds, track, settings = job
    from src.controller import Controller, ControllerConfig
    from src.lane_detector import LaneDetector
    from src.replay import detector_config, profile_config
    from src.speed_meter import SpeedMeter
    from src.track_memory import TrackMemory
    from src.vehicle import SimOptions, SimVehicle
    vehicle = SimVehicle(SimOptions(track=track, style="class_mat", car="real", seed=seed, seconds=seconds, compensate=False))
    cfg = profile_config(None, **settings) if settings else profile_config()
    assert isinstance(cfg, ControllerConfig)
    detector, controller = LaneDetector(detector_config()), Controller(cfg, memory=TrackMemory(track))
    meter = SpeedMeter() if cfg.floor_reach > 0 else None
    rows, previous, speeds = [], None, []
    while not vehicle.finished():
        frame = vehicle.read()
        if vehicle.put_back():
            controller.reset()
            detector.reset()
        lane = detector.detect(frame.image)
        dt = 0.04 if previous is None else max(1e-3, frame.time - previous)
        measured = meter.update(frame.image, dt) if meter else None
        cmd = controller.step(lane, dt, measured[0] if measured else None)
        previous = frame.time
        vehicle.drive(cmd.wheel, cmd.speed, 0)
        rows.append({"time": frame.time, "frame": frame.index, "state": cmd.state, "wheel": cmd.wheel,
                     "speed": cmd.speed, "confidence": lane.confidence, "lookahead": lane.lookahead,
                     "n_dashes": len(lane.dashes), **vehicle.telemetry()})
        speeds.append(vehicle.state.speed_mps)
    st = vehicle.state
    counts = vehicle.sim.violations.counts()
    return {**measure(rows), "laps": st.lap, "lap_times": [round(x, 1) for x in st.lap_times], "rescues": st.rescues,
            "lane_departures": counts["lane_departure"], "off_track": counts["off_track"],
            "mean_cm_per_s": round(100 * float(np.mean(speeds)), 1)}


def main():
    """Print the real runs and the simulated ones side by side."""
    from src.benchmark import parse_settings
    parser = argparse.ArgumentParser(description="Compare the realistic simulator with real runs")
    parser.add_argument("--runs", nargs="*", default=REAL_RUNS, help="real runs (folder names in results/)")
    parser.add_argument("--seeds", type=int, default=6, help="number of simulated runs")
    parser.add_argument("--seconds", type=float, default=100.0, help="length of one simulated run")
    parser.add_argument("--track", default="class_mat")
    parser.add_argument("--set", action="append", metavar="NAME=VALUE", help="controller setting for the simulated runs")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", help="save everything as JSON")
    args = parser.parse_args()

    real = {}
    for name in args.runs:
        path = Path("results") / name / "telemetry.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                real[name] = measure(list(csv.DictReader(f)))
        else:
            print(f"({path} not found - skipped)")
    settings = parse_settings(args.set)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        sim = list(pool.map(simulate, [(s, args.seconds, args.track, settings) for s in range(args.seeds)]))

    print(f"{'':24s}{'REAL':>18s}   {'SIMULATOR (middle, lowest - highest)'}")
    for key in ROWS:
        values = sorted(s[key] for s in sim)
        shown = " / ".join(str(r[key]) for r in real.values()) or "-"
        print(f"{key:24s}{shown:>18s}   {np.median(values):6.1f}   ({values[0]} - {values[-1]})")
    print()
    for i, s in enumerate(sim):
        print(f"seed {i}: laps {s['laps']} {s['lap_times']}  put back {s['rescues']}  lane departures "
              f"{s['lane_departures']}  off track {s['off_track']}  mean speed {s['mean_cm_per_s']} cm/s")
    print(f"laps per minute: {sum(s['laps'] for s in sim) / (len(sim) * args.seconds / 60):.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"real": real, "sim": sim, "settings": settings}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

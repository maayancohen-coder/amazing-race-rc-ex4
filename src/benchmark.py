"""Benchmark (FR-45, FR-46): drive every track in every style headless and report the result.

Run (from the repository root):
    python -m src.benchmark                                   # all tracks x all styles, 3 laps each
    python -m src.benchmark --tracks serpentine --styles pink white --laps 2
    python -m src.benchmark --set corner_speed=50 --set max_speed=90   # try other controller settings
    python -m src.benchmark --no-memory                       # vision only, no track map
    python -m src.benchmark --jobs 6                          # runs in parallel (default: CPU count - 1)
    python -m src.benchmark --latency 200                     # video 200 ms late, like the real WiFi camera
    python -m src.benchmark --latency 200 --set latency=0.2   # ... and the controller compensates for it

Each run learns the track from scratch (saved maps are NOT used or changed).
Per run it reports: lap times, violations, max distance from the middle line (cm),
frames the car slid (too fast for the curve), frames searching for a lost line,
and the learned lap length vs the true length.
A run PASSES if it completed all laps with no violation.
The table is also saved as results/benchmark_<date_time>.csv, to compare controller versions.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from sim.config import SimConfig, real_car_config
from sim.simulator import Simulator
from sim.track import STYLES, Track
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneDetector
from src.track_memory import TrackMemory

COLUMNS = ["track", "style", "passed", "laps", "lap_times", "best_lap", "violations", "max_offset_cm",
           "slide_frames", "search_frames", "learned_m", "true_m", "seconds"]


def parse_settings(pairs):
    """["corner_speed=50", "mode=center"] -> {"corner_speed": 50.0, "mode": "center"} (typed like the config)."""
    defaults, settings = ControllerConfig(), {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        if not hasattr(defaults, key):
            raise SystemExit(f"Unknown controller setting: {key}")
        kind = type(getattr(defaults, key))
        settings[key] = (value.lower() in ("1", "true", "yes")) if kind is bool else kind(value)
    return settings


def run_one(job):
    """Drive one track in one style and return its laps, times and lane departures. Runs in a process of its own."""
    track, style, laps, settings, use_memory, fps, latency_ms, real_car = job
    start = time.perf_counter()
    config = real_car_config() if real_car else SimConfig()
    if latency_ms is not None:
        config.camera.delay = latency_ms / 1000.0
    sim = Simulator(track, style=style, config=config)
    frame, st = sim.reset()
    memory = TrackMemory(track) if use_memory else None
    detector, controller = LaneDetector(), Controller(ControllerConfig(**settings), memory=memory)
    dt = 1.0 / fps
    max_offset = slide = search = 0
    while st.lap < laps and st.time < 90 * laps:
        cmd = controller.step(detector.detect(frame), dt)
        search += cmd.state != "drive"
        frame, st = sim.step(cmd.wheel, cmd.speed, dt)
        max_offset = max(max_offset, abs(st.offset))
        slide += bool(getattr(sim.car.state, "sliding", False))
    violations = len(sim.violations.log)
    return {
        "track": track, "style": style, "passed": st.lap >= laps and violations == 0,
        "laps": st.lap, "lap_times": " ".join(f"{t:.2f}" for t in st.lap_times),
        "best_lap": round(min(st.lap_times), 2) if st.lap_times else "",
        "violations": sim.violations.summary().replace("Violations: ", ""),
        "max_offset_cm": round(max_offset * 100, 1), "slide_frames": slide, "search_frames": search,
        "learned_m": round(memory.lap_length, 2) if memory is not None and memory.map is not None else "",
        "true_m": round(sim.track.length, 2), "seconds": round(time.perf_counter() - start),
    }


def main():
    """Drive every track in every style and save the table in results/."""
    parser = argparse.ArgumentParser(description="Benchmark the autonomous driver in the simulator")
    parser.add_argument("--tracks", nargs="+", default=Track.available(), choices=Track.available())
    parser.add_argument("--styles", nargs="+", default=sorted(STYLES), choices=sorted(STYLES))
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument("--set", action="append", metavar="NAME=VALUE",
                        help="override a ControllerConfig setting (repeatable)")
    parser.add_argument("--no-memory", action="store_true", help="vision only: do not learn a track map")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--real-car", action="store_true",
                        help="simulate the real car's handicaps (188 ms video delay, limited and uneven steering) "
                             "and use the real car's speeds (top 40 %%, corner 26 %%) unless --set changes them")
    parser.add_argument("--latency", type=float, default=None,
                        help="video delay in the simulator [ms] (the controller compensates only with --set latency=SECONDS)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", help="CSV file (default: results/benchmark_<date_time>.csv)")
    args = parser.parse_args()

    settings = parse_settings(args.set)
    if args.real_car:
        settings = {"max_speed": 40.0, "corner_speed": 26.0, "give_up_seconds": 4.0, **settings}
    jobs = [(t, s, args.laps, settings, not args.no_memory, args.fps, args.latency, args.real_car)
            for s in args.styles for t in args.tracks]
    delay = args.latency if args.latency is not None else (188 if args.real_car else 0)
    print(f"{len(jobs)} runs, {args.laps} laps each, video delay {delay:.0f} ms, real car {args.real_car}, "
          f"settings {settings or 'default'}, {args.jobs} in parallel")
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(run_one, jobs):
            rows.append(row)
            mark = "PASS" if row["passed"] else "FAIL"
            print(f"{mark} {row['track']:11s} {row['style']:10s} laps [{row['lap_times']}]  "
                  f"off {row['max_offset_cm']:5.1f} cm  slide {row['slide_frames']:4d}  "
                  f"search {row['search_frames']:4d}  map {row['learned_m'] or '-'}/{row['true_m']} m  "
                  f"{row['violations']}", flush=True)

    passed = sum(r["passed"] for r in rows)
    print(f"\nPASSED {passed}/{len(rows)}")
    for track in args.tracks:
        best = [r["best_lap"] for r in rows if r["track"] == track and r["passed"]]
        if best:
            print(f"  {track:11s} best lap (passing runs): {min(best):.2f} s, mean {sum(best) / len(best):.2f} s")
    out = Path(args.out or f"results/benchmark_{datetime.now():%Y%m%d_%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

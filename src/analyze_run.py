"""Analyze one recorded run (Issue: logs per video): events.csv + summary.json next to telemetry.csv.

Works for the simulator (results/sim_*) and the real car (results/real_*). Every event has the time AND
the frame number, so you can jump to that moment in overlay.mp4 (the frame number is drawn on the video).

Events found:
    line_lost      the detector lost the track (state search / hold / e-stop by give-up)
    line_found     the track was seen again (with how long it was lost)
    wheel_full     the wheel stayed at full lock for >= 5 frames (the car could not turn enough: too fast
                   for the curve, or turned in too late)
    violation      simulator only: lane departure / off track / collision
    stop           the speed fell to 0 while the car was driving

Run (from the repository root):
    python -m src.analyze_run results/real_20261214_205234
    python -m src.analyze_run results/sim_oval_white

RaceRecorder.close() runs it automatically after every recording.
"""

import argparse
import csv
import json
from pathlib import Path

LOST_STATES = {"search", "hold"}
FULL_LOCK = 45.0          # |wheel - 50| at or above this = full lock
FULL_LOCK_FRAMES = 5
PAUSE_S = 1.0             # a longer gap between two rows = the car was paused


def _f(row, key, default=0.0):
    """A number from a telemetry row, or `default` if it is empty or missing."""
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def load(run_dir):
    """The rows of a run's telemetry.csv."""
    with open(Path(run_dir) / "telemetry.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_events(rows):
    """The moments worth looking at: line lost and found, full lock, stops, wheel jumps ... with their time and frame."""
    events = []
    lost_at, lock_start, lock_side, driving = None, None, 0, False

    def add(kind, row, detail=""):
        events.append({"time": f"{_f(row, 'time'):.3f}", "frame": row.get("frame", ""), "event": kind,
                       "wheel": f"{_f(row, 'wheel', 50):.0f}", "speed": f"{_f(row, 'speed'):.0f}",
                       "detail": detail})

    for i, row in enumerate(rows):
        state = row.get("state", "")
        lost = state in LOST_STATES
        if i and _f(row, "time") - _f(rows[i - 1], "time") > PAUSE_S and lost_at is not None:
            # the operator paused (and maybe carried) the car: the loss ended there, not when it drove again
            # (run 15:34: "13.15 s" was 2.5 s of driving and 10 s of pauses)
            add("line_found", rows[i - 1],
                f"lost for {_f(rows[i - 1], 'time') - _f(lost_at, 'time'):.2f} s (paused)")
            lost_at = None
        if lost and lost_at is None:
            lost_at = row
            prev = rows[i - 1] if i else row
            side = "left" if _f(prev, "wheel", 50) < 45 else "right" if _f(prev, "wheel", 50) > 55 else "straight"
            add("line_lost", row, f"while turning {side}, lookahead before {_f(prev, 'lookahead'):+.2f}")
        elif not lost and lost_at is not None and state not in ("e-stop", "stop"):
            add("line_found", row, f"lost for {_f(row, 'time') - _f(lost_at, 'time'):.2f} s")
            lost_at = None

        offset = _f(row, "wheel", 50) - 50
        side = 1 if offset >= FULL_LOCK else -1 if offset <= -FULL_LOCK else 0
        if side and side == lock_side:
            pass
        else:
            if lock_side and lock_start is not None and i - lock_start >= FULL_LOCK_FRAMES:
                add("wheel_full", rows[lock_start],
                    f"{'right' if lock_side > 0 else 'left'} for {i - lock_start} frames "
                    f"({_f(rows[i - 1], 'time') - _f(rows[lock_start], 'time'):.2f} s)")
            lock_start, lock_side = (i, side) if side else (None, 0)

        if row.get("violation"):
            add("violation", row, row["violation"])

        speed = _f(row, "speed")
        if speed > 1:
            driving = True
        elif driving and speed <= 0.5:
            add("stop", row, f"state {state}")
            driving = False
    events.sort(key=lambda e: float(e["time"]))
    return events


def summarize(rows, events):
    """The numbers of the whole run (duration, FPS, line lost, delay ...) for summary.json."""
    if not rows:
        return {"frames": 0}
    if "state" not in rows[0]:                 # a manual drive (drive_manual): only the bytes sent to the car
        times = [_f(r, "time") for r in rows]
        return {"frames": len(rows), "duration_s": round(times[-1] - times[0], 2), "manual": True}
    n = len(rows)
    times = [_f(r, "time") for r in rows]
    count = lambda kind: sum(1 for e in events if e["event"] == kind)
    lost_frames = sum(1 for r in rows if r.get("state") in LOST_STATES)
    lost_durations = [float(e["detail"].split()[2]) for e in events if e["event"] == "line_found"]
    summary = {
        "frames": n,
        "duration_s": round(times[-1] - times[0], 2),
        "fps": round((n - 1) / (times[-1] - times[0]), 1) if times[-1] > times[0] else None,
        "mean_speed": round(sum(_f(r, "speed") for r in rows) / n, 1),
        "line_lost": count("line_lost"),
        "lost_percent": round(100 * lost_frames / n, 1),
        "longest_loss_s": round(max(lost_durations), 2) if lost_durations else 0.0,
        "wheel_full_lock": count("wheel_full"),
        "stops": count("stop"),
        "violations": count("violation"),
        "low_confidence_percent": round(100 * sum(1 for r in rows if _f(r, "confidence", 1) < 0.4) / n, 1),
        "states": {s: sum(1 for r in rows if r.get("state") == s) for s in sorted({r.get("state", "") for r in rows})},
    }
    if "process_ms" in rows[0]:
        summary["mean_process_ms"] = round(sum(_f(r, "process_ms") for r in rows) / n, 1)
    if "delay_ms" in rows[0]:
        summary["mean_delay_ms"] = round(sum(_f(r, "delay_ms") for r in rows) / n, 0)
    if rows[0].get("wall_free") not in (None, ""):    # corridor (#32): how often a solid line / mat edge was close ahead
        summary["wall_close_percent"] = round(100 * sum(1 for r in rows if _f(r, "wall_free", 1) < 0.65) / n, 1)
    if "frame_age_ms" in rows[0]:                     # delay = measured camera glass-to-glass + frame age (#36)
        summary["mean_frame_age_ms"] = round(sum(_f(r, "frame_age_ms") for r in rows) / n, 1)
    times_gap = [b - a for a, b in zip(times, times[1:])]
    summary["pauses_s"] = round(sum(g for g in times_gap if g > PAUSE_S), 1)   # telemetry gaps (paused / not armed)
    # exp/stay-on-track-fast: the numbers the A/B check needs
    summary["boundaries_only_frames"] = sum(1 for r in rows if r.get("source") == "boundaries"
                                            and int(_f(r, "n_dashes", 0)) == 0)
    jumps = sum(1 for a, b in zip(rows, rows[1:]) if abs(_f(b, "wheel", 50) - _f(a, "wheel", 50)) > 50)
    minutes = (times[-1] - times[0]) / 60.0
    summary["wheel_jumps_gt50_per_min"] = round(jumps / minutes, 1) if minutes > 0 else 0.0
    if "delay_ms" in rows[0]:
        delays = sorted(_f(r, "delay_ms") for r in rows)
        summary["delay_p95_ms"] = round(delays[int(0.95 * (len(delays) - 1))], 1)
    if rows[0].get("map_active") not in (None, ""):
        summary["map_active_percent"] = round(100 * sum(1 for r in rows if _f(r, "map_active") > 0) / n, 1)
        summary["map_fallbacks"] = int(_f(rows[-1], "map_fallbacks", 0))
        laps, start, prev = [], None, None        # a lap ends where the map position wraps from its end to 0
        for r in rows:
            pos = r.get("map_position_m")
            if pos in (None, ""):
                prev = None
                continue
            pos = float(pos)
            if prev is not None and pos < prev - 1.0:
                if start is not None:
                    laps.append(round(_f(r, "time") - start, 2))
                start = _f(r, "time")
            prev = pos
        if laps:
            summary["lap_times_s"] = laps
    if rows[0].get("lap") not in (None, ""):          # simulator only (the real car has no lap counter yet)
        summary["laps"] = int(_f(rows[-1], "lap"))
    if rows[0].get("mode"):
        summary["mode"] = rows[0]["mode"]
    return summary


def analyze(run_dir, quiet=False):
    """Write events.csv and summary.json into the run's folder and print the summary."""
    run_dir = Path(run_dir)
    rows = load(run_dir)
    events = find_events(rows)
    with open(run_dir / "events.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "frame", "event", "wheel", "speed", "detail"])
        writer.writeheader()
        writer.writerows(events)
    summary = summarize(rows, events)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not quiet:
        print(f"{run_dir}: {summary['frames']} frames, {summary.get('duration_s', 0)} s")
        for key in ("line_lost", "lost_percent", "longest_loss_s", "wheel_full_lock", "stops", "violations",
                    "low_confidence_percent", "mean_speed"):
            print(f"  {key:24s} {summary.get(key)}")
        print(f"  events  -> {run_dir / 'events.csv'}")
        print(f"  summary -> {run_dir / 'summary.json'}")
    return summary, events


def main():
    """Analyze the run folders given on the command line."""
    parser = argparse.ArgumentParser(description="Find the events of a recorded run")
    parser.add_argument("runs", nargs="+", help="run folders, e.g. results/real_20261214_205234")
    args = parser.parse_args()
    for run in args.runs:
        analyze(run)


if __name__ == "__main__":
    main()

"""A/B table for real runs (#59): the numbers the A/B plan judges, side by side, with pass / fail.

    python -m src.ab_report A=results/real_20261226_150101 B1=results/real_20261226_150301 \
                            A=results/real_20261226_150501 B1=results/real_20261226_150701
    python -m src.ab_report ... --out results/ab_20261226        # also writes ab_20261226.md and .json

The same label may be given several times (A, B1, A, B1): each run is a column and the label's mean is added.
Pass criteria (docs/turns.md, #59): boundaries_only_frames 0, wheel jumps > 50 <= 2 per minute, line lost <= A + 2
points and <= 12 %, no lost episode > 1 s, DLY p95 <= 240 ms, FPS mean >= 20, no stop.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

KEYS = ["lost_percent", "lap_time_s", "map_active_percent", "map_fallbacks", "boundaries_only_frames", "wheel_jumps_gt50_per_min", "lost_episodes_over_1s",
        "stops", "frame_age_ms", "DLY_p95", "FPS_mean", "mean_speed", "top_speed"]


def _col(rows, name):
    return np.array([float(r[name]) if r.get(name) not in (None, "") else np.nan for r in rows])


def measure(run_dir) -> dict:
    run_dir = Path(run_dir)
    with open(run_dir / "telemetry.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    race = json.loads((run_dir / "race.json").read_text(encoding="utf-8")) if (run_dir / "race.json").exists() else {}
    t, wheel, speed = _col(rows, "time"), _col(rows, "wheel"), _col(rows, "speed")
    states = [r["state"] for r in rows]
    lost = [s in ("hold", "search") for s in states]
    driving = [s in ("drive", "hold", "search") for s in states]
    minutes = max(float(np.sum(np.clip(np.diff(t), 0, 1.0))) / 60, 1e-6)
    episodes = []
    for is_lost, group in itertools.groupby(range(len(rows)), key=lambda i: lost[i]):
        group = list(group)
        if is_lost:
            episodes.append(t[min(group[-1] + 1, len(t) - 1)] - t[group[0]])
    laps = [float(r["lap_time"]) for r in rows if r.get("lap_time") not in (None, "", "0", "0.0")]
    if not laps:
        try:                                     # the real car: first lap measured from the video (src/measure_laps)
            from src.measure_laps import measure as measure_laps
            lap = measure_laps(run_dir)["lap_s"]
            laps = [lap] if lap else []
        except (SystemExit, Exception):
            laps = []
    has_map = rows[0].get("map_active") not in (None, "")
    stops = sum(1 for a, b in zip(states, states[1:]) if b == "stop" and a != "stop")
    return {
        "run": run_dir.name,
        "lost_percent": round(100 * sum(lost) / max(sum(driving), 1), 1),
        "lap_time_s": round(min(laps), 1) if laps else None,      # real car: first lap from the video
        "map_active_percent": round(100 * float(np.nanmean(_col(rows, "map_active"))), 1) if has_map else None,
        "map_fallbacks": int(np.nanmax(_col(rows, "map_fallbacks"))) if has_map else None,
        "boundaries_only_frames": sum(1 for r in rows if r.get("source") == "boundaries"),
        "wheel_jumps_gt50_per_min": round(int(np.sum(np.abs(np.diff(wheel)) > 50)) / minutes, 2),
        "lost_episodes_over_1s": sum(1 for e in episodes if e > 1.0),
        "stops": stops,
        "frame_age_ms": round(float(np.nanmean(_col(rows, "frame_age_ms"))), 1),
        "DLY_p95": round(float(np.nanpercentile(_col(rows, "delay_ms"), 95)), 1),
        "FPS_mean": round(float(np.nanmean(_col(rows, "fps"))), 1),
        "mean_speed": round(float(np.nanmean(speed)), 1),
        "top_speed": race.get("top_speed"),
        "settings": {k: race.get(k) for k in ("wall_guard", "map_speed", "low_fps", "corner_speed") if k in race},
    }


def judge(m: dict, baseline_lost: float = None) -> list:
    """The failed criteria of one run (empty = pass)."""
    fails = []
    if m["boundaries_only_frames"]:
        fails.append("boundaries_only_frames > 0")
    if m["wheel_jumps_gt50_per_min"] > 2:
        fails.append("wheel jumps > 2/min")
    if m["lost_percent"] > 12 or (baseline_lost is not None and m["lost_percent"] > baseline_lost + 2):
        fails.append("line lost")
    if m["lost_episodes_over_1s"]:
        fails.append("lost > 1 s")
    if m["DLY_p95"] > 240:
        fails.append("DLY p95 > 240")
    if m["FPS_mean"] < 20:
        fails.append("FPS < 20")
    if m["stops"]:
        fails.append("stop")
    return fails


def table(pairs):
    runs = [(label, measure(path)) for label, path in pairs]
    by_label = {}
    for label, m in runs:
        by_label.setdefault(label, []).append(m)
    means = {}
    for label, ms in by_label.items():
        means[label] = {k: (round(float(np.mean([m[k] for m in ms if m[k] is not None])), 2)
                            if any(m[k] is not None for m in ms) else None) for k in KEYS}
    base = means.get("A", {}).get("lost_percent")
    for label, m in runs:
        m["label"], m["fails"] = label, judge(m, None if label == "A" else base)
    return runs, means


def markdown(runs, means) -> str:
    head = "| metric | " + " | ".join(f"{label} ({m['run'][-6:]})" for label, m in runs) + " | " + \
           " | ".join(f"mean {label}" for label in means) + " |"
    lines = [head, "|" + "---|" * (1 + len(runs) + len(means))]
    for k in KEYS:
        lines.append(f"| {k} | " + " | ".join(str(m[k]) for _, m in runs) + " | " +
                     " | ".join(str(v[k]) for v in means.values()) + " |")
    lines.append("| verdict | " + " | ".join("PASS" if not m["fails"] else "FAIL: " + ", ".join(m["fails"])
                                         for _, m in runs) + " |" + " |" * len(means))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="A/B table for real runs")
    parser.add_argument("runs", nargs="+", metavar="LABEL=RUN_DIR")
    parser.add_argument("--out", help="write OUT.md and OUT.json too")
    args = parser.parse_args()
    pairs = [item.split("=", 1) for item in args.runs]
    runs, means = table(pairs)
    text = markdown(runs, means)
    print(text)
    if args.out:
        Path(args.out + ".md").write_text(text + "\n", encoding="utf-8")
        Path(args.out + ".json").write_text(json.dumps({"runs": [m for _, m in runs], "means": means}, indent=1),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()

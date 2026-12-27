"""Benchmark on REAL videos (FR-45, FR-46): run the lane detector and the controller on recorded FPV videos.

src/benchmark.py drives in the simulator, where the true position of the car is known. A recorded video
has no true position and the car does not react to our commands, so laps cannot be counted here. What CAN
be measured is how well the car would have SEEN the track, and how calm its commands would have been.

Run (from the repository root):
    python -m src.benchmark_video                              # data/fpv/*.mp4 and results/real_*/original.mp4
    python -m src.benchmark_video data/fpv/4.mp4 --set min_contrast=30
    python -m src.benchmark_video results/real_20261221_145252

Per video it reports:
    usable_percent   frames with a line the controller trusts (confidence >= 0.4)      higher is better
    dashes_percent   frames where the middle line came from the dashes themselves      higher is better
    longest_gap_s    longest time without a usable line                                lower is better
    jumps_per_min    the line jumped sideways between two frames (probably a wrong line) lower is better
    wheel_change     mean change of the Wheel command from frame to frame [%]           lower is calmer
    process_ms, p95_ms, max_fps   detector + controller time per frame, on this laptop
For our own recordings (a folder with telemetry.csv) only the frames in which the car was driving are
measured, because the car is often picked up or standing next to the track in the rest.
The table is saved as results/benchmark_video_<date_time>.csv, to compare versions.
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.controller import Controller
from src.lane_detector import DetectorConfig, LaneDetector
from src.race import load_profile

COLUMNS = ["video", "frames", "seconds", "usable_percent", "dashes_percent", "boundaries_percent",
           "longest_gap_s", "jumps_per_min", "wheel_change", "process_ms", "p95_ms", "max_fps"]
USABLE = 0.4        # the controller's min_confidence
JUMP = 0.35         # the controller's max_jump (1 = half the picture width)


def parse_settings(pairs):
    """["min_contrast=30"] -> {"min_contrast": 30} (typed like DetectorConfig)."""
    defaults, settings = DetectorConfig(), {}
    for pair in pairs or []:
        key, value = pair.split("=", 1)
        if not hasattr(defaults, key):
            raise SystemExit(f"Unknown detector setting: {key}")
        kind = type(getattr(defaults, key))
        settings[key] = value.lower() in ("1", "true", "yes") if kind is bool else kind(value)
    return settings


def find_videos(names=None):
    """Files, or run folders with an original.mp4. Without names: every real video we have."""
    if not names:
        names = sorted(Path("data/fpv").glob("*.mp4")) + sorted(Path("results").glob("real_*"))
    videos = []
    for name in map(Path, names):
        path = name / "original.mp4" if name.is_dir() else name
        if path.exists():
            videos.append(path)
    return videos


def video_name(path):
    """A short name for the table: the run's folder, or the file name."""
    return path.parent.name if path.name == "original.mp4" else path.stem


def load_telemetry(path):
    """[(time, driving)] per frame from the telemetry.csv next to one of our recordings, or None."""
    file = path.parent / "telemetry.csv"
    if path.name != "original.mp4" or not file.exists():
        return None
    with open(file, newline="", encoding="utf-8") as f:
        return [(float(r["time"]), float(r.get("speed") or 0) > 0) for r in csv.DictReader(f)]


def measure(path, settings=None, max_frames=0):
    """Run one video. Returns a row (see COLUMNS), or None if the video cannot be read."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    telemetry = load_telemetry(path)
    # the detector settings the real car drives with (config/profiles.json), plus --set
    detector_settings = {**load_profile("real").get("detector", {}), **(settings or {})}
    detector, controller = LaneDetector(DetectorConfig(**detector_settings)), Controller()
    n = usable = dashes = boundaries = jumps = 0
    seconds = gap = longest = 0.0
    wheel_changes, process = [], []
    prev_t = prev_look = prev_wheel = None
    index = -1
    while not max_frames or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if telemetry is not None:
            if index >= len(telemetry):
                break
            t, driving = telemetry[index]
            if not driving:
                prev_t = prev_look = prev_wheel = None
                gap = 0.0
                continue
        else:
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        dt = t - prev_t if prev_t is not None and t > prev_t else 1 / 25
        prev_t = t

        start = time.perf_counter()
        lane = detector.detect(frame)
        command = controller.step(lane, dt)
        process.append((time.perf_counter() - start) * 1000)

        n += 1
        seconds += dt
        good = lane.found and lane.confidence >= USABLE
        if good:
            usable += 1
            dashes += lane.source == "dashes"
            boundaries += lane.source == "boundaries"
            if prev_look is not None and abs(lane.lookahead - prev_look) > JUMP:
                jumps += 1
            gap = 0.0
        else:
            gap += dt
            longest = max(longest, gap)
        prev_look = lane.lookahead if good else None
        if prev_wheel is not None:
            wheel_changes.append(abs(command.wheel - prev_wheel))
        prev_wheel = command.wheel
    cap.release()
    if not n:
        return None
    mean_ms = float(np.mean(process))
    return {
        "video": video_name(path), "frames": n, "seconds": round(seconds, 1),
        "usable_percent": round(100 * usable / n, 1), "dashes_percent": round(100 * dashes / n, 1),
        "boundaries_percent": round(100 * boundaries / n, 1), "longest_gap_s": round(longest, 2),
        "jumps_per_min": round(60 * jumps / max(seconds, 1e-6), 1),
        "wheel_change": round(float(np.mean(wheel_changes)), 2) if wheel_changes else 0.0,
        "process_ms": round(mean_ms, 1), "p95_ms": round(float(np.percentile(process, 95)), 1),
        "max_fps": round(1000 / mean_ms),
    }


def total(rows):
    """One summary row: the mean over the videos, weighted by their number of frames."""
    n = sum(r["frames"] for r in rows)
    out = {"video": "ALL", "frames": n, "seconds": round(sum(r["seconds"] for r in rows), 1)}
    for key in COLUMNS[3:]:
        out[key] = round(sum(r[key] * r["frames"] for r in rows) / n, 1)
    out["longest_gap_s"] = max(r["longest_gap_s"] for r in rows)
    out["p95_ms"] = max(r["p95_ms"] for r in rows)
    out["max_fps"] = round(1000 / out["process_ms"]) if out["process_ms"] else 0
    return out


def main():
    """Measure the detector on the real videos and save the table in results/."""
    parser = argparse.ArgumentParser(description="Benchmark the lane detector on real FPV videos")
    parser.add_argument("videos", nargs="*", help="video files or run folders (default: all the real videos)")
    parser.add_argument("--set", action="append", metavar="NAME=VALUE",
                        help="override a DetectorConfig setting (repeatable)")
    parser.add_argument("--max-frames", type=int, default=0, help="use only this many frames of each video")
    parser.add_argument("--out", help="CSV file (default: results/benchmark_video_<date_time>.csv)")
    args = parser.parse_args()

    settings = parse_settings(args.set)
    videos = find_videos(args.videos)
    if not videos:
        raise SystemExit("No videos found (videos are not in git: put them in data/fpv/)")
    print(f"{len(videos)} videos, settings {settings or 'default'}")
    rows = []
    for path in videos:
        row = measure(path, settings, args.max_frames)
        if row is None:
            print(f"{video_name(path):22s} cannot be read - skipped")
            continue
        rows.append(row)
        print(_line(row), flush=True)
    if not rows:
        raise SystemExit("No video could be read")
    rows.append(total(rows))
    print(_line(rows[-1]))
    out = Path(args.out or f"results/benchmark_video_{datetime.now():%Y%m%d_%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


def _line(r):
    """One result as a line of text."""
    return (f"{r['video']:22s} {r['frames']:5d} frames  usable {r['usable_percent']:5.1f} %  "
            f"dashes {r['dashes_percent']:5.1f} %  longest gap {r['longest_gap_s']:5.2f} s  "
            f"jumps {r['jumps_per_min']:5.1f}/min  {r['process_ms']:4.1f} ms")


if __name__ == "__main__":
    main()

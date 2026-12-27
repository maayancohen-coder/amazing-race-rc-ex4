"""Lap times of a recorded real drive, measured from its video (FR-23, FR-24).

The real car has no position sensor. But when it comes back to the same place on the track, the camera sees
the same part of the room again. This program takes moments near the start of the drive, finds for each one the
next moment with the same picture, and reports the time between them.

Run (from the repository root):
    python -m src.measure_laps results/real_20261223_151339

It is a measurement after the drive, not a live counter, and it does not check the solid lines: always watch
the video too. The first lap is reported, and only if most of the moments agree.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

SIMILAR = 0.85        # correlation of two pictures that count as the same place
MIN_LAP = 12.0        # [s] shorter than this is the same moment, not a new lap
FIRST_SECONDS = 9.0   # moments are taken from this part of the drive
STEP = 0.4            # [s] between moments


def signature(frame):
    """The room above the mat, small and gray, without brightness and contrast."""
    h, w = frame.shape[:2]
    band = cv2.cvtColor(frame[int(0.28 * h):int(0.62 * h), int(0.12 * w):int(0.88 * w)], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(band, (80, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-6)


def find_laps(signatures, times):
    """[(from, to, similarity)] - for each early moment, the FIRST time the car is back at that place."""
    signatures, times = np.asarray(signatures), np.asarray(times, dtype=float)
    matches, next_moment = [], times[0] + 1.0      # the first second: the car is still being put down
    for i, t in enumerate(times):
        if t < next_moment or t > times[0] + FIRST_SECONDS:
            continue
        next_moment = t + STEP
        scores = signatures @ signatures[i]
        back = np.flatnonzero((times >= t + MIN_LAP) & (scores >= SIMILAR))
        if len(back):
            first = back[0]                        # the best picture within 2 s of the first similar one
            window = np.flatnonzero((times >= times[first]) & (times <= times[first] + 2.0))
            best = window[int(np.argmax(scores[window]))]
            matches.append((float(t), float(times[best]), float(scores[best])))
    return matches


def lap_time(matches):
    """The median, if at least 3 moments were found and most of them agree within 15 %; otherwise None."""
    if len(matches) < 3:
        return None
    laps = np.array([end - start for start, end, _ in matches])
    middle = float(np.median(laps))
    return middle if np.mean(np.abs(laps - middle) <= 0.15 * middle) >= 0.6 else None


def measure(folder):
    """{"lap_s": first lap time or None, "matches": [...]} for one results/real_* folder."""
    folder = Path(folder)
    with open(folder / "telemetry.csv", newline="", encoding="utf-8") as f:
        times = [float(row["time"]) for row in csv.DictReader(f)]
    video = next((folder / n for n in ("original.mp4", "original_360p.mp4") if (folder / n).exists()), None)
    if video is None:
        raise SystemExit(f"No original video in {folder}")
    capture, signatures = cv2.VideoCapture(str(video)), []
    while len(signatures) < len(times):
        ok, frame = capture.read()
        if not ok:
            break
        signatures.append(signature(frame))
    capture.release()
    matches = find_laps(signatures, times[:len(signatures)]) if signatures else []
    return {"lap_s": lap_time(matches), "matches": matches}


def main():
    """Print the lap times of the given run folders."""
    parser = argparse.ArgumentParser(description="Lap time of a recorded real drive, from its video")
    parser.add_argument("folders", nargs="+", help="results/real_* folders")
    for folder in parser.parse_args().folders:
        result = measure(folder)
        print(f"{Path(folder).name}: " + (f"lap {result['lap_s']:.1f} s" if result["lap_s"] else "no full lap found"))
        for start, end, similarity in result["matches"]:
            print(f"   {start:5.1f} s -> {end:5.1f} s   {end - start:5.1f} s   similarity {similarity:.2f}")


if __name__ == "__main__":
    main()

"""Deterministic replay of a recorded real-car run through the CURRENT code (regression check, #34).

Two levels:
    controller   the detector readings saved in telemetry.csv (source, confidence, offset, lookahead, heading,
                 far, n_dashes) go through the current Controller with the recorded frame times.
                 Needs only telemetry.csv, which is committed: runs in the test suite.
    video        original.mp4 goes through the current LaneDetector AND Controller (needs the video: original.mp4
                 on the PC, or the 640x360 copy original_360p.mp4 that is in git).

OPEN LOOP: the pictures are the ones the car saw while driving with the OLD code, so the replay shows what the
new code would DECIDE on the same pictures (how often it gives up, how long it holds full lock, how often it
stops). It cannot show where the car would have gone instead. A real drive is still the final test.

The metrics are the same as src/analyze_run (events + summary), plus the longest full-lock time per state.

Run (from the repository root):
    python -m src.replay results/real_20261222_003435 results/real_20261221_235038
    python -m src.replay results/real_20261222_003435 --video          # detector too (needs original.mp4)
    python -m src.replay results/real_20261222_003435 --as-recorded    # settings of the run itself
"""

import argparse
import csv
import json
from pathlib import Path

from src.analyze_run import FULL_LOCK, find_events, summarize
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.speed_meter import SpeedMeter

PROFILES = Path(__file__).resolve().parent.parent / "config" / "profiles.json"
RESTART_GAP_S = 1.0      # a longer gap between two frames = the run was paused: start the controller again


def _f(row, key, default=0.0):
    """A number from a telemetry row, or `default`."""
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def load_run(run_dir):
    """(telemetry rows, race.json) of a recorded run."""
    run_dir = Path(run_dir)
    with open(run_dir / "telemetry.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    race = json.loads((run_dir / "race.json").read_text(encoding="utf-8")) if (run_dir / "race.json").exists() else {}
    return rows, race


def recorded_config(race) -> ControllerConfig:
    """The settings the run itself used (race.json), with the real profile's give-up time."""
    real = json.loads(PROFILES.read_text(encoding="utf-8"))["real"]
    return ControllerConfig(mode=race.get("driving_mode", "racing"), max_speed=race.get("top_speed", real["top_speed"]),
                            corner_speed=race.get("corner_speed", real["corner_speed"]),
                            give_up_seconds=real["give_up"])


def profile_config(race=None, **override) -> ControllerConfig:
    """Today's real-car profile (config/profiles.json), at the run's top speed so the runs compare fairly."""
    real = json.loads(PROFILES.read_text(encoding="utf-8"))["real"]
    race = race or {}
    kw = {**real.get("controller", {}), "mode": real.get("mode", "racing"),
          "max_speed": race.get("top_speed", real["top_speed"]), "corner_speed": real["corner_speed"],
          "give_up_seconds": real["give_up"], **override}
    return ControllerConfig(**kw)


def detector_config():
    """Today's real-car detector settings (config/profiles.json, "detector")."""
    from src.lane_detector import DetectorConfig
    return DetectorConfig(**json.loads(PROFILES.read_text(encoding="utf-8"))["real"].get("detector", {}))


def lane_from_row(row) -> LaneResult:
    """The detector reading as it was saved in telemetry.csv."""
    n = int(_f(row, "n_dashes"))
    return LaneResult(found=row.get("source", "none") not in ("none", ""), confidence=_f(row, "confidence"),
                      source=row.get("source", "none"), offset=_f(row, "offset"), lookahead=_f(row, "lookahead"),
                      heading=_f(row, "heading"), far=_f(row, "far"), far_distance=_f(row, "far_distance"),
                      dashes=[(0.0, 0.0)] * n)


def _video_lanes(run_dir, n_rows, detector_cfg=None):
    """(lane, picture) of every frame, measured again from the saved video."""
    import cv2
    from src.lane_detector import LaneDetector
    video = Path(run_dir) / "original.mp4"
    if not video.exists():
        video = Path(run_dir) / "original_360p.mp4"   # the small copy kept in git (the detector works at 424 px)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"{run_dir}: no original.mp4 or original_360p.mp4")
    detector = LaneDetector(detector_cfg or detector_config())
    for _ in range(n_rows):
        ok, frame = cap.read()
        if not ok:
            return
        yield detector.detect(frame), frame
    cap.release()


def replay(run_dir, cfg: ControllerConfig = None, video: bool = False, detector_cfg=None):
    """Replay one run. Returns (rows, summary): rows like telemetry.csv (time, frame, state, wheel, speed...)."""
    rows, race = load_run(run_dir)
    cfg = cfg or profile_config(race)
    lanes = _video_lanes(run_dir, len(rows), detector_cfg) if video else ((lane_from_row(r), None) for r in rows)
    ctl, out, prev_t = Controller(cfg), [], None
    meter = SpeedMeter() if video and cfg.floor_reach > 0 else None
    for row, (lane, image) in zip(rows, lanes):
        t = _f(row, "time")
        dt = 1 / 30 if prev_t is None else t - prev_t
        if dt > RESTART_GAP_S:
            ctl = Controller(cfg)                 # the run was paused (e.g. 11.7 s gap in 23:50): fresh start
            dt = 1 / 30
        prev_t = t
        measured = meter.update(image, max(dt, 1e-3)) if meter else None
        cmd = ctl.step(lane, max(dt, 1e-3), measured[0] if measured else None)
        out.append({"time": f"{t:.4f}", "frame": row.get("frame", ""), "state": cmd.state,
                    "wheel": f"{cmd.wheel:.2f}", "speed": f"{cmd.speed:.2f}", "lookahead": f"{lane.lookahead:.4f}",
                    "confidence": f"{lane.confidence:.4f}", "source": lane.source})
    return out, metrics(out)


def metrics(rows):
    """analyze_run's summary + the numbers the regression check compares."""
    events = find_events(rows)
    s = summarize(rows, events)
    locks = {}
    start = None
    for i in range(len(rows) + 1):
        full = i < len(rows) and abs(_f(rows[i], "wheel", 50) - 50) >= FULL_LOCK
        same = full and start is not None and (_f(rows[i], "wheel") > 50) == (_f(rows[start], "wheel") > 50)
        if full and start is None:
            start = i
        elif start is not None and not same:
            seconds = _f(rows[i - 1], "time") - _f(rows[start], "time")
            state = rows[start]["state"]
            locks[state] = max(locks.get(state, 0.0), seconds)
            start = i if full else None
    s["longest_full_lock_s"] = round(max(locks.values(), default=0.0), 2)
    s["longest_full_lock_by_state"] = {k: round(v, 2) for k, v in sorted(locks.items())}
    s["stop_frames"] = s["states"].get("stop", 0)
    return s


def recorded_metrics(run_dir):
    """The numbers of the run as it was driven."""
    rows, _ = load_run(run_dir)
    return metrics(rows)


KEYS = ("lost_percent", "longest_loss_s", "line_lost", "wheel_full_lock", "longest_full_lock_s", "stop_frames", "stops")


def main():
    """Compare what the car did with what today's code would do on the same run."""
    parser = argparse.ArgumentParser(description="Replay recorded real runs through the current code")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--video", action="store_true", help="also run the detector on original.mp4")
    parser.add_argument("--as-recorded", action="store_true", help="use the run's own settings, not today's profile")
    parser.add_argument("--set", nargs="*", default=[], help="controller overrides, e.g. hold_seconds=2.5")
    args = parser.parse_args()
    override = {}
    for item in args.set:
        key, value = item.split("=", 1)
        override[key] = value if key == "mode" else float(value)
    for run in args.runs:
        _, race = load_run(run)
        cfg = recorded_config(race) if args.as_recorded else profile_config(race, **override)
        before = recorded_metrics(run)
        _, after = replay(run, cfg, video=args.video)
        print(f"{run}  ({'video+controller' if args.video else 'controller'}, mode {cfg.mode})")
        print(f"  {'metric':22s} {'recorded':>10s} {'replay':>10s}")
        for key in KEYS:
            print(f"  {key:22s} {before[key]!s:>10s} {after[key]!s:>10s}")
        print(f"  full lock by state     {before['longest_full_lock_by_state']}  ->  {after['longest_full_lock_by_state']}")


if __name__ == "__main__":
    main()

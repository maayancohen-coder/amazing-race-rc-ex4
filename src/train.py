"""Training: search for better settings automatically, instead of guessing them by hand.

The driver has no neural network. What can be "trained" is its settings (gains, speeds, thresholds).
The method is a simple evolution: start from the current settings, try small random changes, keep the best,
repeat. Everything is seeded, so the same command gives the same result.

    python -m src.train controller                 # in the SIMULATOR, with the real car's handicaps
    python -m src.train controller --ideal-car     # ... with the ideal simulator car
    python -m src.train detector                   # on REAL VIDEOS (data/fpv, results/real_*)
    python -m src.train controller --generations 1 --children 4 --seconds 20     # a quick try

Score (higher is better):
    controller  laps in 60 s, like the race in class. Counting STOPS at the first violation.
    detector    % of the frames with a usable line, minus 1 for every jump of the line per minute
                (without the penalty, training would simply learn to accept wrong lines).

Training and validation are separate: settings are chosen on the training set only, and then compared with
the current settings on a validation set they never saw. The verdict is ADOPT only if they win there too.
Detector settings must also not drive worse in the simulator.
Nothing is changed automatically: the result is saved in results/training_<target>_<date_time>.csv / .json,
and a person decides whether to copy the numbers into the code.
"""

import argparse
import csv
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from datetime import datetime
from pathlib import Path

from sim.config import SimConfig, real_car_config
from sim.simulator import Simulator
from src.benchmark_video import find_videos, measure, video_name
from src.controller import Controller, ControllerConfig
from src.lane_detector import DetectorConfig, LaneDetector

# setting: (lowest, highest) value the training may try
SPACE = {
    "controller": {"k_lookahead": (0.6, 2.0), "k_offset": (0.1, 1.0), "k_derivative": (0.0, 0.15),
                   "corner_speed": (18.0, 70.0), "curve_gain": (0.8, 3.5), "brake_per_meter": (20.0, 80.0),
                   "outside": (0.0, 0.6), "inside": (0.0, 0.5)},
    "detector": {"min_contrast": (20, 50), "line_kernel": (13, 31), "dash_max_length": (35, 70),
                 "max_link_gap": (60, 140), "horizon_band": (0.0, 0.2)},
}
REAL_CAR = {"max_speed": 40.0, "corner_speed": 26.0, "give_up_seconds": 4.0}    # config/profiles.json

# (track, style, camera-noise seed). chicane is only in the validation set: a track never trained on.
TRAIN_RUNS = [("oval", "pink", 0), ("wavy", "white", 0), ("serpentine", "black", 0), ("serpentine", "pink_lines", 1)]
VALID_RUNS = [("oval", "white", 10), ("wavy", "pink", 11), ("chicane", "white", 12), ("chicane", "pink_lines", 13),
              ("serpentine", "white", 14), ("serpentine", "pink", 15)]


# ---------------------------------------------------------------- score
def drive_score(job):
    """Laps driven before the first violation, at most `seconds` of simulated time."""
    (track, style, seed), controller, detector, real_car, seconds = job
    config = real_car_config() if real_car else SimConfig()
    config.camera.noise_seed = seed
    sim = Simulator(track, style=style, config=config)
    settings = {**(REAL_CAR if real_car else {}), **controller}
    eyes, driver = LaneDetector(DetectorConfig(**detector)), Controller(ControllerConfig(**settings))
    frame, state = sim.reset()
    length, driven, before = sim.track.length, 0.0, state.distance
    dt = 1 / 30
    while state.time < seconds:
        command = driver.step(eyes.detect(frame), dt)
        frame, state = sim.step(command.wheel, command.speed, dt)
        step = (state.distance - before + length / 2) % length - length / 2    # passing the start line is not -1 lap
        driven, before = driven + step, state.distance
        if sim.violations.log:
            break
    return max(0.0, driven / length)


def video_score(job):
    """How good these detector settings are on one video: usable frames minus jumps."""
    path, detector, max_frames = job
    row = measure(path, detector, max_frames)
    return None if row is None else row["usable_percent"] - row["jumps_per_min"]


# ---------------------------------------------------------------- search
def current_settings(target, real_car=True):
    """The settings used today, the starting point of the training."""
    defaults = ControllerConfig() if target == "controller" else DetectorConfig()
    values = {name: getattr(defaults, name) for name in SPACE[target]}
    if target == "controller" and real_car:
        values.update({k: v for k, v in REAL_CAR.items() if k in values})
    return values


def mutate(parent, target, rng, strength):
    """A child: about half of the settings move by up to `strength` of their range."""
    child = dict(parent)
    names = [n for n in SPACE[target] if rng.random() < 0.5] or [rng.choice(list(SPACE[target]))]
    for name in names:
        low, high = SPACE[target][name]
        value = child[name] + rng.gauss(0, strength) * (high - low)
        value = min(high, max(low, value))
        child[name] = _typed(target, name, value)
    return child


def _typed(target, name, value):
    """`value` in the type of this setting (int, float or bool)."""
    config = ControllerConfig if target == "controller" else DetectorConfig
    kind = {f.name: f.type for f in fields(config)}[name]
    if kind in (int, "int"):
        value = int(round(value))
        return value | 1 if name == "line_kernel" else value      # the kernel size must be odd
    return round(value, 3)


def evolve(start, target, score, generations, children, seed, log=None):
    """score(list of settings) -> list of numbers. Returns (best settings, its score, start score)."""
    rng = random.Random(seed)
    best, best_score = dict(start), score([start])[0]
    first = best_score
    if log:
        log(0, 0, best, best_score, True)
    for generation in range(1, generations + 1):
        strength = 0.25 / generation            # large steps first, fine tuning later
        group = [mutate(best, target, rng, strength) for _ in range(children)]
        scores = score(group)
        top = max(range(children), key=lambda i: scores[i])
        improved = scores[top] > best_score
        for i, (child, value) in enumerate(zip(group, scores)):
            if log:
                log(generation, i + 1, child, value, improved and i == top)
        if improved:
            best, best_score = group[top], scores[top]
    return best, best_score, first


def mean(values):
    """The mean without the None values."""
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def split_videos(videos):
    """Every third video is kept for validation."""
    return [v for i, v in enumerate(videos) if i % 3 != 2], [v for i, v in enumerate(videos) if i % 3 == 2]


# ---------------------------------------------------------------- program
def main():
    """Try small random changes, keep the better ones, and check the winner on data it was not trained on."""
    parser = argparse.ArgumentParser(description="Train the driver's settings (simulator) or the detector's (videos)")
    parser.add_argument("target", choices=sorted(SPACE))
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--children", type=int, default=8, help="settings tried per generation")
    parser.add_argument("--seconds", type=float, default=60.0, help="length of a simulated race")
    parser.add_argument("--ideal-car", action="store_true", help="train without the real car's handicaps")
    parser.add_argument("--videos", nargs="+", help="videos or run folders (default: all the real videos)")
    parser.add_argument("--max-frames", type=int, default=600, help="frames used of each video (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    real_car = not args.ideal_car
    start = current_settings(args.target, real_car)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    out = Path("results") / f"training_{args.target}_{stamp}"
    out.parent.mkdir(exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.jobs) as pool, \
            open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["generation", "child", "score", "best", *start])
        writer.writeheader()

        def log(generation, child, settings, score, best):
            writer.writerow({"generation": generation, "child": child, "score": round(score, 3),
                             "best": best, **settings})
            f.flush()
            print(f"gen {generation} child {child}: {score:7.3f} {'<- best' if best else ''}", flush=True)

        def drive(group, runs, as_detector=False):
            jobs = [(run, {} if as_detector else s, s if as_detector else {}, real_car, args.seconds)
                    for s in group for run in runs]
            results = list(pool.map(drive_score, jobs))
            return [results[i * len(runs):(i + 1) * len(runs)] for i in range(len(group))]

        def watch(group, videos):
            results = list(pool.map(video_score, [(v, s, args.max_frames) for s in group for v in videos]))
            return [results[i * len(videos):(i + 1) * len(videos)] for i in range(len(group))]

        report = {"target": args.target, "seed": args.seed, "generations": args.generations,
                  "children": args.children, "real_car": real_car}
        if args.target == "controller":
            best, best_score, first = evolve(
                start, args.target, lambda g: [mean(r) for r in drive(g, TRAIN_RUNS)],
                args.generations, args.children, args.seed, log)
            before, after = drive([start, best], VALID_RUNS)
            names = ["{} {} seed {}".format(*r) for r in VALID_RUNS]
            ok = mean(after) > mean(before)
        else:
            videos = [v for v in find_videos(args.videos) if measure(v, max_frames=1)]
            train, valid = split_videos(videos)
            if not valid:
                raise SystemExit("Training on videos needs at least 3 readable videos")
            print("training:  ", ", ".join(map(video_name, train)))
            print("validation:", ", ".join(map(video_name, valid)))
            best, best_score, first = evolve(
                start, args.target, lambda g: [mean(r) for r in watch(g, train)],
                args.generations, args.children, args.seed, log)
            before, after = watch([start, best], valid)
            names = [video_name(v) for v in valid]
            sim_before, sim_after = (mean(r) for r in drive([start, best], VALID_RUNS, as_detector=True))
            report["simulator_laps"] = {"before": round(sim_before, 3), "after": round(sim_after, 3)}
            print(f"simulator check: {sim_before:.2f} -> {sim_after:.2f} laps")
            ok = mean(after) > mean(before) and sim_after >= sim_before

    changed = {k: v for k, v in best.items() if v != start[k]}
    ok = ok and bool(changed)
    report.update({
        "training": {"before": round(first, 3), "after": round(best_score, 3)},
        "validation": {"before": round(mean(before), 3), "after": round(mean(after), 3),
                       "runs": {n: [None if b is None else round(b, 3), None if a is None else round(a, 3)]
                                for n, b, a in zip(names, before, after)}},
        "changed": {k: {"before": start[k], "after": v} for k, v in changed.items()},
        "verdict": "ADOPT" if ok else "KEEP CURRENT"})
    Path(f"{out}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\ntraining   {first:.3f} -> {best_score:.3f}\nvalidation {mean(before):.3f} -> {mean(after):.3f}")
    print(f"verdict: {report['verdict']}")
    print("settings:", " ".join(f"--set {k}={v}" for k, v in changed.items()) or "no change")
    print(f"Saved {out}.csv and {out}.json")


if __name__ == "__main__":
    main()

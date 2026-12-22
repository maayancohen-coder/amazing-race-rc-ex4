"""PYTHONPATH=. python tests/turn_bench.py > runs.jsonl (run from each revision)."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from sim import Simulator
from sim.config import real_car_config
from sim.track import Track
from src.controller import Controller
from src.drive import parse_args
from src.driving_options import controller_config
from src.lane_detector import LaneDetector
from src.race import load_profile


def run(job):
    track, seed = job
    cv2.setNumThreads(1)
    cfg = real_car_config()
    cfg.camera.noise_seed = seed
    sim = Simulator(track, style="pink_mat", config=cfg)
    frame, state = sim.reset()
    args = parse_args(["--vehicle", "real", "--no-memory"])
    settings = controller_config(args)
    profile = load_profile("real")
    assert args.no_memory and settings.mode == "center" and not args.compensate
    assert all(getattr(settings, k) == v for k, v in profile["controller"].items())
    assert (settings.max_speed, settings.corner_speed, settings.give_up_seconds) == (40, 26, 4)
    assert (cfg.camera.delay, cfg.car.max_steer, cfg.car.steer_left) == (.188, 24, .63)
    det, ctl = LaneDetector(), Controller(settings)
    dt = .04
    rows = []
    while not state.lap and state.time < 45:
        start = time.perf_counter()
        lane = det.detect(frame)
        cmd = ctl.step(lane, dt)
        ms = (time.perf_counter() - start) * 1000
        rows.append([state.time, state.distance, state.offset, state.lane_departure,
                     not lane.found or lane.confidence < settings.min_confidence,
                     lane.lookahead, cmd.wheel, cmd.speed, ms])
        frame, state = sim.step(cmd.wheel, cmd.speed, dt)
        if cmd.state == "stop":
            break
    return dict(track=track, seed=seed, laps=state.lap, seconds=state.time,
                violations=len(sim.violations.log), departures=state.departures, rows=rows)


if __name__ == "__main__":
    seeds = list(map(int, sys.argv[1:])) or [7, 31, 83]
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(run, [(track, seed) for seed in seeds for track in Track.available()]):
            print(json.dumps(result, default=float), flush=True)

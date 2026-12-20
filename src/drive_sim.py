"""Autonomous driving in the simulator using camera frames only (To Do item 5).

The car is driven by the same LaneDetector + Controller used on the real videos.
The simulator's ground truth is used only to measure the result (laps, lane departures).

Usage (from the repository root):
    python -m src.drive_sim                                   # choose a track from the menu
    python -m src.drive_sim --track wavy --style black --laps 3
    python -m src.drive_sim --track chicane --headless --laps 2 --record

Keys: SPACE = emergency stop on/off (FR-18), R = reset, Q or ESC = quit.
Violations (lane departure, off track, collision, wrong way) flash on screen;
add --sound to also beep. With --record they are saved in violations.csv.
With --record, the race is saved in results/sim_<track>_<style>/ (original video,
overlay video, commands.csv, telemetry.csv).
"""

import argparse
import csv
import time

import cv2
import numpy as np

from sim.run_sim import KEYS, telemetry_panel
from sim.menu import choose_track
from sim.config import SimConfig
from sim.simulator import Simulator
from sim.track import STYLES, Track
from sim.violations import beep, draw_alert
from src.controller import Controller
from src.driving_options import add_driving_args, controller_config, make_memory, save_if_learned
from src.lane_detector import LaneDetector
from src.overlay import draw_overlay
from src.recorder import RaceRecorder

TELEMETRY = ["wheel", "speed", "state", "track_type", "source", "confidence", "offset", "lookahead",
             "heading", "far", "far_distance", "n_dashes", "target", "visible_m", "horizon_s", "process_ms", "true_offset_cm", "lap", "lap_time", "departures", "collisions",
             "violation"]


def write_violations(path, log):
    """One row per violation: when it happened, which rule, and details."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "frame", "violation", "detail"])
        for v in log:
            writer.writerow([f"{v.time:.3f}", v.frame, v.kind, v.detail])


def main():
    parser = argparse.ArgumentParser(description="Vision-based autonomous driving in the simulator")
    parser.add_argument("--track", choices=Track.available(),
                        help="track name; without it a menu opens to choose the track")
    parser.add_argument("--style", default="white", choices=sorted(STYLES))
    parser.add_argument("--obstacles", action="store_true")
    parser.add_argument("--laps", type=int, default=0, help="stop after this many laps (0 = never)")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this much simulated time (0 = never)")
    parser.add_argument("--headless", action="store_true", help="no window")
    parser.add_argument("--record", action="store_true", help="save videos and CSV files in results/")
    parser.add_argument("--sound", action="store_true", help="beep when a violation happens")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--latency", type=float, default=0.0,
                        help="video delay [ms], like the real WiFi camera; the controller compensates for it")
    parser.add_argument("--no-compensation", action="store_true", help="with --latency: do not compensate")
    add_driving_args(parser)
    args = parser.parse_args()

    if args.track is None:
        if args.headless:
            parser.error("--headless needs --track")
        choice = choose_track(args.style, args.obstacles)
        if choice is None:
            return
        args.track, args.style, args.obstacles = choice
    sim_config = SimConfig()
    sim_config.camera.delay = args.latency / 1000.0
    sim = Simulator(args.track, style=args.style, obstacles=args.obstacles, config=sim_config)
    frame, state = sim.reset()
    memory = make_memory(args, default_name=args.track)
    detector, controller = LaneDetector(), Controller(controller_config(args), memory=memory)
    if not args.no_compensation:
        controller.cfg.latency = args.latency / 1000.0
    dt = 1.0 / args.fps
    recorder = None
    if args.record:
        h, w = frame.shape[:2]
        recorder = RaceRecorder(f"results/sim_{args.track}_{args.style}", args.fps, (w, h), telemetry_columns=TELEMETRY)

    fps = 0.0
    while True:
        loop_start = time.perf_counter()
        lane = detector.detect(frame)
        cmd = controller.step(lane, dt)
        process_ms = (time.perf_counter() - loop_start) * 1000

        save_if_learned(memory)
        overlay = draw_overlay(frame, lane, cmd, [f"lap {state.lap}  lap time {state.lap_time:5.2f} s",
                                                  f"processing {process_ms:4.1f} ms",
                                                  memory.status() if memory else "track memory off"],
                               mode=args.mode.capitalize())
        overlay = draw_alert(overlay, sim.violations.recent(state.time), state.time)
        if recorder:
            recorder.write(state.time, state.frame, frame, overlay, cmd.wheel, cmd.speed, {
                "wheel": cmd.wheel, "speed": cmd.speed, "state": cmd.state, "track_type": lane.track_type,
                "source": lane.source, "confidence": lane.confidence, "offset": lane.offset,
                "lookahead": lane.lookahead, "heading": lane.heading, "far": lane.far, "far_distance": lane.far_distance,
                "n_dashes": len(lane.dashes), "target": cmd.target, "visible_m": cmd.visible_m,
                "horizon_s": cmd.horizon_s, "process_ms": process_ms, "true_offset_cm": state.offset * 100, "lap": state.lap, "lap_time": state.lap_time,
                "departures": state.departures, "collisions": state.collisions,
                "violation": "+".join(v.kind for v in state.new_violations)})

        frame, state = sim.step(cmd.wheel, cmd.speed, dt)
        if state.new_violations and args.sound:
            beep()

        if (args.laps and state.lap >= args.laps) or (args.seconds and state.time >= args.seconds):
            break
        if args.headless:
            if state.time > 600:
                break
            continue

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - loop_start, 1e-6)
        cv2.imshow("Amazing Race - autonomous", np.hstack([overlay, telemetry_panel(sim, fps, overlay.shape[0])]))
        remaining_ms = dt * 1000 - (time.perf_counter() - loop_start) * 1000
        action = KEYS.get(cv2.waitKeyEx(max(1, int(remaining_ms))))
        if action == "quit":
            break
        if action == "stop":
            controller.emergency_stop = not controller.emergency_stop
        elif action == "reset":
            frame, state = sim.reset()
            controller.reset()

    if recorder:
        recorder.close()
        write_violations(recorder.dir / "violations.csv", sim.violations.log)
    if not args.headless:
        cv2.destroyAllWindows()
    print(f"Track: {sim.track.name} ({sim.style}), length {sim.track.length:.2f} m")
    print(f"Laps: {state.lap}  lap times: {[round(t, 2) for t in state.lap_times]}")
    print(sim.violations.summary())
    for v in sim.violations.log:
        print(f"  {v.time:7.2f} s  {v.label:15s} {v.detail}")
    if recorder:
        print(f"Recorded in {recorder.dir}/")


if __name__ == "__main__":
    main()

"""Run the simulator in a window.

Examples (from the repository root):
    python -m sim.run_sim                          # choose a track from the menu, drive with the keyboard
    python -m sim.run_sim --track wavy --style black --obstacles
    python -m sim.run_sim --auto                   # ground-truth autopilot (tests the simulator itself)
    python -m sim.run_sim --auto --headless --laps 3   # no window: print lap times and FPS

Keys (click the simulator window first):
      Up/Down or W/S = faster/slower (keep pressing Down to reverse), Left/Right or A/D = steer,
      SPACE = center wheel and stop, R = reset, Q or ESC = quit.
      Arrow keys work with any keyboard language (Hebrew or English).

NOTE: the autopilot uses the simulator's ground truth (it knows exactly where
the track is). It exists only to test the simulator. The real controller will
see camera frames only.
"""

import argparse
import math
import time

import cv2
import numpy as np

from sim.config import real_car_config
from sim.menu import choose_track
from sim.simulator import Simulator
from sim.track import STYLES, Track
from sim.violations import LABELS, beep, draw_alert
from src.controller import Command
from src.drive_manual import manual_view
from src.lane_detector import LaneDetector


# Key codes -> actions. Arrow keys work with any keyboard language;
# letters are listed for both English and Hebrew layouts (W/S/A/D/R/Q = '/ד/ש/ג/ר//).
_ARROWS = {
    "faster": (2490368, 65362), "slower": (2621440, 65364),   # up / down  (Windows, Linux)
    "left": (2424832, 65361), "right": (2555904, 65363),      # left / right
}
_LETTERS = {
    "faster": "wW'", "slower": "sSד", "left": "aAש", "right": "dDג",
    "reset": "rRר", "quit": "qQ/", "stop": " ",
}
KEYS = {code: action for action, codes in _ARROWS.items() for code in codes}
KEYS.update({ord(ch): action for action, chars in _LETTERS.items() for ch in chars})
KEYS[27] = "quit"  # ESC


def ground_truth_autopilot(sim: Simulator, lookahead: float = 0.25, base_speed: float = 60.0):
    """Pure-pursuit on the true middle line. Returns (wheel, speed) in %."""
    track, st, car_cfg = sim.track, sim.state, sim.cfg.car
    i = track.locate(st.x, st.y, hint=sim._index).index
    j = (i + int(lookahead / track.SPACING)) % len(track.centerline)
    tx, ty = track.centerline[j]
    dx, dy = tx - st.x, ty - st.y
    c, s = math.cos(st.heading), math.sin(st.heading)
    fwd, left = dx * c + dy * s, -dx * s + dy * c
    curvature = 2 * left / max(fwd ** 2 + left ** 2, 1e-6)
    steer = math.atan(curvature * car_cfg.wheelbase)
    wheel = 50.0 - math.degrees(steer) / car_cfg.max_steer * 50.0

    ahead = track.curvature[[(i + k) % len(track.centerline) for k in range(0, 120, 10)]]
    sharpness = min(1.0, float(np.abs(ahead).max()) * 0.2)   # 0 on straights, 1 at radius 0.2 m
    speed = base_speed * (1.0 - 0.45 * sharpness)
    return wheel, speed


def telemetry_panel(sim: Simulator, fps: float, height: int) -> np.ndarray:
    """The panel beside the picture: small map, state, lap times and violations."""
    st = sim.state
    panel = np.full((height, 300, 3), 30, np.uint8)
    minimap = sim.render_topdown(280)
    panel[10:10 + minimap.shape[0], 10:10 + minimap.shape[1]] = minimap
    lines = [
        f"track: {sim.track.name} ({sim.style})",
        f"wheel: {st.wheel:5.1f} %   speed: {st.speed:5.1f} %",
        f"speed: {st.speed_mps:4.2f} m/s",
        f"offset: {st.offset * 100:+5.1f} cm",
        f"lap: {st.lap}   lap time: {st.lap_time:5.2f} s",
        f"last lap: {st.lap_times[-1]:5.2f} s" if st.lap_times else "last lap: -",
        f"FPS: {fps:4.1f}",
        "violations:",
    ]
    counts = sim.violations.counts()
    y = 20 + minimap.shape[0]
    for text in lines:
        cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        y += 20
    for kind, label in LABELS.items():
        active = kind in sim.violations.active
        color = (60, 60, 255) if active else ((230, 230, 230) if counts[kind] else (130, 130, 130))
        cv2.putText(panel, f"  {label.lower()}: {counts[kind]}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color, 2 if active else 1, cv2.LINE_AA)
        y += 18
    return panel


def hud_view(sim: Simulator, frame, lane, fps: float, process_ms: float, auto: bool = False):
    """The same HUD as the real car, with the simulator's lap times, speed and violations."""
    st = sim.state
    return manual_view(frame, lane, Command(st.wheel, st.speed, "drive"), {
        "mode": "sim", "driving_mode": "autopilot" if auto else "manual", "top_speed": 100.0, "fps": fps,
        "process_ms": process_ms, "delay_ms": process_ms, "frame": st.frame, "speed_mps": st.speed_mps,
        "true_offset_cm": st.offset * 100, "lap": st.lap, "lap_time": st.lap_time,
        "best_lap": min(st.lap_times) if st.lap_times else "",
        "active_violations": "+".join(sorted(sim.violations.active))})


def main():
    """Drive the simulator with the keyboard, or with the autopilot (`--auto`)."""
    parser = argparse.ArgumentParser(description="FPV RC car simulator")
    parser.add_argument("--track", choices=Track.available(),
                        help="track name; without it a menu opens to choose the track")
    parser.add_argument("--style", default=None, choices=sorted(STYLES), help="default: the colors of the track, or white")
    parser.add_argument("--car", default="real", choices=["real", "ideal"],
                        help="real = moves and sees like the real car (default), ideal = the simple car (--auto uses it)")
    parser.add_argument("--obstacles", action="store_true", help="place the track's obstacles")
    parser.add_argument("--auto", action="store_true", help="ground-truth autopilot (simulator test only)")
    parser.add_argument("--headless", action="store_true", help="no window (use with --auto)")
    parser.add_argument("--laps", type=int, default=0, help="stop after this many laps (0 = never)")
    parser.add_argument("--fps", type=float, default=30.0, help="simulation frame rate")
    parser.add_argument("--record", metavar="FILE.mp4", help="save the FPV video")
    parser.add_argument("--sound", action="store_true", help="beep when a violation happens")
    args = parser.parse_args()

    if args.track is None:
        if args.headless:
            parser.error("--headless needs --track")
        choice = choose_track(args.style or "class_mat", args.obstacles)
        if choice is None:
            return
        args.track, args.style, args.obstacles = choice
    if args.style is None:
        args.style = Track.load(args.track).best_style or "white"
    real_like = args.car == "real" and not args.auto
    sim = Simulator(args.track, style=args.style, obstacles=args.obstacles, config=real_car_config() if real_like else None)
    frame, state = sim.reset()
    dt = 1.0 / args.fps
    wheel, speed = 50.0, 0.0
    writer = None
    if args.record:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

    detector = LaneDetector()
    fps, t_last = 0.0, time.perf_counter()
    while True:
        loop_start = time.perf_counter()
        if args.auto:
            wheel, speed = ground_truth_autopilot(sim)
        if real_like:
            dt = sim.frame_interval()
        frame, state = sim.step(wheel, speed, dt)
        if state.new_violations and args.sound:
            beep()
        if writer:
            writer.write(frame)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now

        if args.laps and state.lap >= args.laps:
            break
        if args.headless:
            if state.time > 600:
                print("Stopped: 10 minutes of simulated time without finishing.")
                break
            continue

        start = time.perf_counter()
        lane = detector.detect(frame)
        shown = hud_view(sim, frame, lane, fps, (time.perf_counter() - start) * 1000, args.auto)
        shown = draw_alert(shown, sim.violations.recent(state.time), state.time)
        view = np.hstack([shown, telemetry_panel(sim, fps, frame.shape[0])])
        cv2.imshow("Amazing Race - simulator", view)
        # wait only for what is left of this frame's time slot, so the loop runs at --fps
        remaining_ms = dt * 1000 - (time.perf_counter() - loop_start) * 1000
        action = KEYS.get(cv2.waitKeyEx(max(1, int(remaining_ms))))
        if action == "quit":
            break
        if action == "reset":
            frame, state = sim.reset()
            detector.reset()
            wheel, speed = 50.0, 0.0
        elif action == "faster":
            speed = min(100.0, speed + 10)
        elif action == "slower":
            speed = max(-sim.cfg.car.max_reverse, speed - 10)   # below 0 = reverse
        elif action == "left":
            wheel = max(0.0, wheel - 10)
        elif action == "right":
            wheel = min(100.0, wheel + 10)
        elif action == "stop":
            wheel, speed = 50.0, 0.0

    if writer:
        writer.release()
    if not args.headless:
        cv2.destroyAllWindows()
    print(f"Track: {sim.track.name} ({sim.style}), length {sim.track.length:.2f} m")
    print(f"Laps: {state.lap}  lap times: {[round(t, 2) for t in state.lap_times]}")
    print(sim.violations.summary())
    for v in sim.violations.log:
        print(f"  {v.time:7.2f} s  {v.label:15s} {v.detail}")
    print(f"Rendering speed: {fps:.1f} FPS")


if __name__ == "__main__":
    main()

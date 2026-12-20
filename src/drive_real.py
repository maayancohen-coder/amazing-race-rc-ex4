"""Autonomous driving on the real car: the same detector and controller as in the simulator.

Before running: turn the car on, connect the laptop to the car's WiFi, and put the car
on the track. FIRST TIME: lift the car (wheels off the ground) and check that the wheels
turn the right way.

Run (from the repository root):
    python -m src.drive_real                       # starts PAUSED - press ENTER to drive
    python -m src.drive_real --record              # save the race in results/real_<time>/
    python -m src.drive_real --top-speed 50 --corner-speed 32   # faster (defaults: 40 / 26 %)
    python -m src.drive_real --compensate          # compensate for the measured video delay (experimental)

VIDEO DELAY: the picture is old when it arrives (camera + WiFi + decoder). Measure it once with
python -m src.measure_latency; it is saved in results/latency.json and shown on screen with the
program's own delay (telemetry: delay_ms). With --compensate the controller steers and brakes for
where the car is NOW, not where the picture shows it (Issue #10). It is OFF by default: on the mat
it did not help yet (results/real_20261214_205202 without, real_20261214_205234 with).

The real car is much faster than the camera at the same Speed %: above ~40 % it ran off the
mat in curves (results/real_20261214_151804). Start with the defaults and raise with the Up arrow.

Keys (click the video window first):
    ENTER          start driving (the car does not move before this)
    SPACE          pause / emergency stop  (ENTER to continue)
    Up / Down      faster / slower: top speed +-5 %, corner speed in proportion
    Q / ESC        quit (the car is stopped first)
"""

import argparse
import time
from dataclasses import replace
from datetime import datetime

import cv2

from sim.ui_keys import ENTER, ESC, is_arrow, is_key
from src.car_link import CarLink
from src.controller import Controller
from src.driving_options import add_driving_args, controller_config, make_memory, save_if_learned
from src.drive_manual import add_link_args, link_config
from src.lane_detector import LaneDetector
from src.measure_latency import saved_latency_ms
from src.overlay import draw_overlay
from src.recorder import RaceRecorder

REAL_TOP_SPEED = 40.0      # [%] safe defaults for the real car (the simulator uses faster ones)
REAL_CORNER_SPEED = 26.0
REAL_GIVE_UP = 4.0         # [s] searching longer than this = the car left the mat: stop (ENTER to drive on)

TELEMETRY =["wheel", "speed", "state", "track_type", "source", "confidence", "offset", "lookahead",
             "heading", "far", "far_distance", "n_dashes", "target", "visible_m", "horizon_s", "process_ms", "frame_age_ms", "delay_ms", "steer_byte", "throttle_byte"]


def main():
    parser = argparse.ArgumentParser(description="Autonomous driving on the real car")
    add_link_args(parser)
    add_driving_args(parser, top_speed=REAL_TOP_SPEED, corner_speed=REAL_CORNER_SPEED, give_up=REAL_GIVE_UP)
    parser.add_argument("--latency", type=float, default=None,
                        help="camera delay [ms] (default: the last measurement, results/latency.json)")
    parser.add_argument("--compensate", action="store_true",
                        help="compensate for the video delay (experimental, off by default)")
    parser.add_argument("--speed-scale", type=float, default=None,
                        help="car speed at Speed 100%% [m/s] (turns the delay into a distance)")
    args = parser.parse_args()
    camera_ms = args.latency if args.latency is not None else saved_latency_ms()
    if camera_ms is None:
        print("The camera delay was never measured: no compensation. Run  python -m src.measure_latency")
        camera_ms, measured = 0.0, False
    else:
        print(f"Camera delay {camera_ms:.0f} ms - " + ("compensating" if args.compensate else
              "not compensating (add --compensate to try)"))
        measured = True

    print(f"Connecting to the car: video {args.rtsp}, commands {args.ip}:{args.port} ...")
    with CarLink(link_config(args)) as car:
        memory = make_memory(args, default_name="real_track")
        detector, controller = LaneDetector(), Controller(controller_config(args), memory=memory)
        if args.speed_scale:
            controller.cfg.speed_scale = args.speed_scale
        program_ms = 10.0                     # smoothed time from receiving a frame to sending its command
        armed = False
        recorder, t0, prev_t, total_frames = None, time.monotonic(), None, 0
        print("Connected. The car is PAUSED. Click the video window and press ENTER to start, SPACE to stop.")
        try:
            while True:
                frame, received, frame_id = car.read()
                if frame is None:
                    print("No video for 2 seconds - stopping. Check the WiFi connection.")
                    car.drive(50.0, 0.0)
                    continue
                start = time.monotonic()
                dt = 1 / 25 if prev_t is None else max(1e-3, received - prev_t)
                prev_t = received

                lane = detector.detect(frame)
                cmd = controller.step(lane, dt)
                if not armed:
                    cmd = replace(cmd, speed=0.0, state="e-stop")
                speed = max(-args.max_speed, min(args.max_speed, cmd.speed))
                car.drive(cmd.wheel, speed)
                process_ms = (time.monotonic() - start) * 1000
                age_ms = (time.monotonic() - received) * 1000
                # total delay = camera (measured) + this program; the controller predicts over all of it
                program_ms = 0.9 * program_ms + 0.1 * age_ms
                delay_ms = camera_ms + age_ms
                controller.cfg.latency = (camera_ms + program_ms) / 1000.0 if measured and args.compensate else 0.0

                steering_byte, throttle_byte = car.last_bytes
                if armed:
                    save_if_learned(memory)
                status = "DRIVING" if armed else "PAUSED - press ENTER to drive"
                cfg = controller.cfg
                info = [status, f"top {cfg.max_speed:.0f}%  corner {cfg.corner_speed:.0f}%   processing {process_ms:4.1f} ms   frame age {age_ms:4.0f} ms",
                        f"video {car.video_fps:4.1f} FPS   longest gap {car.video_gap_ms:4.0f} ms   "
                        f"skipped {car.frames_skipped}",
                        (f"delay {delay_ms:4.0f} ms = camera {camera_ms:.0f} + program {age_ms:.0f}" if measured
                         else f"delay: camera not measured (python -m src.measure_latency) + program {age_ms:.0f} ms"),
                        memory.status() if memory else "track memory off"]
                overlay = draw_overlay(frame, lane, replace(cmd, speed=speed),
                                       info, mode=args.mode.capitalize())
                cv2.imshow("Real car - autonomous (click here)", overlay)

                if args.record and armed:
                    if recorder is None:
                        h, w = frame.shape[:2]
                        out = f"results/real_{datetime.now():%Y%m%d_%H%M%S}"
                        recorder = RaceRecorder(out, 25, (w, h), telemetry_columns=TELEMETRY)
                        t0 = received
                        print(f"Recording to {out}/")
                    recorder.write(received - t0, total_frames, frame, overlay, cmd.wheel, speed, {
                        "wheel": cmd.wheel, "speed": speed, "state": cmd.state, "track_type": lane.track_type,
                        "source": lane.source, "confidence": lane.confidence, "offset": lane.offset,
                        "lookahead": lane.lookahead, "heading": lane.heading, "far": lane.far, "far_distance": lane.far_distance,
                        "n_dashes": len(lane.dashes), "target": cmd.target, "visible_m": cmd.visible_m,
                        "horizon_s": cmd.horizon_s, "process_ms": process_ms, "frame_age_ms": age_ms, "delay_ms": delay_ms, "steer_byte": steering_byte, "throttle_byte": throttle_byte})
                    total_frames += 1

                key = cv2.waitKeyEx(1)
                if key == ESC or is_key(key, "q"):
                    break
                if key in ENTER:
                    armed = True
                    controller.reset()
                    # learn the track surface from NOW (the car is on the mat): while paused the car is
                    # carried around and the camera may see the floor (results/real_20261214_204137)
                    detector.reset()
                elif key == ord(" "):
                    armed = False
                elif is_arrow(key, "up") or is_arrow(key, "down"):
                    cfg = controller.cfg
                    top = cfg.max_speed + (5 if is_arrow(key, "up") else -5)
                    top = max(10.0, min(args.max_speed, top))
                    cfg.corner_speed = cfg.corner_speed * top / cfg.max_speed     # keep the same ratio
                    cfg.max_speed = top
                    print(f"Speed: top {cfg.max_speed:.0f}%  corner {cfg.corner_speed:.0f}%")

        finally:
            # always close the files, even after an error or Ctrl+C (otherwise the videos cannot be played)
            if recorder:
                recorder.close()
                print(f"Recorded {total_frames} frames in {recorder.dir}/")
    cv2.destroyAllWindows()
    print("Car stopped. Bye.")


if __name__ == "__main__":
    main()

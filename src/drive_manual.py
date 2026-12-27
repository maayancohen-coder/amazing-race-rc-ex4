"""Drive the real car with the keyboard (first connection test and calibration).

Before running: turn the car on and connect the laptop to the car's WiFi.
Run (from the repository root):
    python -m src.drive_manual                    # drive, with lane detection shown on the video
    python -m src.drive_manual --record           # also save video + commands in results/manual_<time>/
    python -m src.drive_manual --steer-invert     # if Wheel > 50 turns the car left
    python -m src.drive_manual --max-speed 25     # lower safety limit

Keys (click the video window first):
    Up / Down      Speed +-5 %  (below 0 = reverse)
    Left / Right   Wheel -+5 %
    C              center the wheel (Wheel = 50)
    SPACE          stop (Speed = 0)
    Q / ESC        quit (the car is stopped first)

The window shows the same HUD as autonomous driving, plus the exact bytes sent to the car
(bottom right) - useful for calibration (Issue #6).
"""

import argparse
import time
from datetime import datetime

import cv2

from sim.ui_keys import ESC, is_arrow, is_key
from src.car_link import CarLink, CarLinkConfig
from src.controller import Command
from src.horizon import CameraGeometry, visible_distance
from src.hud import draw_hud
from src.lane_detector import LaneDetector, LaneResult
from src.measure_latency import saved_latency_ms
from src.recorder import RaceRecorder


def add_link_args(parser, record: bool = True, max_speed: float = None):
    """The car's connection and calibration options. `parser` may also be an argument group."""
    parser.add_argument("--ip", default=CarLinkConfig.ip)
    parser.add_argument("--port", type=int, default=CarLinkConfig.control_port)
    parser.add_argument("--rtsp", default=CarLinkConfig.rtsp_url)
    parser.add_argument("--max-speed", type=float,
                        default=CarLinkConfig.max_speed if max_speed is None else max_speed, help="safety limit on |Speed| [%%]")
    parser.add_argument("--steer-invert", action="store_true", help="use if Wheel > 50 turns the car left")
    parser.add_argument("--throttle-invert", action="store_true", help="use if positive Speed drives backward")
    parser.add_argument("--throttle-max", type=lambda v: int(v, 0), default=CarLinkConfig.throttle_forward_max,
                        help="throttle change from stop at Speed 100%% (e.g. 0x40); raise for more top speed")
    parser.add_argument("--steer-range", type=lambda v: int(v, 0), default=CarLinkConfig.steer_range,
                        help="steering byte change from straight at full lock (default 0x40 = bytes 64..192; "
                             "try 0x60 or 0x7F if the wheels can turn further)")
    hexint = lambda v: int(v, 0)
    parser.add_argument("--steer-center", type=hexint, default=CarLinkConfig.steer_center,
                        help="steering byte for straight (default 0x70, measured); change it if Wheel 50 does not drive straight")
    parser.add_argument("--steer-left", type=hexint, default=CarLinkConfig.steer_left_range,
                        help="byte change for full LEFT lock (default 0x6F = byte 1, docs/turns.md)")
    parser.add_argument("--steer-right", type=hexint, default=CarLinkConfig.steer_right_range,
                        help="byte change for full RIGHT lock (default: --steer-range)")
    parser.add_argument("--transport", default=CarLinkConfig.transport, choices=["udp", "tcp"],
                        help="video transport (udp = less delay)")
    parser.add_argument("--decoder-threads", type=int, default=CarLinkConfig.decoder_threads,
                        help="video decoder threads: 1 = least delay (default), 0 = all CPU cores")
    if record:
        parser.add_argument("--record", action="store_true", help="save the drive in results/")


def link_config(args) -> CarLinkConfig:
    """The car's settings from the command line."""
    return CarLinkConfig(ip=args.ip, control_port=args.port, rtsp_url=args.rtsp, max_speed=args.max_speed,
                         steer_invert=args.steer_invert, throttle_invert=args.throttle_invert,
                         throttle_forward_max=args.throttle_max, steer_range=args.steer_range,
                         steer_center=args.steer_center, steer_left_range=args.steer_left,
                         steer_right_range=args.steer_right,
                         transport=args.transport,
                         decoder_threads=args.decoder_threads)


def manual_view(frame, lane, cmd, values: dict):
    """The aviation HUD (src/hud.py) for manual driving, here and in sim/run_sim.py.
    lane = None: lane detection is off."""
    t = {"mode": "real", "driving_mode": "manual", "armed": 1, "speed": cmd.speed, **values}
    if lane is not None:
        t.update(confidence=lane.confidence, track_type=lane.track_type,
                 visible_m=visible_distance(lane, CameraGeometry()))
    return draw_hud(frame, lane if lane is not None else LaneResult(), cmd, t)


def main():
    """Drive the real car with the arrow keys, for calibration."""
    parser = argparse.ArgumentParser(description="Drive the real car with the keyboard")
    add_link_args(parser)
    parser.add_argument("--no-detect", action="store_true", help="do not run lane detection on the video")
    args = parser.parse_args()

    print(f"Connecting to the car: video {args.rtsp}, commands {args.ip}:{args.port} ...")
    with CarLink(link_config(args)) as car:
        detector = None if args.no_detect else LaneDetector()
        wheel, speed = 50.0, 0.0
        camera_ms = saved_latency_ms() or 0.0
        recorder, t0, fps = None, time.monotonic(), 0.0
        print("Connected. Click the video window, then drive with the arrow keys. Q to quit.")
        while True:
            frame, received, frame_id = car.read()
            if frame is None:
                print("No video for 2 seconds - is the laptop still on the car's WiFi?")
                car.drive(wheel, 0.0)
                continue
            if recorder is None and args.record:
                h, w = frame.shape[:2]
                out = f"results/manual_{datetime.now():%Y%m%d_%H%M%S}"
                recorder = RaceRecorder(out, 25, (w, h), telemetry_columns=["steer_byte", "throttle_byte"])
                print(f"Recording to {out}/")

            car.drive(wheel, speed)
            start = time.perf_counter()
            lane = detector.detect(frame) if detector else None
            process_ms = (time.perf_counter() - start) * 1000
            steering_byte, throttle_byte = car.last_bytes
            age_ms = (time.monotonic() - received) * 1000
            cmd = Command(wheel, max(-args.max_speed, min(args.max_speed, speed)), "drive")
            view = manual_view(frame, lane, cmd, {
                "steer_byte": steering_byte, "throttle_byte": throttle_byte, "top_speed": args.max_speed, "fps": fps,
                "process_ms": process_ms, "delay_ms": camera_ms + age_ms, "race_time": time.monotonic() - t0,
                "frame": frame_id})
            if recorder:
                recorder.write(time.monotonic() - t0, frame_id, frame, view, cmd.wheel, cmd.speed,
                               {"steer_byte": steering_byte, "throttle_byte": throttle_byte})
            cv2.imshow("Real car - manual (click here)", view)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - getattr(main, "_t", now - 0.04), 1e-3)
            main._t = now

            key = cv2.waitKeyEx(1)
            if key == ESC or is_key(key, "q"):
                break
            if is_arrow(key, "up"):
                speed = min(args.max_speed, speed + 5)
            elif is_arrow(key, "down"):
                speed = max(-args.max_speed, speed - 5)
            elif is_arrow(key, "left"):
                wheel = max(0.0, wheel - 5)
            elif is_arrow(key, "right"):
                wheel = min(100.0, wheel + 5)
            elif is_key(key, "c"):
                wheel = 50.0
            elif key == ord(" "):
                speed = 0.0

        if recorder:
            recorder.close()
    cv2.destroyAllWindows()
    print("Car stopped. Bye.")


if __name__ == "__main__":
    main()

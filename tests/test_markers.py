"""#36: red signs on the mat are not track lines; real-car acceleration is gentler; run summary fields."""

import json

import cv2
import numpy as np

from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneDetector, LaneResult
from src.replay import profile_config

PINK = (160, 115, 215)          # BGR of the real mat (measured, run 21:23)


def mat_with_sign(sign=True):
    frame = np.full((360, 640, 3), PINK, np.uint8)
    if sign:                    # red disc with a black ring and a black arrow, like the start sign
        cv2.circle(frame, (200, 300), 45, (20, 20, 20), 6)
        cv2.circle(frame, (200, 300), 40, (40, 20, 190), -1)
        cv2.circle(frame, (200, 300), 20, (230, 230, 240), -1)
        cv2.line(frame, (185, 300), (215, 300), (20, 20, 20), 5)
    return frame


def test_red_sign_gives_no_line_pieces():
    with_sign = LaneDetector().detect(mat_with_sign())
    assert with_sign.dashes == [] and not with_sign.found


def test_line_pixels_around_a_red_sign_are_dropped():
    frame = mat_with_sign()
    mask = np.full(frame.shape[:2], 255, np.uint8)
    out = LaneDetector()._drop_red_markers(frame, mask)
    assert out[300, 155] == 0 and out[300, 175] == 0     # the black ring and the red disc
    assert out[300, 500] == 255 and out[50, 600] == 255   # elsewhere untouched
    plain = mat_with_sign(sign=False)
    assert (LaneDetector()._drop_red_markers(plain, mask) == mask).all()     # pink alone is not red


def test_real_car_accelerates_gently():
    cfg = profile_config()
    assert cfg.accel_per_second == 25.0
    ctl = Controller(cfg)
    straight = LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 5)
    speeds = [ctl.step(straight, 1 / 25).speed for _ in range(25)]
    assert speeds[12] < 20                           # 0.5 s: not yet at full speed (21:23 went 26 -> 33 in 0.15 s)


def test_summary_has_corridor_and_delay_fields(tmp_path):
    from src.analyze_run import find_events, summarize
    rows = [{"time": f"{i / 25:.3f}", "frame": str(i), "state": "drive", "wheel": "50", "speed": "20",
             "confidence": "1", "lookahead": "0", "wall_free": "0.5" if i < 10 else "1", "frame_age_ms": "8",
             "delay_ms": "196"} for i in range(50)]
    rows[30]["time"] = "3.0"                         # a pause in the telemetry
    for i in range(31, 50):
        rows[i]["time"] = f"{3.0 + (i - 30) / 25:.3f}"
    s = summarize(rows, find_events(rows))
    assert s["wall_close_percent"] == 20.0 and s["mean_frame_age_ms"] == 8.0 and s["pauses_s"] > 1.5

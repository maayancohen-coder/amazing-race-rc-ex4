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


def mat_with_box(dash_on_mat=True):
    """Pink mat, a white box standing on it (the dark foot at its lower edge), and a middle-line dash."""
    frame = np.full((360, 640, 3), PINK, np.uint8)
    cv2.rectangle(frame, (380, 150), (560, 245), (225, 225, 230), -1)          # the box
    cv2.rectangle(frame, (440, 238), (470, 250), (25, 25, 25), -1)             # its dark foot
    if dash_on_mat:
        cv2.rectangle(frame, (150, 300), (175, 318), (25, 25, 25), -1)
    return frame


def test_on_road_keeps_a_dash_on_the_mat_and_drops_the_foot_of_a_box():
    # #38: run 22:19, 8.3-11.2 s - the car turned to the foot of a box at the end of the mat
    from src.lane_detector import DetectorConfig
    frame = mat_with_box()
    det = LaneDetector()
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    road = np.array(lab[340, 50], np.float32)
    distance = det._color_distance(lab, road)
    mask = (distance > 40).astype(np.uint8)
    mask[150:245, 380:560] = 0                         # the box face itself is not a line
    assert det._on_road(distance, mask, 150, 300, 26, 19)          # the dash: mat above and below
    assert not det._on_road(distance, mask, 440, 238, 31, 13)      # the foot: the box above it
    assert DetectorConfig().on_road_check


def test_replay_2219_keeps_turning_right_after_the_turn():
    # 22:19, 8.59 s: the damping term alone swung the wheel 100 -> 0; at 9.67 s the line was lost and the
    # search went LEFT toward the boxes. Now: no swing, and the lost line holds the right turn.
    from pathlib import Path
    import pytest
    run = "results/real_20261222_221926"
    if not Path(run, "original.mp4").exists():
        pytest.skip("needs the full video (the 360p copy reads differently)")
    from src.lane_detector import DetectorConfig
    from src.replay import load_run, replay
    _, race = load_run(run)                  # the picture steering (floor steering, #41, is not open-loop comparable)
    rows, _ = replay(run, profile_config(race, floor_reach=0.0), video=True, detector_cfg=DetectorConfig(metric=False))
    at = {round(float(r["time"]), 2): r for r in rows}
    assert float(at[8.59]["wheel"]) > 30
    assert all(float(r["wheel"]) >= 90 for r in rows if 9.67 <= float(r["time"]) <= 10.0)


def test_derivative_spike_is_bounded():
    from src.controller import ControllerConfig
    ctl = Controller(ControllerConfig(mode="center"))
    lane = lambda la, off: LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 4,
                                      lookahead=la, offset=off, far=la)
    for _ in range(10):
        ctl.step(lane(0.6, 0.4), 1 / 25)
    cmd = ctl.step(lane(0.16, -0.5), 0.016)          # a burst frame 16 ms later with a jumpy reading
    assert cmd.wheel > 30                              # was full left (0) before #38


def test_floor_speed_follows_the_drivers_top_and_corner_speed():
    # #45: floor_top (0.16 m/s ~ 30 %) used to cap every straight - a higher Top % did nothing
    from src.replay import profile_config
    for top, corner in ((28, 26), (34, 29), (45, 32)):
        ctl = Controller(profile_config(max_speed=top, corner_speed=corner))
        ctl.floor.bend = 0.0
        assert abs(ctl._floor_speed() - top) < 0.5                     # straight: the driver's top speed
        ctl.floor.bend = 9.0
        assert ctl._floor_speed() >= corner - 0.5                       # full lock: corner speed (or more to keep moving)
        assert ctl._floor_speed() < top or top <= 29
    slow = Controller(profile_config(max_speed=20, corner_speed=15))
    slow.floor.bend = 9.0
    assert slow._floor_speed() > 25                                     # never so little that it stops in a curve


def test_real_profile_default_speed():
    from src.replay import profile_config
    cfg = profile_config()
    assert cfg.max_speed == 28 and cfg.corner_speed == 26   # the speed of the clean lap on the real mat


def test_real_profile_takes_no_middle_from_two_solid_lines():
    # #43: run 22:29, 10.0-11.3 s - the infield between two parts of the track, two solids, no dashes
    from src.replay import detector_config
    assert detector_config().middle_from_boundaries is False
    frame = np.full((360, 640, 3), PINK, np.uint8)
    cv2.line(frame, (150, 359), (260, 200), (20, 20, 20), 7)
    cv2.line(frame, (490, 359), (380, 200), (20, 20, 20), 7)
    lane = LaneDetector(detector_config()).detect(frame)
    assert lane.source != "boundaries" and lane.confidence < 0.5


def test_floor_memory_is_bounded_in_time():
    from src.controller import ControllerConfig
    cfg = profile_config()
    assert cfg.floor_reach > 0 and cfg.floor_memory_seconds <= 1.0
    ctl = Controller(cfg)
    ctl._from_memory.__func__                            # exists
    ctl.floor.wheel_from_memory = lambda farthest: 0.0   # the model says: still within floor_memory
    states = [ctl.step(LaneResult(found=False), 1 / 20).state for _ in range(40)]   # 2 s blind
    held = sum(1 for s in states if s == "hold")
    assert states[0] == "hold" and held <= int(cfg.floor_memory_seconds * 20) + 1 + int(cfg.hold_seconds * 20)

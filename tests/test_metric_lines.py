"""Third turn of results/real_20261222_212314: what a line is, is decided by its size on the floor, and the wheel comes
from a circle on the floor. Real pictures (only the floor part is kept)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from sim.camera import FisheyeCamera
from sim.config import real_car_config
from src.car_link import CarLinkConfig
from src.controller import Controller
from src.ground import FloorSteering, floor_map, speed_percent, to_car
from src.lane_detector import DetectorConfig, LaneDetector, LaneResult
from src.replay import detector_config, profile_config

DATA = Path(__file__).parent / "real_frames"


def detect(name, metric=True):
    return LaneDetector(DetectorConfig(metric=metric)).detect(cv2.imread(str(DATA / name)))


def test_floor_map_is_the_simulators_camera():
    cam = FisheyeCamera(real_car_config(seed=0).camera)
    right, ahead = floor_map(640, 360)
    for row, col in ((300, 200), (340, 500), (260, 320)):
        r, a = to_car([(right[row, col], ahead[row, col])])[0]
        assert a == pytest.approx(cam.ground_fwd[row, col], abs=0.002)
        assert r == pytest.approx(-cam.ground_left[row, col], abs=0.002)


def test_a_dash_seen_from_the_side_is_a_dash():
    # frame 358: the car read the near dash as the right solid line, lost the middle line and eased the wheel
    # (the old rules chained the sign as dashes in this single picture)
    lane = detect("third_turn_358.jpg")
    assert lane.dashes and lane.path and all(y > 300 for _, y in lane.dashes)


def test_the_outer_line_is_not_the_middle_line():
    # frame 374: pieces of the thin outer line were chained as the middle line
    lane = detect("third_turn_374.jpg")
    assert all(y > 300 for _, y in lane.dashes)               # (the outer line is at rows 240-250)


def curve_path(radius, side, n=8, step=0.03):
    a = np.arange(n) * step / radius
    path = np.column_stack([side * radius * (1 - np.cos(a)), radius * np.sin(a)])
    t = np.radians(8.9)                                       # car axes -> camera axes
    p = path - (0, 0.0325)
    return np.column_stack([p[:, 0] * np.cos(t) + p[:, 1] * np.sin(t), -p[:, 0] * np.sin(t) + p[:, 1] * np.cos(t)])


def test_floor_steering_turns_the_right_way_and_not_too_much():
    steering = FloorSteering(reach=0.14, delay=0.22)
    assert abs(steering.wheel(curve_path(50.0, 1)) - 50) < 4          # straight
    assert steering.wheel(curve_path(0.09, 1)) == 100                 # tighter than the car can turn
    assert steering.wheel(curve_path(0.10, -1)) == 0
    assert 55 < steering.wheel(curve_path(0.35, 1)) < 90


def test_line_is_followed_from_memory_and_then_given_up():
    cfg = profile_config()
    ctl = Controller(cfg)
    seen = LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 4, offset=0.2, lookahead=0.9,
                      far=0.9, path=[tuple(p) for p in curve_path(0.10, 1)])
    for _ in range(25):
        ctl.step(seen, 0.04)
    states = [ctl.step(LaneResult(found=False), 0.04) for _ in range(250)]
    assert states[0].state == "hold" and states[0].wheel > 90
    assert states[-1].state in ("search", "stop")


def test_more_throttle_in_a_tight_curve_for_the_same_speed():
    link = CarLinkConfig()
    assert speed_percent(0.06, 9.0, link) > speed_percent(0.06, 0.0, link) + 4


def test_the_real_profile_uses_it():
    assert detector_config().metric and profile_config().floor_reach > 0

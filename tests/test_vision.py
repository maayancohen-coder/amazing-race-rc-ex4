"""Tests for the lane detector and the controller. Run from the repository root:  python -m pytest"""

import math

import pytest

from sim import Simulator
from src.controller import Controller
from src.lane_detector import LaneDetector, LaneResult


def frame_at(sim, at=0.02, lateral=0.0, heading_error=0.0):
    """Place the simulated car on the track and return the camera frame."""
    track = sim.track
    i = int(at * len(track.centerline))
    x, y = track.centerline[i] + lateral * track.normal_left[i]
    sim.state.x, sim.state.y, sim.state.heading = float(x), float(y), float(track.heading[i] + heading_error)
    return sim.render()


@pytest.mark.parametrize("style", ["white", "black"])
def test_detects_track_type_and_middle_line(style):
    sim = Simulator("oval", style=style)
    lane = LaneDetector().detect(frame_at(sim))
    assert lane.track_type == style
    assert lane.found and lane.source == "dashes"
    assert lane.confidence >= 0.6
    assert abs(lane.offset) < 0.15          # the car is on the middle line


@pytest.mark.parametrize("style", ["white", "black"])
def test_offset_sign(style):
    sim = Simulator("oval", style=style)
    # car 5 cm to the left of the middle line -> the line appears to the right (offset > 0)
    assert LaneDetector().detect(frame_at(sim, lateral=0.05)).offset > 0.1
    # car 5 cm to the right -> the line appears to the left
    assert LaneDetector().detect(frame_at(sim, lateral=-0.05)).offset < -0.1


def test_no_lane_when_looking_away_from_track():
    sim = Simulator("oval")
    lane = LaneDetector().detect(frame_at(sim, heading_error=math.pi / 2))  # facing sideways, off the track
    assert lane.confidence < 0.6


def test_fail_safe_slows_then_stops_then_resumes():
    ctl = Controller()
    good = LaneResult(found=True, confidence=1.0)
    lost = LaneResult(found=False)
    dt = 1 / 30
    assert ctl.step(good, dt).speed > 30
    for _ in range(6):
        cmd = ctl.step(lost, dt)
    assert cmd.state == "slow" and cmd.speed <= ctl.cfg.slow_speed      # FR-15
    for _ in range(30):
        cmd = ctl.step(lost, dt)
    assert cmd.state == "stop" and cmd.speed == 0                        # FR-16
    cmd = ctl.step(good, dt)
    assert cmd.state == "drive" and cmd.speed > 0                        # FR-17


def test_emergency_stop():
    ctl = Controller()
    ctl.emergency_stop = True
    cmd = ctl.step(LaneResult(found=True, confidence=1.0), 1 / 30)
    assert cmd.speed == 0 and cmd.state == "e-stop"                      # FR-18


def test_steers_toward_the_line():
    ctl = Controller()
    right = ctl.step(LaneResult(found=True, confidence=1.0, lookahead=0.3, offset=0.2), 1 / 30)
    ctl.reset()
    left = ctl.step(LaneResult(found=True, confidence=1.0, lookahead=-0.3, offset=-0.2), 1 / 30)
    assert right.wheel > 50 > left.wheel
    assert 0 <= left.wheel <= 100 and 0 <= right.speed <= 100


@pytest.mark.parametrize("style", ["white", "black"])
def test_vision_only_lap_without_departure(style):
    sim = Simulator("oval", style=style)
    frame, state = sim.reset()
    detector, controller = LaneDetector(), Controller()
    while state.lap < 1 and state.time < 40:
        cmd = controller.step(detector.detect(frame), 1 / 30)
        frame, state = sim.step(cmd.wheel, cmd.speed, 1 / 30)
    assert state.lap == 1
    assert state.departures == 0

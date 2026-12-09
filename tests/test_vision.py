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


@pytest.mark.parametrize("style, surface", [("white", "white"), ("black", "black"),
                                            ("pink", "pink"), ("pink_lines", "white")])
def test_detects_track_type_and_middle_line(style, surface):
    sim = Simulator("oval", style=style)
    lane = LaneDetector().detect(frame_at(sim))
    assert lane.track_type == surface
    assert lane.found and lane.source == "dashes"
    assert lane.confidence >= 0.6
    assert abs(lane.offset) < 0.15          # the car is on the middle line


@pytest.mark.parametrize("style", ["white", "black", "pink", "pink_lines"])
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


def test_recovery_stops_then_reverses_then_gives_up():
    ctl = Controller()
    dt = 1 / 30
    ctl.step(LaneResult(found=True, confidence=1.0, lookahead=0.2), dt)
    states = [ctl.step(LaneResult(found=False), dt) for _ in range(150)]   # 5 seconds without a lane
    names = [c.state for c in states]
    first_reverse = names.index("reverse")
    assert "stop" in names[:first_reverse]                              # neutral pause before reversing
    assert all(c.speed < 0 for c in states if c.state == "reverse")
    assert max(-c.speed for c in states) <= ctl.cfg.reverse_speed
    assert names[-1] == "stop" and states[-1].speed == 0                # gives up after reverse_max_seconds


def test_no_reverse_when_disabled():
    ctl = Controller()
    ctl.cfg.allow_reverse = False
    cmds = [ctl.step(LaneResult(found=False), 1 / 30) for _ in range(150)]
    assert all(c.speed >= 0 for c in cmds)


def test_recovers_lane_with_reverse_in_simulator():
    """Car pointed off the track: it stops, backs up, finds the lane and drives on (FR-57)."""
    sim = Simulator("oval")
    sim.reset()
    i = int(0.05 * len(sim.track.centerline))
    x, y = sim.track.centerline[i]
    heading = float(sim.track.heading[i] - math.radians(60))
    sim.state.x = sim.car.state.x = float(x)
    sim.state.y = sim.car.state.y = float(y)
    sim.state.heading = sim.car.state.heading = heading
    frame = sim.render()
    detector, controller = LaneDetector(), Controller()
    states = []
    for _ in range(300):
        cmd = controller.step(detector.detect(frame), 1 / 30)
        states.append(cmd.state)
        frame, state = sim.step(cmd.wheel, cmd.speed, 1 / 30)
    assert "reverse" in states
    assert states[-1] == "drive"
    assert abs(state.offset) < 0.05     # back on the middle line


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


@pytest.mark.parametrize("style", ["white", "black", "pink", "pink_lines"])
def test_vision_only_lap_without_departure(style):
    sim = Simulator("oval", style=style)
    frame, state = sim.reset()
    detector, controller = LaneDetector(), Controller()
    while state.lap < 1 and state.time < 40:
        cmd = controller.step(detector.detect(frame), 1 / 30)
        frame, state = sim.step(cmd.wheel, cmd.speed, 1 / 30)
    assert state.lap == 1
    assert state.departures == 0


def test_vision_only_lap_on_serpentine():
    """The hardest built-in track: several U-turns in a row (like the class mat)."""
    sim = Simulator("serpentine", style="black")
    frame, state = sim.reset()
    detector, controller = LaneDetector(), Controller()
    while state.lap < 1 and state.time < 60:
        cmd = controller.step(detector.detect(frame), 1 / 30)
        frame, state = sim.step(cmd.wheel, cmd.speed, 1 / 30)
    assert state.lap == 1
    assert state.departures == 0

import csv
from pathlib import Path

import pytest

from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult


@pytest.mark.parametrize("mirror", [1, -1])
def test_recorded_turn_and_mirror(mirror):
    # Replay detections only. Recorded commands are not inputs to the controller.
    path = Path(__file__).resolve().parents[1] / "results/real_20261220_184351/telemetry.csv"
    ctl = Controller(ControllerConfig(max_speed=40, corner_speed=26))
    previous = 0
    wheels = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            frame = int(row["frame"])
            if frame > 69:
                break
            now = float(row["time"])
            lane = LaneResult(found=True, source=row["source"], confidence=float(row["confidence"]),
                              dashes=[(0, 0)] * int(row["n_dashes"]), far_distance=float(row["far_distance"]),
                              **{k: mirror * float(row[k]) for k in ("offset", "lookahead", "heading", "far")})
            wheels[frame] = ctl.step(lane, now - previous or 0.04).wheel
            previous = now
    assert all(mirror * (wheels[i] - 50) < 15 for i in range(55, 59))
    assert all(mirror * (wheels[i] - 50) < 0 for i in range(60, 70)), wheels[60]


def test_two_consistent_dash_frames_override_wrong_steering():
    ctl = Controller()
    right = LaneResult(found=True, source="boundaries", confidence=0.7, lookahead=0.55)
    left = LaneResult(found=True, source="dashes", confidence=0.8, lookahead=-0.55,
                      offset=-0.45, dashes=[(0, 0)] * 2)
    before = ctl.step(right, 0.04)
    assert ctl.step(left, 0.04).wheel == before.wheel > 50
    assert ctl.step(left, 0.04).wheel < 50


def test_real_steering_filters_alternating_dash_counts_and_stops_immediately():
    from src.drive import parse_args
    from src.driving_options import controller_config

    cfg = controller_config(parse_args(["--vehicle", "real"]))
    ctl = Controller(cfg)
    # Real recording at 5.50 s: the distant third dash flickers in and out.
    near = LaneResult(found=True, source="dashes", confidence=.8, dashes=[(0, 0)] * 2,
                      offset=-.277, lookahead=-.0084, far=-.126)
    far = LaneResult(found=True, source="dashes", confidence=1, dashes=[(0, 0)] * 3,
                     offset=-.283, lookahead=.144, far=-.002)
    wheels = [ctl.step(lane, .03).wheel for lane in [near] * 10 + [far, near] * 5]
    assert max(wheels[-10:]) - min(wheels[-10:]) < 12
    turn = LaneResult(found=True, source="dashes", confidence=1, dashes=far.dashes,
                      offset=.7, lookahead=.95, far=.95)
    for dt in [.02, .04] * 6:
        cmd = ctl.step(turn, dt)
        assert abs(cmd.wheel - wheels[-1]) <= cfg.wheel_rate * dt + 1e-6
        wheels.append(cmd.wheel)
    assert wheels[-1] > 95
    ctl.emergency_stop = True
    stopped = ctl.step(turn, .01)
    assert (stopped.wheel, stopped.speed) == (50, 0)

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

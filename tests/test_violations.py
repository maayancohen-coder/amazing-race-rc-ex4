"""Tests for violation alerts (Issue #3)."""

import csv
import math

import numpy as np

from sim import Simulator
from sim.violations import ViolationMonitor, draw_alert
from src.drive_sim import write_violations


def kinds(sim):
    return [v.kind for v in sim.violations.log]


def test_clean_driving_has_no_violations():
    from sim.run_sim import ground_truth_autopilot
    sim = Simulator("oval")
    while sim.state.lap < 1:
        sim.step(*ground_truth_autopilot(sim))
    assert sim.violations.log == []


def test_lane_departure_and_off_track():
    sim = Simulator("oval")
    sim.car.state.heading += math.pi / 2          # point the car off the track, to the left
    for _ in range(60):
        sim.step(50, 40)
    assert kinds(sim)[:2] == ["lane_departure", "off_track"]
    assert "left side" in sim.violations.log[0].detail


def test_violation_is_counted_once_while_it_lasts():
    sim = Simulator("oval")
    sim.car.state.heading += math.pi / 2
    for _ in range(150):
        sim.step(50, 40)                           # stays off the track the whole time
    assert kinds(sim).count("lane_departure") == 1


def test_collision_with_obstacle():
    sim = Simulator("chicane", obstacles=True)
    ob = sim.track.obstacles[1]                   # the one on the middle line
    i = sim.track.locate(ob.x, ob.y).index - 30   # 15 cm before it
    sim.car.state.x, sim.car.state.y = map(float, sim.track.centerline[i])
    sim.car.state.heading = float(sim.track.heading[i])
    for _ in range(30):
        sim.step(50, 30)
    assert "collision" in kinds(sim)


def test_wrong_way_but_not_when_reversing():
    sim = Simulator("oval")
    for _ in range(60):
        sim.step(50, -30)                          # backing up is allowed
    assert "wrong_way" not in kinds(sim)
    sim = Simulator("oval")
    sim.car.state.heading += math.pi               # turned around, driving forward
    for _ in range(30):
        sim.step(50, 30)
    assert "wrong_way" in kinds(sim)


def test_alert_drawing_and_csv(tmp_path):
    monitor = ViolationMonitor()
    monitor.update(1.0, 30, 1 / 30, 0.2, 0.15, 0.02, 0.004, False, 0.0, 0.5)
    frame = np.zeros((360, 640, 3), np.uint8)
    assert draw_alert(frame, monitor.recent(1.2), 1.2).any()        # something drawn
    assert not draw_alert(frame, monitor.recent(5.0), 5.0).any()    # alert gone after a while
    write_violations(tmp_path / "v.csv", monitor.log)
    rows = list(csv.reader(open(tmp_path / "v.csv", encoding="utf-8")))
    assert rows[0] == ["time", "frame", "violation", "detail"] and rows[1][2] == "lane_departure"

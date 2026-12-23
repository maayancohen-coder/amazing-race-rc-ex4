"""Basic tests for the simulator. Run from the repository root:  python -m pytest"""

import math
import time

import pytest

from sim import Simulator
from sim.car import Car
from sim.config import CarConfig
from sim.run_sim import ground_truth_autopilot
from sim.track import Track


@pytest.mark.parametrize("name", Track.available())
def test_track_is_drivable(name):
    track = Track.load(name)
    # the inner boundary must not fold over itself
    # (class_mat: the lines are measured in a photo, not computed from the middle line, so they cannot fold)
    assert track.photo or track.min_radius() > track.width / 2
    # different parts of the track must not overlap
    assert track.min_clearance() > track.width


def test_car_drives_straight_at_wheel_50():
    car = Car(CarConfig(), 0.0, 0.0, 0.0)
    for _ in range(60):
        car.step(wheel=50, speed=50, dt=1 / 30)
    assert car.state.x > 0.3
    assert abs(car.state.y) < 1e-9


def test_wheel_above_50_turns_right():
    car = Car(CarConfig(), 0.0, 0.0, 0.0)
    for _ in range(30):
        car.step(wheel=80, speed=50, dt=1 / 30)
    assert car.state.heading < 0  # clockwise = right


def test_commands_are_clamped():
    assert Car.clamp_commands(-20, -80, max_reverse=50) == (0.0, -50.0)
    assert Car.clamp_commands(150, 300) == (100.0, 100.0)


def test_negative_speed_drives_backwards():
    car = Car(CarConfig(), 0.0, 0.0, 0.0)
    for _ in range(60):
        car.step(wheel=50, speed=-30, dt=1 / 30)
    assert car.state.x < -0.1
    assert car.state.speed < 0


@pytest.mark.parametrize("style", ["white", "black"])
def test_autopilot_completes_a_lap_without_departure(style):
    sim = Simulator("oval", style=style)
    while sim.state.lap < 1 and sim.state.time < 60:
        sim.step(*ground_truth_autopilot(sim))
    assert sim.state.lap == 1
    assert sim.state.departures == 0


def test_leaving_the_track_is_a_lane_departure():
    sim = Simulator("oval")
    for _ in range(90):
        sim.step(wheel=100, speed=60)
    assert sim.state.departures >= 1


def test_frame_size_and_speed():
    sim = Simulator("oval")
    frame, _ = sim.reset()
    assert frame.shape == (sim.cfg.camera.height, sim.cfg.camera.width, 3)
    start = time.perf_counter()
    for _ in range(30):
        sim.step(50, 40)
    fps = 30 / (time.perf_counter() - start)
    assert fps > 30, f"simulator renders only {fps:.1f} FPS"

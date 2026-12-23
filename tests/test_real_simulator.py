"""The realistic simulator (sim/real_car.py, docs/real-simulator.md) keeps the numbers measured on the real car."""

import math

import numpy as np
import pytest

from sim import real_car
from sim.camera import FisheyeCamera
from sim.car import CarState
from sim.config import real_car_config
from sim.real_car import RealCarMotion, frame_interval, steady_speed
from sim.simulator import Simulator
from sim.track import Track
from src.drive import parse_args
from src.race import load_profile
from src.vehicle import SimOptions, SimVehicle


def drive(wheel, speed, seconds):
    motion, st = RealCarMotion(np.random.default_rng(0), vary=False), CarState(0.0, 0.0, 0.0)
    motion.link.steer_right_range = 0x50              # full right = byte 0xC0, where the circle was measured
    distance = turned = 0.0
    for _ in range(int(seconds / 0.04)):
        x, y, heading = st.x, st.y, st.heading
        motion.command(wheel, speed)
        motion.move(st, 0.04)
        distance += math.hypot(st.x - x, st.y - y)
        turned += math.remainder(st.heading - heading, 2 * math.pi)
    return st, distance, turned


def test_turning_circles_are_the_measured_ones():
    # docs/turns.md: diameter 2.85 car lengths to the right, 4.5 to the left; the car is ~7.5 cm long
    for wheel, lengths in ((100, 2.85), (0, 4.5)):
        _, distance, turned = drive(wheel, 40, 10)
        assert 2 * distance / abs(turned) == pytest.approx(lengths * 0.075, rel=0.12)
        assert (turned < 0) == (wheel == 100)                # left = counter-clockwise = positive


def test_the_motor_is_weak_in_curves():
    # throttle 22 on a straight: ~15 cm/s; throttle 17 (corner speed) at full lock: ~1 cm/s
    assert 0.12 < steady_speed(22, 0) < 0.18
    assert steady_speed(17, 8.7) < 0.02
    assert steady_speed(28, 0) == pytest.approx(0.39, abs=0.04)       # checked on manual_20261222_003602
    assert steady_speed(5, 0) == 0 and steady_speed(-20, 0) < 0


def test_the_simulator_uses_the_real_cars_command_bytes():
    from src.car_link import CarLinkConfig, to_bytes
    vehicle = SimVehicle(SimOptions(track="class_mat", style="class_mat", car="real", seed=0))
    vehicle.read()
    vehicle.drive(80, 30, 0.04)
    vehicle.read()
    t = vehicle.telemetry()
    assert (t["steer_byte"], t["throttle_byte"]) == to_bytes(80, 30, CarLinkConfig())


def test_camera_horizon_and_projection_agree():
    cam = FisheyeCamera(real_car_config(seed=0).camera)
    u, v, _ = cam.project(100.0, 0.0, 0.0)                    # a point on the floor very far straight ahead
    assert v == pytest.approx(209, abs=3)                     # the horizon row measured in the videos
    # a pixel's floor point projects back to the same pixel
    row, col = 300, 200
    u, v, _ = cam.project(cam.ground_fwd[row, col], cam.ground_left[row, col], 0.0)
    assert u == pytest.approx(col + 0.5, abs=0.6) and v == pytest.approx(row + 0.5, abs=0.6)


def test_frames_arrive_like_on_the_real_wifi():
    rng = np.random.default_rng(0)
    dt = np.array([frame_interval(rng) for _ in range(4000)])
    assert 22 < 1 / dt.mean() < 27 and 0.028 < np.median(dt) < 0.036 and dt.max() < 0.24


def test_the_picture_is_as_old_as_the_real_delay():
    cfg = real_car_config(seed=0, vary=False)
    sim = Simulator("class_mat", style="class_mat", config=cfg)
    for _ in range(40):
        sim.step(50, 40, 0.03)
    x, y, heading, _ = sim._pose_at(sim.state.time - cfg.camera.delay)
    behind = math.hypot(sim.state.x - x, sim.state.y - y)
    assert behind == pytest.approx(sim.state.speed_mps * cfg.camera.delay, rel=0.25)


def test_no_command_for_half_a_second_stops_the_car():
    sim = Simulator("class_mat", style="class_mat", config=real_car_config(seed=0, vary=False))
    for _ in range(40):
        sim.step(50, 40, 0.04)
    assert sim.state.speed_mps > 0.2
    sim.step(50, 40, 2.5)                                     # the video froze: CarLink's timeout
    assert sim.state.speed_mps < 0.02


def test_same_seed_same_run():
    def run(seed):
        v = SimVehicle(SimOptions(track="class_mat", style="class_mat", car="real", seed=seed))
        for _ in range(25):
            frame = v.read()
            v.drive(60, 30, 0)
        return frame.image, frame.time
    (a, ta), (b, tb), (c, _) = run(3), run(3), run(4)
    assert ta == tb and np.array_equal(a, b) and not np.array_equal(a, c)


def test_the_car_is_put_back_after_leaving_the_mat():
    vehicle = SimVehicle(SimOptions(track="class_mat", style="class_mat", car="real", seed=0))
    sim = vehicle.sim
    sim.car.state.x = -0.3                                    # beside the mat
    seen = False
    for _ in range(120):
        vehicle.read()
        seen = seen or vehicle.put_back()
        vehicle.drive(50, 0, 0)
    assert seen and vehicle.state.rescues >= 1
    assert abs(sim.state.offset) < 0.02


def test_class_mat_has_its_real_size():
    track = Track.load("class_mat")
    x0, y0, x1, y1 = track.mat
    assert (x1 - x0, y1 - y0) == pytest.approx((0.70, 1.00))
    assert 2.9 < track.length < 3.3
    # the hairpins are tighter than the car can turn on the middle line: it must use the width of the road
    assert track.min_radius() < 1 / real_car.curvature(0xC0)


def test_class_mat_lines_are_the_ones_in_the_photo():
    """The solid lines used for lane departures lie on the ink of the photo that the camera sees."""
    sim = Simulator("class_mat", style="class_mat", config=real_car_config(seed=0))
    x0, y1, ppm = sim.origin
    dark = sim.texture.max(axis=2) < 120
    for line in sim.track.boundaries:
        px, py = ((line[:, 0] - x0) * ppm).astype(int), ((y1 - line[:, 1]) * ppm).astype(int)
        near = [dark[y - 4:y + 5, x - 4:x + 5].any() for x, y in zip(px, py)]
        assert np.mean(near) > 0.97


def test_real_like_is_the_default_and_uses_the_real_profile():
    args = parse_args(["--track", "class_mat", "--headless"])
    real, ideal = load_profile("real"), load_profile("sim")
    assert args.car == "real" and args.style == "class_mat" and not args.compensate
    assert (args.top_speed, args.corner_speed, args.mode) == (real["top_speed"], real["corner_speed"], real["mode"])
    assert args.controller == real["controller"] and args.results_prefix == "sim"
    simple = parse_args(["--track", "oval", "--headless", "--car", "ideal"])
    assert simple.top_speed == ideal["top_speed"] and simple.compensate and simple.style == "white"

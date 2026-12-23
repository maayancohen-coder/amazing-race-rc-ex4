"""The real speed, measured from the picture (src/speed_meter.py), and how the driver uses it."""

import numpy as np
import pytest

from src.ground import FloorSteering
from src.speed_meter import SpeedMeter
from src.vehicle import SimOptions, SimVehicle


def test_measures_the_true_speed_of_the_simulated_car():
    vehicle = SimVehicle(SimOptions(track="class_mat", style="class_mat", car="real", seed=3, seconds=2.7,
                                    compensate=False))
    meter, previous, seen, true = SpeedMeter(), None, [], []
    while not vehicle.finished():
        frame = vehicle.read()
        if previous is not None:
            result = meter.update(frame.image, frame.time - previous)
            if result and frame.time > 0.9:
                seen.append(result[0])
                true.append(vehicle.state.speed_mps)
        previous = frame.time
        vehicle.drive(50.0, 26.0, 0)
        if vehicle.state.rescues:
            break
    assert len(seen) > 10
    assert np.median(seen) == pytest.approx(np.median(true), rel=0.15)


def test_no_answer_without_a_second_picture_or_texture():
    meter = SpeedMeter()
    plain = np.full((360, 640, 3), 128, np.uint8)
    assert meter.update(plain, 0.03) is None
    assert meter.update(plain, 0.03) is None


def drive(floor, factor, seconds=3.0):
    for _ in range(int(seconds / 0.04)):
        floor.moved(50.0, 26.0, 0.04)
        floor.measured(floor._past[0][1] * factor, 0.04)


@pytest.mark.parametrize("factor", [0.7, 1.0, 2.4])
def test_learns_how_much_faster_the_car_is(factor):
    floor = FloorSteering(0.14, 0.22)
    drive(floor, factor)
    assert floor.scale == pytest.approx(factor, rel=0.1)
    floor.reset()                                 # put back on the mat: still the same battery
    assert floor.scale == pytest.approx(factor, rel=0.1)


def test_a_wrong_measurement_cannot_run_away():
    floor = FloorSteering(0.14, 0.22)
    drive(floor, 1.0)
    floor.measured(9.0, 0.04)                     # impossible: ignored
    assert floor.scale == pytest.approx(1.0, rel=0.05)
    drive(floor, 100.0)
    assert floor.scale <= 3.5

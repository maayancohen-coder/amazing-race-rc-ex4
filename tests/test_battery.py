"""Battery: Top and Corner mean a speed, the throttle follows the speed measured in the picture (run 2026-12-27 17:33)."""
import pytest

from sim.real_car import steady_speed
from src.car_link import to_bytes
from src.controller import Command, Controller
from src.ground import percent_speed, speed_percent
from src.replay import profile_config


def controller(battery, **settings):
    c = Controller(profile_config(None, battery_max=55.0, **settings))
    c.floor.battery = battery
    return c


@pytest.mark.parametrize("curve", [0.0, 5.0, 9.0])
def test_percent_speed_is_the_opposite_of_speed_percent(curve):
    c = controller(1.0)
    assert speed_percent(percent_speed(38.0, curve, c.floor.link), curve, c.floor.link) == pytest.approx(38.0, abs=1.0)


@pytest.mark.parametrize("wheel", [50.0, 100.0])
def test_same_speed_with_a_weak_and_a_strong_battery(wheel):
    speeds = []
    for battery in (0.6, 1.0, 1.4):
        c = controller(battery)
        cap = c._corner_cap(Command(wheel, 40.0))
        throttle = to_bytes(wheel, cap, c.floor.link)[1] - c.floor.link.throttle_stop
        speeds.append(battery * steady_speed(throttle, c.floor.curve_of(wheel)))
    assert max(speeds) < 1.35 * min(speeds)                    # it was 0.6 : 1.4


def test_never_above_battery_max():
    c = controller(0.1)
    assert c._battery_percent(46.0, 9.0) == 55.0
    assert c._battery_percent(80.0, 0.0) <= 80.0               # the driver asked for more: not less than that limit


def test_off_keeps_the_plain_percent():
    c = Controller(profile_config(None, battery_max=0.0))
    c.floor.battery = 0.5
    assert c._battery_percent(30.0, 9.0) == 30.0


def test_frames_of_a_burst_do_not_change_the_battery():
    c = controller(1.0)
    for _ in range(40):
        c.floor.moved(50.0, 40.0, 0.04)
    for _ in range(20):
        c.floor.measured(1.4, 0.008)
    assert c.floor.battery == 1.0
    for _ in range(100):
        c.floor.measured(0.5 * c.floor._model, 0.04)
    assert c.floor.battery < 0.65

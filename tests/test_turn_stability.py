"""Steering and recovery tests using the same profile as the live driver."""
import pytest

from src.controller import Controller
from src.drive import parse_args
from src.driving_options import controller_config
from src.lane_detector import LaneResult


def real_controller():
    return Controller(controller_config(parse_args(["--vehicle", "real", "--no-memory"])))


def view(look, offset=0, source="dashes"):
    return LaneResult(found=True, confidence=0.95, source=source, dashes=[(0, 0)] * 4,
                      offset=offset, lookahead=look, heading=look-offset, far=look, far_distance=.6)


@pytest.mark.parametrize("side", [-1, 1])
def test_derivative_cannot_cancel_a_sustained_turn(side):
    ctl = real_controller()
    for _ in range(5):
        before = ctl.step(view(side * 2.1594, side * .581), .04)
    after = ctl.step(view(side * 1.1756, side * .658), .029)
    assert abs(before.wheel - 50) == 50
    assert (after.wheel - 50) * side > 45
    ctl.emergency_stop = True
    stop = ctl.step(view(side), .001)
    assert (stop.state, stop.wheel, stop.speed) == ("e-stop", 50, 0)


@pytest.mark.parametrize("dt,source", [(.002, "dashes"), (.25, "dashes"), (.04, "boundaries")])
def test_derivative_reset_on_gap_or_source_change(dt, source):
    ctl = real_controller()
    ctl.step(view(.2), .04)
    ctl.step(view(.25), .04)
    assert ctl._d_smooth > 0
    ctl.step(view(.2, source=source), dt)
    assert ctl._d_smooth == 0


@pytest.mark.parametrize("side", [-1, 1])
def test_reacquire_and_reverse_after_a_blind_turn(side):
    ctl = real_controller()
    for _ in range(6):
        ctl.step(view(.85 * side), .04)
    for _ in range(6):
        assert side * (ctl.step(LaneResult(), .04).wheel - 50) > 0
    for new_side in (-side, side, -side):
        for dt in (.024, .052, .031, .045, .04):
            before = ctl._last.wheel
            cmd = ctl.step(view(.8 * new_side), dt)
            assert abs(cmd.wheel - before) <= ctl.cfg.wheel_rate * dt + 1e-6
        assert (cmd.wheel - 50) * new_side > 35
    for _ in range(4):
        straight = ctl.step(view(0), .04)
    assert abs(straight.wheel - 50) < 2 and ctl._commit_dir == 0


@pytest.mark.parametrize("delay", [0, .1, .188, .35])
def test_preview_anticipates_a_left_bend_before_the_near_line_moves(delay):
    def approach(side):
        ctl = real_controller()
        ctl.cfg.preview_delay = delay
        for _ in range(25):
            ctl.step(view(0), .04)
        lane = view(0)
        lane.far = .34 * side
        for _ in range(4):
            cmd = ctl.step(lane, .04)
        return cmd, ctl
    left, ctl = approach(-1)
    right, _ = approach(1)
    assert left.wheel < 50 < right.wheel
    assert left.speed <= right.speed
    if delay >= .188:
        assert left.speed < right.speed
    exiting = ctl.step(view(0), .04)
    assert exiting.speed <= left.speed + ctl.cfg.accel_per_second * .04
    ctl.step(LaneResult(), .04)
    assert ctl._preview == 0


def test_short_view_does_not_subtract_far_point_in_reverse_order():
    ctl = real_controller()
    for _ in range(20):
        ctl.step(view(0), .04)
    lane = view(.07, -.25)
    lane.far = -.06
    lane.far_y, lane.lookahead_y = 565, 475
    for _ in range(4):
        cmd = ctl.step(lane, .04)
    assert cmd.wheel > 50

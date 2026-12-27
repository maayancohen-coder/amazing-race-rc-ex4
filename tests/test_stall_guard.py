"""Stall guard (#65): told to move, turning hard, standing still -> a little more throttle until it moves."""
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config

DT = 1 / 20


def right_curve():
    return LaneResult(found=True, confidence=1.0, source="dashes", lookahead=1.0, offset=0.5, far=1.0,
                      far_distance=0.5, dashes=[(0.0, 0.0)] * 5)


def ctl(**kw):
    cfg = dict(mode="center", max_speed=28, corner_speed=26, min_horizon=0, stall_speed=0.012)
    cfg.update(kw)
    return Controller(ControllerConfig(**cfg))


def run(c, seconds, measured, look=None):
    return [c.step(look or right_curve(), DT, measured) for _ in range(int(round(seconds / DT)))]


def test_real_profile_turns_it_on():
    assert profile_config().stall_speed == 0.012


def test_boost_after_standing_still_and_at_most_8_percent():
    c = ctl()
    base = run(c, 1.0, 0.3)[-1].speed                      # driving normally
    first = run(c, 0.5, 0.0)                                # standing: nothing yet (needs 0.6 s)
    assert all(cmd.speed <= base + 0.01 for cmd in first)
    later = run(c, 2.0, 0.0)
    assert later[-1].speed > base + 5
    assert max(cmd.speed for cmd in later) <= base + 8.0 + 0.01


def test_back_to_normal_as_soon_as_it_moves():
    c = ctl()
    base = run(c, 1.0, 0.3)[-1].speed
    run(c, 2.0, 0.0)
    moving = run(c, 0.4, 0.3)
    assert moving[-1].speed <= base + 0.01


def test_not_on_a_straight_and_not_without_a_meter():
    c = ctl()
    straight = LaneResult(found=True, confidence=1.0, source="dashes", lookahead=0.0, far=0.0, far_distance=0.5,
                          dashes=[(0.0, 0.0)] * 5)
    base = run(c, 1.0, 0.3, straight)[-1].speed
    assert run(c, 2.0, 0.0, straight)[-1].speed <= base + 0.01
    n = ctl()
    base = run(n, 1.0, None)[-1].speed
    assert run(n, 2.0, None)[-1].speed <= base + 0.01


def test_off_by_default():
    c = ctl(stall_speed=0.0)
    base = run(c, 1.0, 0.3)[-1].speed
    assert run(c, 2.0, 0.0)[-1].speed <= base + 0.01

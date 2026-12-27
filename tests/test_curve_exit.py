"""Run 2026-12-27 14:44: brake before / in the curve, and let go of the wheel when the turn is over."""
from src.replay import profile_config
from tests.test_stay_on_track import DT, LOST, ctl, seen


def test_real_profile_turns_them_on():
    cfg = profile_config()
    assert cfg.lock_other_frames == 2 and cfg.curve_brake_look == 0.35


def locked(**kw):
    c = ctl(turn_lock=0.8, full_lock_look=0.6, max_speed=40, corner_speed=30, accel_per_second=200, **kw)
    for _ in range(4):
        c.step(seen(0.9), DT)
    assert c._last.wheel == 100.0
    return c


def test_two_weak_readings_on_the_other_side_end_the_lock():
    held, released = locked(), locked(lock_other_frames=2)
    for c in (held, released):
        for _ in range(12):                                # single dashes on the left while turning right
            c.step(seen(-0.4, n=1), DT)
    assert released._lock_dir == 0 and released._last.wheel < 50
    one = locked(lock_other_frames=2)
    one.step(seen(-0.4, n=1), DT)                          # one such reading is not enough
    assert one._lock_dir == 1.0


def test_brakes_to_corner_speed_when_the_curve_comes_into_view():
    c = ctl(curve_brake_look=0.35, max_speed=40, corner_speed=30, accel_per_second=200)
    for _ in range(20):
        c.step(seen(0.0), DT)
    assert c._last.speed > 38
    assert c.step(seen(0.4), DT).speed <= 30


def test_hard_wheel_with_a_line_close_or_lost_is_never_fast():
    c = locked(curve_brake_look=0.35, wall_guard=0.65)
    near = seen(0.9)
    near.wall_free, near.open_side = 0.4, 1.0
    for _ in range(20):
        assert c.step(near, DT).speed <= 30
    assert c.step(LOST, DT).speed <= 30

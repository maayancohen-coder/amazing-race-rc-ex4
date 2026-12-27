"""Tiered steering (src/tiers.py): what is seen -> a tier, the last frames vote for the side, one mechanism steers."""
import numpy as np

from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config
from src.tiers import Tiers

DT = 1 / 22


def lane(n=5, look=0.0, wall=None, open_side=0.0, conf=None):
    """n dashes whose path bends by `look`; wall = row (0..1) of a solid line straight ahead, 1 = at the car."""
    pts = [(look * 3.0 * y * y, y) for y in np.linspace(0.04, 0.22, max(2, n))]
    out = LaneResult(found=n > 0, source="dashes" if n else "none", lookahead=look, far=look, far_distance=0.5,
                     confidence=conf if conf is not None else {0: 0.0, 1: 0.55, 2: 0.8}.get(n, 1.0),
                     dashes=[(0.0, 0.0)] * n, path=pts if n else [], open_side=open_side)
    out.frame_w, out.frame_h = 640, 360
    if wall is not None:
        out.wall_free, out.wall_point = 1 - wall, (320.0, 200 + 150 * wall)
    return out


def ctl(**kw):
    cfg = dict(tiers=True, mode="center", floor_reach=0.14, floor_memory=0.18, floor_top=0.45, floor_corner=0.10,
               max_speed=40, corner_speed=30, corner_min_mps=0.06, accel_per_second=25, give_up_seconds=4.0)
    cfg.update(kw)
    return Controller(ControllerConfig(**cfg))


def drive(c, seen, n):
    return [c.step(seen, DT) for _ in range(n)]


def test_real_profile_uses_the_tiers():
    assert profile_config().tiers is True and Controller(profile_config()).tiers is not None


def test_the_six_tiers():
    def tier(seen, wall=None):
        return Tiers().update(seen, wall, 0.0, 0.0, DT)
    assert tier(lane(5)) == 1 and tier(lane(2)) == 2 and tier(lane(1)) == 3
    assert tier(lane(0, open_side=0.6), 0.2) == 4 and tier(lane(0, open_side=0.1), 0.2) == 5
    assert tier(lane(0)) == 6 and tier(lane(0, open_side=0.6), 0.6) == 6
    assert tier(lane(5, conf=0.3)) == 6                      # dashes on a surface that is not the mat


def test_two_strong_frames_change_the_side_one_weak_frame_does_not():
    t = Tiers()
    for _ in range(4):
        t.update(lane(5, 0.6), None, 0, 0, DT)
    assert t.side == 1
    t.update(lane(1, -0.5), None, 0, 0, DT)
    assert t.side == 1
    t.update(lane(5, -0.6), None, 0, 0, DT)
    t.update(lane(5, -0.6), None, 0, 0, DT)
    assert t.side == -1


def test_a_wall_does_not_overrule_the_dashes():
    t = Tiers()
    for _ in range(4):
        t.update(lane(5, 0.6), None, 0, 0, DT)
    for _ in range(12):                                      # 0.55 s of "wall, open to the left"
        t.update(lane(0, open_side=-0.9), 0.2, 0, 0, DT)
    assert t.side == 1


def test_full_lock_and_corner_speed_before_a_wall():
    c = ctl()
    drive(c, lane(5), 40)
    assert c._last.speed > 36
    cmds = drive(c, lane(5, 0.8, wall=0.6, open_side=0.6), 12)
    assert cmds[-1].wheel > 98 and cmds[-1].speed <= 31


def test_the_wheel_does_not_swing_when_the_wall_ray_flickers():
    c = ctl()
    near, missed = lane(5, 0.6, wall=0.25, open_side=0.5), lane(5, 0.6)
    drive(c, near, 10)
    wheels = [c.step(missed if k % 3 == 2 else near, DT).wheel for k in range(40)]
    assert max(abs(b - a) for a, b in zip(wheels, wheels[1:])) < 15


def test_wall_without_a_clear_side_slows_down_and_keeps_the_turn():
    c = ctl()
    drive(c, lane(5), 40)
    drive(c, lane(5, 0.8, wall=0.6, open_side=0.6), 6)
    cmds = drive(c, lane(0, wall=0.6), 10)
    assert c.tiers.tier == 5 and all(k.state == "hold" and k.wheel > 80 and k.speed <= 31 for k in cmds)


def test_lost_searches_toward_the_last_side_then_stops():
    c = ctl()
    drive(c, lane(5, 0.8), 20)
    cmds = drive(c, lane(0), int(5 / DT))
    assert any(k.state == "search" and k.wheel > 60 for k in cmds)
    assert cmds[-1].state == "stop" and cmds[-1].speed == 0


def test_emergency_stop_wins():
    c = ctl()
    drive(c, lane(5), 20)
    c.emergency_stop = True
    assert c.step(lane(5), DT).speed == 0


def test_dashes_without_a_floor_path_are_followed_and_never_end_in_a_stop():
    c = ctl()
    seen = lane(4, 0.5)
    seen.path = []
    cmds = drive(c, seen, int(6 / DT))
    assert all(k.state == "drive" for k in cmds) and cmds[-1].wheel > 60 and cmds[-1].speed > 20


def test_a_dash_against_the_vote_does_not_stop_the_car():
    c = ctl()
    drive(c, lane(5, 0.8), 20)
    assert all(k.state != "stop" for k in drive(c, lane(1, -0.1), int(6 / DT)))


def test_weak_dashes_do_not_reverse_a_curve_strong_dashes_showed():
    # run 16:30, 65.9 - 67.0 s: right curve, then 2 wrong pieces on the left, then only the wall, open to the right
    c = ctl()
    drive(c, lane(5), 20)
    drive(c, lane(4, 0.6, wall=0.5, open_side=0.3), 8)
    cmds = drive(c, lane(2, -0.3, wall=0.55, open_side=0.4), 4) + drive(c, lane(0, wall=0.55, open_side=0.5), 6)
    assert min(k.wheel for k in cmds) > 80 and c.tiers.side == 1


def test_strong_dashes_still_reverse_the_side_in_an_s_bend():
    c = ctl()
    drive(c, lane(5, 0.6), 10)
    cmds = drive(c, lane(5, -0.6), 5)
    assert c.tiers.side == -1 and cmds[-1].wheel < 50
    assert drive(c, lane(2, -0.4), 3)[-1].wheel < 50


def test_weak_dashes_may_change_the_side_once_the_curve_is_over():
    t = Tiers()
    for look in [0.6] * 4 + [0.0] * 4 + [-0.4] * 5:
        t.update(lane(5 if look >= 0 else 2, look), None, 0, 0, DT)
    assert t.side == -1

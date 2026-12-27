"""Small bugs found in the audit of run 2026-12-27 15:34."""
import numpy as np

from src.analyze_run import find_events, summarize
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config
from src.track_memory import TrackMemory

DT = 1 / 25


def path_lane(bend=0.0):
    """Dashes on the floor, straight or bending right."""
    pts = [(bend * y * y, y) for y in np.linspace(0.05, 0.25, 6)]
    return LaneResult(found=True, confidence=1.0, source="dashes", lookahead=bend * 0.1, far=bend * 0.1,
                      far_distance=0.5, dashes=[(0.0, 0.0)] * 5, path=pts)


def ctl(**kw):
    cfg = dict(mode="center", floor_reach=0.14, floor_memory=0.18, floor_top=0.45, floor_corner=0.10, max_speed=40,
               corner_speed=30, accel_per_second=25)
    cfg.update(kw)
    return Controller(ControllerConfig(**cfg))


def test_real_profile():
    assert profile_config().corner_min_mps == 0.06


def test_no_speeding_up_while_following_the_line_from_memory():
    c = ctl()
    while c._last.speed < 33:
        c.step(path_lane(), DT)
    at_loss = c._last.speed
    blind = [c.step(LaneResult(), DT) for _ in range(4)]
    assert all(b.state == "hold" and b.speed <= at_loss + 1e-6 for b in blind)


def test_corner_cap_never_stops_the_car_when_the_top_speed_is_lowered():
    c = ctl(max_speed=30, corner_speed=22, curve_brake_look=0.35, corner_min_mps=0.06, wall_guard=0.65)
    cmd = c._last.__class__(100.0, 30.0, "drive")
    near = path_lane()
    near.wall_free, near.open_side = 0.5, 1.0
    assert 28 <= c._curve_brake(cmd, near).speed <= 30          # full lock needs ~29 % to move at all
    c.cfg.corner_min_mps = 0.0
    assert c._curve_brake(cmd, near).speed == 22                # before


def test_fps_is_not_inflated_by_bursts():
    c = ctl()
    for k in range(200):
        c.step(path_lane(), 0.01 if k % 2 else 0.09)            # 20 frames per second, in pairs
    assert 17 < c._fps < 24


def test_pause_ends_a_loss():
    rows = [dict(time=str(t), frame=str(i), state=s, wheel="50", speed="30", lookahead="0")
            for i, (t, s) in enumerate([(0.0, "drive"), (0.1, "hold"), (0.6, "hold"), (9.0, "drive"), (9.1, "drive")])]
    s = summarize(rows, find_events(rows))
    assert s["longest_loss_s"] == 0.5 and s["line_lost"] == 1


def test_a_loss_after_the_pause_is_a_new_one():
    rows = [dict(time=str(t), frame=str(i), state=s, wheel="50", speed="30", lookahead="0")
            for i, (t, s) in enumerate([(0.0, "hold"), (0.4, "hold"), (9.0, "hold"), (9.3, "drive")])]
    s = summarize(rows, find_events(rows))
    assert s["line_lost"] == 2 and s["longest_loss_s"] == 0.4


def test_paused_car_drives_no_distance_and_loses_its_place():
    c = ctl()
    for _ in range(20):
        c.step(path_lane(), DT)
    c.standing()
    assert c._last.speed == 0 and c._speed == 0
    m = TrackMemory("t")
    m.profile, m.map, m.localized = [0.1] * 30, np.zeros(60), True
    m.interrupted()
    assert not m.profile and not m.ready and m.map is not None

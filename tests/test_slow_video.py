"""Slow video (#65): a long gap between frames caps the speed at the corner speed until frames are normal again."""
from src.controller import Command, Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config


def straight():
    return LaneResult(found=True, confidence=1.0, source="dashes", lookahead=0.0, far=0.0, far_distance=0.5,
                      dashes=[(0.0, 0.0)] * 5)


def at_speed(gap=0.25):
    c = Controller(ControllerConfig(mode="center", max_speed=28, corner_speed=26, accel_per_second=100,
                                    min_horizon=0, slow_frame_gap=gap))
    for _ in range(30):
        c.step(straight(), 1 / 25)
    return c


def test_real_profile_turns_it_on_and_keeps_28_26():
    cfg = profile_config()
    assert cfg.slow_frame_gap == 0.12
    assert cfg.slow_frame_recover == 5
    assert cfg.max_speed == 40 and cfg.corner_speed == 30      # exp/stay-on-track-fast: 32 %


def test_gap_caps_speed_until_frames_are_normal_again():
    c = at_speed()
    assert c.step(straight(), 1 / 25).speed > 26.5
    assert c.step(straight(), 0.4).speed <= 26.0               # 0.4 s blind
    assert c.step(straight(), 1 / 25).speed <= 26.0
    assert c.step(straight(), 1 / 25).speed <= 26.0
    speeds = [c.step(straight(), 1 / 25).speed for _ in range(5)]
    assert speeds[-1] > 26.5                                    # back to full speed


def test_a_new_gap_starts_the_count_again():
    c = at_speed()
    c.step(straight(), 0.4)
    c.step(straight(), 1 / 25)
    assert c.step(straight(), 0.3).speed <= 26.0
    assert c.step(straight(), 1 / 25).speed <= 26.0


def test_short_gaps_do_nothing_and_off_by_default():
    c = at_speed()
    assert all(c.step(straight(), 0.2).speed > 26.5 for _ in range(5))
    off = at_speed(gap=0.0)
    assert off.step(straight(), 0.5).speed > 26.5


def test_wifi_scan_bursts_keep_the_corner_speed():
    """Run 2026-12-27 17:25: every WiFi scan (3.7 s) brings 3-4 frames together, then nothing for about 0.17 s."""
    cfg = profile_config({"mode": "real"})
    ctl = Controller(cfg)
    fast = Command(50.0, cfg.max_speed)
    for _ in range(5):                                      # warm up: normal video is not slowed down
        assert ctl._slow_video(fast, 0.04).speed == cfg.max_speed
    for dt in (0.17, 0.02, 0.02, 0.18, 0.03, 0.01, 0.03, 0.17):
        assert ctl._slow_video(fast, dt).speed < cfg.max_speed
    for _ in range(cfg.slow_frame_recover):
        last = ctl._slow_video(fast, 0.04)
    assert last.speed == cfg.max_speed

"""exp/stay-on-track-fast: re-entry wheel cap, HOLD/SEARCH ramp-down, hazards, match, A/B summary numbers."""
import numpy as np
import cv2

from src.analyze_run import summarize
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneDetector, LaneResult
from src.replay import detector_config, profile_config
from src.track_memory import TrackMemory

DT = 1 / 20
LOST = LaneResult(found=False, confidence=0.0)


def seen(look, n=5):
    return LaneResult(found=True, confidence=1.0, source="dashes", lookahead=look, offset=look * 0.5, far=look,
                      far_distance=0.5, dashes=[(0.0, 0.0)] * n)


def ctl(**kw):
    cfg = dict(mode="center", max_speed=28, corner_speed=26, k_lookahead=0.8, k_offset=0.0, k_derivative=0.0)
    cfg.update(kw)
    return Controller(ControllerConfig(**cfg))


def test_real_profile_settings():
    cfg = profile_config()
    assert cfg.reentry_max_step == 20 and cfg.hold_slow == 0 and cfg.map_extra == 8   # hold_slow: worse in replay
    assert cfg.max_speed == 40 and cfg.floor_top == 0.45 and cfg.turn_speedup == 0.5 and cfg.full_lock_look == 0.6
    assert cfg.map_min_fps == 15 and cfg.map_max_delay_ms == 270 and cfg.map_min_match == 0.8


def test_reentry_moves_the_wheel_at_most_20_per_frame():
    for step, limited in ((20.0, True), (0.0, False)):
        c = ctl(reentry_max_step=step)
        for _ in range(5):
            c.step(seen(-0.9), DT)                         # hard left
        for _ in range(8):
            c.step(LOST, DT)                               # hold
        before = c._last.wheel
        after = c.step(seen(0.9), DT).wheel                # the line is back, hard right
        assert (abs(after - before) <= 20.01) == limited


def test_hold_slows_down_gradually_to_23():
    c = ctl(hold_slow=4.0, accel_per_second=100)
    for _ in range(20):
        c.step(seen(0.0), DT)
    speeds = [c.step(LOST, DT).speed for _ in range(int(3 / DT))]
    assert speeds[0] > 25 and min(speeds) >= 23 - 1e-6 and speeds[-1] <= 23.5
    off = ctl(accel_per_second=100)
    for _ in range(20):
        off.step(seen(0.0), DT)
    assert [off.step(LOST, DT).speed for _ in range(int(3 / DT))][-1] > 25


def learned_memory():
    m = TrackMemory("t")
    m.map = np.sin(np.linspace(0, 6.28, 160))
    m.localized, m.position = True, 40.0
    return m


def test_hazards_are_marked_found_ahead_and_saved(tmp_path):
    m = learned_memory()
    m.mark_hazard()
    m.mark_hazard()                                         # the same place only once
    assert m.hazards == [40]
    m.position = 25.0
    assert m.hazard_ahead(1.0)                              # 15 samples = 0.75 m ahead
    m.position = 0.0
    assert not m.hazard_ahead(1.0)
    m.save(tmp_path)
    assert TrackMemory.load("t", tmp_path).hazards == [40]


def test_middle_from_two_solids_can_be_switched_off():
    frame = np.full((360, 640, 3), (160, 115, 215), np.uint8)
    cv2.line(frame, (150, 359), (260, 200), (20, 20, 20), 7)
    cv2.line(frame, (490, 359), (380, 200), (20, 20, 20), 7)
    from dataclasses import replace
    on = LaneDetector(replace(detector_config(), middle_from_boundaries=True)).detect(frame)
    off = LaneDetector(replace(detector_config(), middle_from_boundaries=False)).detect(frame)
    assert off.source != "boundaries"
    assert on.source in ("boundaries", "none")
    assert detector_config().middle_from_boundaries is False            # real profile


def test_summary_has_the_ab_numbers():
    rows = []
    for i in range(40):
        rows.append({"time": f"{i * 0.05:.2f}", "state": "drive", "speed": "28", "wheel": "40" if i % 10 else "100",
                     "source": "boundaries" if i < 3 else "dashes", "n_dashes": "0" if i < 3 else "4",
                     "confidence": "1", "delay_ms": str(200 + i), "map_active": "1" if i > 20 else "0",
                     "map_fallbacks": "1", "map_position_m": f"{(i * 0.3) % 3:.2f}"})
    s = summarize(rows, [])
    assert s["boundaries_only_frames"] == 3
    assert s["wheel_jumps_gt50_per_min"] > 0
    assert s["delay_p95_ms"] >= 235 and s["map_fallbacks"] == 1
    assert "lap_times_s" in s and s["map_active_percent"] > 0


def test_turned_in_the_car_slows_less_in_the_curve():
    def curve_speed(speedup):
        c = Controller(ControllerConfig(floor_reach=0.14, max_speed=60, corner_speed=26, floor_top=0.40,
                                        floor_corner=0.10, turn_speedup=speedup))
        c._out = c._last = c._last.__class__(90.0, 30.0, "drive")
        c.floor.bend = 9.0                                   # full lock
        first = c._floor_speed()                             # just turned in
        c._turn_t = 0.5                                      # turned in for 0.5 s
        return first, c._floor_speed()
    first, later = curve_speed(0.5)
    assert later > first + 3
    assert curve_speed(0.0)[1] == first                      # off: the same all through the curve


def test_hold_and_guard_do_not_swing_the_wheel():
    c = ctl(reentry_max_step=20.0, guard_max_step=25.0, wall_guard=0.65)
    for _ in range(5):
        c.step(seen(0.0), DT)
    c.step(LOST, DT)
    wheels = []
    for k in range(20):                                    # line lost, the "wall" flips sides every frame
        wall = LaneResult(found=False, confidence=0.0)
        wall.wall_free, wall.open_side = 0.1, (1.0 if k % 2 else -1.0)
        wheels.append(c.step(wall, DT).wheel)
    assert max(abs(b - a) for a, b in zip(wheels, wheels[1:])) <= 25.01
    assert profile_config().guard_max_step == 25


def test_a_curve_in_steady_dashes_breaks_the_wheel_all_the_way():
    on = ctl(full_lock_look=0.6, turn_lock=0.8)
    off = ctl(turn_lock=0.8)
    assert on.step(seen(0.7), DT).wheel == 100.0
    assert off.step(seen(0.7), DT).wheel < 90
    assert on.step(seen(-0.7), DT).wheel == 0.0
    assert 40 < ctl(full_lock_look=0.6, turn_lock=0.8).step(seen(0.2), DT).wheel < 70    # straight: no lock


def test_dashes_only_learning_skips_lost_frames_without_restarting():
    from src.track_memory import TrackMemory
    c = Controller(ControllerConfig(learn_dashes_only=True, max_speed=30, corner_speed=26), memory=TrackMemory("t"))
    for _ in range(60):
        c.step(seen(0.3), DT)
    n = len(c.memory.profile)
    for _ in range(40):                                        # 2 s lost
        c.step(LOST, DT)
    assert len(c.memory.profile) >= n                          # kept (not restarted)

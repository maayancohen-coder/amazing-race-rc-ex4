"""#59: A/B settings from the command line, lap 2+ speed from the map, throttled-PC cap, A/B table."""

import numpy as np

from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config
from src.track_memory import TrackMemory


def test_set_flag_parses_values():
    from src.drive import parse_settings
    assert parse_settings(["wall_guard=0", "map_speed=true", "map_ahead=1.5", "mode=center"]) == \
        {"wall_guard": 0, "map_speed": True, "map_ahead": 1.5, "mode": "center"}


def ready_map(bends, position=0):
    m = TrackMemory("t")
    m.map = np.array(bends, float)
    m.position, m.localized, m.match = float(position), True, 1.0
    return m


def floor_controller(memory, **kw):
    ctl = Controller(profile_config(max_speed=40, corner_speed=30, map_speed=True, **kw), memory=memory)
    ctl.floor.bend = 0.0
    ctl._fps = 25.0
    ctl._clock = 10.0
    return ctl


def test_map_slows_down_before_a_curve_it_shows():
    straight = floor_controller(ready_map([0.0] * 200))
    assert abs(straight._floor_speed() - 40) < 0.5            # straight ahead on the map: Top %
    curve = floor_controller(ready_map([0.0] * 10 + [0.9] * 30 + [0.0] * 160))
    assert abs(curve._floor_speed() - 30) < 0.5               # a curve within 1 m: Corner % already now


def test_map_is_not_used_when_unsafe():
    curve = [0.0] * 10 + [0.9] * 30 + [0.0] * 160
    bad_match = floor_controller(ready_map(curve)); bad_match.memory.match = 0.5
    slow_pc = floor_controller(ready_map(curve)); slow_pc._fps = 12.0
    late = floor_controller(ready_map(curve)); late._delays = [260.0] * 50
    lost = floor_controller(ready_map(curve)); lost._last_long_loss = 9.0
    off = Controller(profile_config(max_speed=40, corner_speed=30), memory=ready_map(curve)); off.floor.bend = 0.0
    off._fps, off._clock = 25.0, 10.0
    for ctl in (bad_match, late, lost, off):
        assert abs(ctl._floor_speed() - 40) < 0.5            # lap 1 speed
    assert slow_pc._map_speed() is None


def test_hazard_counts_as_a_curve():
    m = ready_map([0.0] * 200, position=0)
    m.hazards = {5}
    assert abs(floor_controller(m)._floor_speed() - 30) < 0.5


def test_hazards_are_marked_saved_and_loaded(tmp_path):
    m = ready_map([0.1] * 100, position=42)
    m.cfg.spacing = 0.05
    m.mark_hazard()
    assert m.hazards == {42}
    m.save(tmp_path)
    assert TrackMemory.load("t", tmp_path).hazards == {42}


def test_throttled_pc_caps_speed_at_corner_speed():
    ctl = Controller(ControllerConfig(mode="center", max_speed=40, corner_speed=28, accel_per_second=1000))
    straight = LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 6)
    fast = [ctl.step(straight, 1 / 25).speed for _ in range(30)][-1]
    slow_ctl = Controller(ControllerConfig(mode="center", max_speed=40, corner_speed=28, accel_per_second=1000))
    slow = [slow_ctl.step(straight, 1 / 9).speed for _ in range(30)][-1]
    assert fast > 30 and slow <= 28


def test_ab_report_on_two_recorded_runs():
    from src.ab_report import table
    runs, means = table([("A", "results/real_20261222_222937"), ("B1", "results/real_20261223_151339")])
    b1 = runs[1][1]
    assert b1["lost_percent"] == 7.9 and b1["boundaries_only_frames"] == 97
    assert "boundaries_only_frames > 0" in b1["fails"]


def _memory_controller():
    ctl = Controller(profile_config())
    ctl.floor.wheel_from_memory = lambda farthest: 66.0      # the memory wants to straighten up
    return ctl


def test_memory_never_turns_less_than_at_the_loss():
    # #62: run 16:23, 15.9-17.9 s - the memory went 80 -> 66 inside the right turn
    from src.controller import Command
    ctl = _memory_controller()
    ctl._last = Command(80.0, 28.0, "drive")
    cmd = ctl.step(LaneResult(found=False), 1 / 20)
    assert cmd.state == "hold" and cmd.wheel >= 80


def test_steady_weak_readings_beat_the_memory():
    from src.controller import Command
    ctl = _memory_controller()
    ctl._last = Command(80.0, 28.0, "drive")
    weak = lambda look: LaneResult(found=True, confidence=0.37, source="dashes", dashes=[(0, 0)], lookahead=look,
                                   offset=look, far=look)
    cmds = [ctl.step(weak(0.87 + 0.04 * i), 1 / 20) for i in range(4)]
    assert cmds[-1].wheel > 90                                # the weak guide turns toward the dash at +0.9


def test_map_active_and_fallbacks_are_counted():
    curve = [0.0] * 10 + [0.9] * 30 + [0.0] * 160
    ctl = floor_controller(ready_map(curve))
    ctl._floor_speed()
    assert ctl.map_active and ctl.map_fallbacks == 0
    ctl.memory.match = 0.4                                  # the map stops matching
    ctl._floor_speed()
    assert not ctl.map_active and ctl.map_fallbacks == 1

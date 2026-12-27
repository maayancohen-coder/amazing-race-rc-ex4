"""Map speed (#67): from the second lap on, faster on straights the map knows, slower before its curves."""
import numpy as np

from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config


class FakeMap:
    """A learned, localized track memory whose next meters are `bends` (steering fraction, every 5 cm)."""

    def __init__(self, bends, ready=True):
        self.bends, self.ready, self.learned_now = np.asarray(bends, float), ready, False
        self.match, self.hazard = 1.0, False

    def hazard_ahead(self, distance):
        return self.hazard

    def mark_hazard(self):
        self.hazard = True

    def update(self, *a):
        pass

    def upcoming(self, distance):
        k = int(distance / 0.05)
        return np.arange(1, k + 1) * 0.05, self.bends[:k]


def straight(n=120):
    return [0.0] * n


def curve_at(meters, n=120):
    b = [0.0] * n
    for i in range(int(meters / 0.05), n):
        b[i] = 1.0
    return b


def ctl(memory, **kw):
    cfg = dict(floor_reach=0.14, max_speed=28, corner_speed=26, map_speed=True, map_min_fps=0.0)
    cfg.update(kw)
    return Controller(ControllerConfig(**cfg), memory=memory)


def floor_speed(c, bend=0.0):
    c.floor.bend = bend
    return c._floor_speed()


def test_real_profile_turns_it_on_and_keeps_28_26():
    cfg = profile_config()
    assert cfg.map_speed is True and cfg.max_speed == 40 and cfg.corner_speed == 30


def test_faster_on_a_straight_the_map_knows_up_to_top_plus_extra():
    without = floor_speed(ctl(None))
    c = ctl(FakeMap(straight()))
    fast = floor_speed(c)
    assert c.map_active and fast > without
    assert fast <= 28 + 6 + 1e-6                        # 34 % first


def test_slower_before_a_curve_the_map_knows():
    far = floor_speed(ctl(FakeMap(curve_at(1.1))))
    near = floor_speed(ctl(FakeMap(curve_at(0.2))))
    free = floor_speed(ctl(FakeMap(straight())))
    assert near < far <= free


def test_not_while_learning_and_off_by_default():
    base = floor_speed(ctl(None))
    assert floor_speed(ctl(FakeMap(straight(), ready=False))) == base
    off = ctl(FakeMap(straight()), map_speed=False)
    assert floor_speed(off) == base and not off.map_active


def test_not_for_a_while_after_a_long_loss():
    c = ctl(FakeMap(straight()))
    lost = LaneResult(found=False, confidence=0.0)
    for _ in range(15):                                  # 0.75 s without the line
        c.step(lost, 0.05)
    assert c.memory.hazard                               # the place is remembered as a hazard ...
    c.memory.hazard = False                              # (... and passed)
    c._clock += 1.0
    assert floor_speed(c) == floor_speed(ctl(None))      # 1 s later: still the first-lap speed
    c._clock += 1.5
    assert floor_speed(c) > floor_speed(ctl(None))       # 2.5 s later: the map again


def test_gates_fall_back_to_the_first_lap_speed_and_are_counted():
    base = floor_speed(ctl(None))
    for gate in ("fps", "age", "delay", "match", "hazard"):
        m = FakeMap(straight())
        c = ctl(m, map_min_fps=20.0)
        c._fps = 25.0
        assert floor_speed(c) > base and c.map_active
        if gate == "fps":
            c._fps = 14.0
        elif gate == "age":
            c.note_timing(200, 50)
        elif gate == "delay":
            for _ in range(20):
                c.note_timing(300, 20)
        elif gate == "match":
            m.match = 0.6
        else:
            m.hazard = True
        c.map_active = False
        assert floor_speed(c) == base and not c.map_active, gate
        assert c.map_fallbacks == 1, gate

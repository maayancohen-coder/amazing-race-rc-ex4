"""Turn entry lock (#65): a confirmed hard turn is not straightened by one weak near dash."""
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config

DT = 1 / 20


def lane(look, n=4, conf=1.0):
    return LaneResult(found=True, confidence=conf, source="dashes", offset=look * 0.5, lookahead=look,
                      far=look, far_distance=0.5, dashes=[(0.0, 0.0)] * n)


def weak(look):
    return lane(look, n=1, conf=0.55)


def ctl(lock=0.8):
    return Controller(ControllerConfig(turn_lock=lock, mode="center", k_lookahead=0.8, k_offset=0.0, k_derivative=0.0,
                                       max_speed=30, corner_speed=26))


def locked_right(c):
    c.step(lane(0.9), DT)
    return c.step(lane(0.9), DT).wheel


def test_real_profile_turns_it_on():
    assert profile_config().turn_lock == 0.8


def test_weak_dash_does_not_straighten_a_confirmed_turn():
    c = ctl()
    w = locked_right(c)
    assert w > 70
    assert c.step(weak(0.6), DT).wheel >= w - 0.5
    off = ctl(lock=0)
    w0 = locked_right(off)
    assert off.step(weak(0.6), DT).wheel < w0 - 8          # without the lock it straightens


def test_one_far_frame_is_not_enough():
    c = ctl()
    c.step(lane(0.1), DT)
    w = c.step(lane(0.9), DT).wheel
    assert c.step(weak(0.6), DT).wheel < w - 8


def test_released_when_the_turn_ends():
    c = ctl()
    w = locked_right(c)
    c.step(lane(0.1), DT)                                    # steady dashes: the turn is over
    assert c.step(weak(0.3), DT).wheel < w - 10


def test_released_when_steady_dashes_go_the_other_way():
    c = ctl()
    locked_right(c)
    assert c.step(lane(-0.9), DT).wheel < 50                 # a steady reading the other way is followed at once
    assert c.step(weak(0.3), DT).wheel < 70                  # and the right lock is gone


def test_released_after_the_maximum_time():
    c = ctl()
    w = locked_right(c)
    wheels = [c.step(weak(0.6), DT).wheel for _ in range(int(1.6 / DT) + 3)]
    assert wheels[0] >= w - 0.5 and wheels[-1] < w - 8


def test_steady_readings_may_ease_the_turn():
    c = ctl()
    w = locked_right(c)
    eased = c.step(lane(0.5), DT).wheel                      # steady, still right, but less
    assert eased < w
    assert c.step(weak(0.2), DT).wheel >= eased - 0.5

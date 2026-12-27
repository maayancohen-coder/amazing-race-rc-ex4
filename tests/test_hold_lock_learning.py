"""#67: the turn lock also holds while the line is lost; a dirty stretch starts the lap learning again."""
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import profile_config
from src.track_memory import TrackMemory
from tests.test_turn_entry import DT, ctl, lane, locked_right

LOST = LaneResult(found=False, confidence=0.0)


def test_real_profile_turns_clean_learning_on():
    cfg = profile_config()
    assert cfg.learn_lost == 1.0 and cfg.learn_dashes_only      # restart after a loss > 1 s, skip lost frames


def test_lock_holds_the_wheel_while_the_line_is_lost():
    c = ctl()
    w = locked_right(c)
    wheels = [c.step(LOST, DT).wheel for _ in range(10)]          # 0.5 s without the line
    assert min(wheels) >= w - 0.5


def test_lock_lets_go_after_the_maximum_time_while_lost():
    c, off = ctl(), ctl(lock=0)
    locked_right(c)
    locked_right(off)
    for _ in range(int(3.0 / DT)):
        w, w_off = c.step(LOST, DT).wheel, off.step(LOST, DT).wheel
    assert c._lock_dir == 0 and abs(w - w_off) < 0.5               # the normal hold / search takes over


def learner(learn_lost=1.0):
    return Controller(ControllerConfig(learn_lost=learn_lost, max_speed=30, corner_speed=26), memory=TrackMemory("t"))


def drive(c, seconds, look=0.3):
    for _ in range(int(seconds / DT)):
        c.step(lane(look), DT)


def test_long_loss_starts_learning_again():
    c = learner()
    drive(c, 3.0)
    assert len(c.memory.profile) > 10
    for _ in range(int(1.5 / DT)):
        c.step(LOST, DT)
    assert len(c.memory.profile) == 0


def test_pause_starts_learning_again_and_short_losses_do_not():
    c = learner()
    drive(c, 3.0)
    n = len(c.memory.profile)
    for _ in range(int(0.4 / DT)):
        c.step(LOST, DT)
    drive(c, 0.5)
    assert len(c.memory.profile) > n                               # a short loss keeps the lap
    c.step(lane(0.3), 5.0)                                         # paused 5 s, put back
    assert len(c.memory.profile) == 0


def test_off_by_default_and_a_learned_map_is_kept():
    c = learner(learn_lost=0.0)
    drive(c, 3.0)
    n = len(c.memory.profile)
    for _ in range(int(1.5 / DT)):
        c.step(LOST, DT)
    assert len(c.memory.profile) >= n
    m = TrackMemory("t")
    m.map = [0.0] * 50
    m.restart_learning()
    assert m.map is not None

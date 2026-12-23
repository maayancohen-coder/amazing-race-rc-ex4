"""Replay regression check (#34): the recorded real runs 2026-12-21 23:50 and 2026-12-22 00:34 through today's
code. Open loop: same pictures, new decisions (see src/replay.py)."""

import json
from pathlib import Path

import pytest

from src.car_link import CarLinkConfig, to_bytes
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.replay import load_run, metrics, profile_config, recorded_config, recorded_metrics, replay

RUN_0034 = "results/real_20261222_003435"
RUN_2350 = "results/real_20261221_235038"
DT = 1 / 25


def test_steer_byte_1_is_full_left_not_a_reset():
    cfg = CarLinkConfig()
    assert to_bytes(0, 20, cfg)[0] == 1                      # full LEFT uses the whole byte range (measured)
    assert to_bytes(100, 20, cfg)[0] == 0xCF                 # full right: as in the 01:29 run
    assert to_bytes(50, 20, cfg)[0] == cfg.steer_center      # straight (0x70 measured 2026-12-22)


@pytest.mark.parametrize("run", [RUN_0034, RUN_2350])
def test_recorded_metrics_match_the_runs_own_summary(run):
    summary = json.loads(Path(run, "summary.json").read_text())
    m = recorded_metrics(run)
    for key in ("lost_percent", "line_lost", "wheel_full_lock", "stops", "states"):
        assert m[key] == summary[key]


def test_replay_is_deterministic():
    a, _ = replay(RUN_0034)
    b, _ = replay(RUN_0034)
    assert a == b


@pytest.mark.parametrize("run", [RUN_0034, RUN_2350])
def test_replay_with_the_runs_own_settings_stays_close_to_the_recording(run):
    # sanity check of the replay itself: the old settings through today's code decide almost the same
    rows, race = load_run(run)
    m = metrics(replay(run, recorded_config(race))[0])
    rec = recorded_metrics(run)
    assert abs(m["lost_percent"] - rec["lost_percent"]) <= 2.0
    assert m["stop_frames"] == rec["stop_frames"]


def test_0034_searches_toward_the_dash_not_away_from_it():
    # 13.4 - 15.1 s: one weak dash moves from +0.31 to +0.98 (right); the old code searched full LEFT,
    # left the mat and stopped
    rows, _ = load_run(RUN_0034)
    new, _ = replay(RUN_0034)
    window = [(r, n) for r, n in zip(rows, new) if 13.5 <= float(r["time"]) <= 15.05]
    assert all(float(r["wheel"]) <= 5 for r, _ in window)                  # the recording: full left
    assert all(float(n["wheel"]) >= 85 for _, n in window)                 # now: right, toward the dash


@pytest.mark.parametrize("run", [RUN_0034, RUN_2350])
def test_regression_no_worse_than_the_recording(run):
    rec = recorded_metrics(run)
    new = replay(run)[1]
    lost_locks = lambda m: max([v for k, v in m["longest_full_lock_by_state"].items() if k != "drive"], default=0)
    assert lost_locks(new) < lost_locks(rec)            # shorter full lock while the line is lost
    assert new["stop_frames"] <= rec["stop_frames"]
    assert new["violations"] == 0


def test_2350_stops_less():
    assert replay(RUN_2350)[1]["stop_frames"] < recorded_metrics(RUN_2350)["stop_frames"]


def _has_video(run):
    return Path(run, "original.mp4").exists() or Path(run, "original_360p.mp4").exists()


@pytest.mark.skipif(not (_has_video(RUN_0034) and _has_video(RUN_2350)), reason="no video for the replay")
def _picture_steering(run):
    """The picture-based steering these numbers were measured with (before the floor steering of #41, which is
    open loop meaningless: it steers by where it thinks the car moved)."""
    from src.lane_detector import DetectorConfig
    _, race = load_run(run)
    return dict(cfg=profile_config(race, floor_reach=0.0), video=True, detector=DetectorConfig(metric=False))


def test_video_replay_loses_the_line_less():
    for run in (RUN_0034, RUN_2350):
        rows, m = replay(run, **_picture_steering(run))
        rec = recorded_metrics(run)
        assert len(rows) == m["frames"] > 600
        assert m["lost_percent"] < rec["lost_percent"] - 5          # measured: 26.7 -> 13.9, 25.6 -> 19.3
        assert m["line_lost"] < rec["line_lost"]
    # 00:34: no stop while the car was still on the mat (it left it at ~16 s and faced the wall)
    rows, _ = replay(RUN_0034, **_picture_steering(RUN_0034))
    assert all(float(r["time"]) > 20.0 for r in rows if r["state"] == "stop")
    assert replay(RUN_2350, **_picture_steering(RUN_2350))[1]["stop_frames"] < recorded_metrics(RUN_2350)["stop_frames"]


# ---- weak guide (unit)

def weak(look):
    return LaneResult(found=True, confidence=0.38, source="dashes", dashes=[(0, 0)], offset=look, lookahead=look,
                      far=look)


def lost_right_after_left_turn(cfg):
    ctl = Controller(cfg)
    for _ in range(20):
        ctl.step(LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 4, offset=-0.3,
                            lookahead=-0.4, far=-0.4), DT)
    return ctl, [ctl.step(weak(0.3 + 0.05 * i), DT) for i in range(15)]


def test_weak_guide_turns_toward_a_steady_weak_dash():
    _, cmds = lost_right_after_left_turn(ControllerConfig(weak_frames=3, give_up_seconds=0.3))
    assert cmds[-1].wheel > 80 and cmds[-1].state in ("hold", "search")
    assert all(c.state != "stop" for c in cmds)          # the track is in view: no give-up


def test_weak_guide_off_by_default():
    _, cmds = lost_right_after_left_turn(ControllerConfig(give_up_seconds=0.3))
    assert cmds[-1].wheel < 50 or cmds[-1].state == "stop"


def test_weak_guide_ignores_jumping_readings():
    ctl = Controller(ControllerConfig(weak_frames=3))
    for _ in range(20):
        ctl.step(LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 4, lookahead=-0.4,
                            offset=-0.3, far=-0.4), DT)
    cmds = [ctl.step(weak(0.8 if i % 2 else -0.8), DT) for i in range(12)]
    assert all(c.wheel < 50 for c in cmds)               # never steady: keeps the left hold / search


def test_real_profile_turns_the_weak_guide_on():
    assert profile_config().weak_frames == 3


def test_no_give_up_while_a_weak_dash_is_in_view():
    # run 01:29, 137.1 s: the line came back as one weak dash just when the give-up time ran out
    ctl = Controller(ControllerConfig(weak_frames=3, give_up_seconds=0.5))
    for _ in range(10):
        ctl.step(LaneResult(found=True, confidence=1.0, source="dashes", dashes=[(0, 0)] * 4, lookahead=0.1,
                            offset=0.1, far=0.1), DT)
    for _ in range(20):
        ctl.step(LaneResult(found=False), DT)            # 0.8 s blind: past give-up
    cmds = [ctl.step(weak(0.35 + 0.02 * i), DT) for i in range(6)]
    assert all(c.state != "stop" and c.speed > 0 for c in cmds)
    assert cmds[-1].wheel > 50                            # and turns toward it once it is steady

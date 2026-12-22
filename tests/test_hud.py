"""Tests for the aviation-style HUD (Issue #19)."""

import time
from dataclasses import replace

import numpy as np
import pytest

from src.controller import ControllerConfig
from src.hud import STATE_COLORS, draw_hud
from src.race import Race
from src.vehicle import SimOptions, SimVehicle


@pytest.fixture(scope="module")
def snapshot():
    race = Race(SimVehicle(SimOptions(track="oval")), ControllerConfig())
    for _ in range(30):
        snap = race.step()
    return snap


@pytest.mark.parametrize("state", sorted(STATE_COLORS))
@pytest.mark.parametrize("mode", ["sim", "real"])
def test_hud_draws_every_state(snapshot, state, mode):
    t = dict(snapshot.telemetry, mode=mode, armed=int(state != "e-stop"))
    if mode == "real":
        t.update(lap="", best_lap="", true_offset_cm="", speed_mps="")
    out = draw_hud(snapshot.frame.image, snapshot.lane, replace(snapshot.command, state=state), t)
    assert out.shape == snapshot.frame.image.shape
    assert not np.array_equal(out, snapshot.frame.image)


@pytest.mark.parametrize("detect", [True, False])
def test_manual_driving_uses_the_hud_and_shows_the_bytes(snapshot, detect):
    from src.drive_manual import manual_view
    lane = snapshot.lane if detect else None                     # None = --no-detect
    image = snapshot.frame.image
    a = manual_view(image, lane, snapshot.command, {"steer_byte": 0x6B, "throttle_byte": 0x80})
    b = manual_view(image, lane, snapshot.command, {"steer_byte": 0x80, "throttle_byte": 0x80})
    assert a.shape == image.shape and not np.array_equal(a, b)


def test_keyboard_simulator_uses_the_hud():
    from sim.run_sim import hud_view
    from sim.simulator import Simulator
    from src.lane_detector import LaneDetector
    sim = Simulator("oval")
    sim.reset()
    frame, _ = sim.step(50, 20, 1 / 30)
    out = hud_view(sim, frame, LaneDetector().detect(frame), 30.0, 5.0)
    assert out.shape == frame.shape and not np.array_equal(out, frame)


def test_hud_does_not_change_the_input_frame(snapshot):
    before = snapshot.frame.image.copy()
    draw_hud(snapshot.frame.image, snapshot.lane, snapshot.command, snapshot.telemetry)
    assert np.array_equal(before, snapshot.frame.image)


def test_out_of_range_and_missing_values(snapshot):
    t = {"speed": 250.0, "confidence": 7.0, "visible_m": -3.0, "delay_ms": "n/a", "violation": "off_track"}
    cmd = replace(snapshot.command, wheel=-40.0, speed=250.0)
    lane = replace(snapshot.lane, offset=9.0, found=True)
    draw_hud(snapshot.frame.image, lane, cmd, t)                 # must not raise


def _hud(snapshot, wheel=50.0, offset=0.0, **telemetry):
    t = dict(snapshot.telemetry, **telemetry)
    lane = replace(snapshot.lane, offset=offset, found=True)
    return draw_hud(snapshot.frame.image, lane, replace(snapshot.command, wheel=wheel), t)


def test_out_of_range_values_are_clamped(snapshot):
    """Issue #19: out-of-range values are drawn at the end of their scale, never outside it."""
    from src.hud import _Pen
    pen = _Pen(snapshot.frame.image)
    # confidence 7 is drawn exactly like the maximum, 1.0 (bar and value)
    assert np.array_equal(_hud(snapshot, confidence=7.0), _hud(snapshot, confidence=1.0))
    # the deviation diamond stops at 1.2 (row of the deviation scale)
    rows = slice(pen.p(70) - pen.p(7), pen.p(70) + pen.p(7))
    assert np.array_equal(_hud(snapshot, offset=9.0)[rows], _hud(snapshot, offset=1.2)[rows])
    # the wheel pointer stops at full lock (row of the pointer, under the scale)
    rows = slice(pen.p(44) + pen.p(2), pen.p(44) + pen.p(12))
    assert np.array_equal(_hud(snapshot, wheel=-40.0)[rows], _hud(snapshot, wheel=0.0)[rows])
    assert np.array_equal(_hud(snapshot, wheel=140.0)[rows], _hud(snapshot, wheel=100.0)[rows])
    # and an in-range change does move them
    assert not np.array_equal(_hud(snapshot, wheel=30.0)[rows], _hud(snapshot, wheel=0.0)[rows])


def test_lost_lane_without_detection(snapshot):
    lane = replace(snapshot.lane, found=False, middle_curve=[], dashes=[])
    draw_hud(snapshot.frame.image, lane, replace(snapshot.command, state="search"), snapshot.telemetry)


def test_hud_is_fast_enough(snapshot):
    """Issue #19: < 3 ms per frame at 848x480 (QA measured 1.5 ms median; a little slack for slow machines)."""
    import cv2
    big = cv2.resize(snapshot.frame.image, (848, 480))
    times = []
    draw_hud(big, snapshot.lane, snapshot.command, snapshot.telemetry)     # warm-up
    for _ in range(30):
        start = time.perf_counter()
        draw_hud(big, snapshot.lane, snapshot.command, snapshot.telemetry)
        times.append(time.perf_counter() - start)
    assert np.median(times) < 0.003


def test_classic_view_still_available():
    race = Race(SimVehicle(SimOptions(track="oval")), ControllerConfig(), hud="classic")
    assert race.step().overlay is not None


def test_track_arrow_and_own_path_when_the_line_is_lost():
    import numpy as np
    from src.controller import Command
    from src.hud import draw_hud
    from src.lane_detector import LaneResult
    frame = np.full((360, 640, 3), 128, np.uint8)
    t = {"mode": "real", "armed": 1, "speed": 22, "top_speed": 40}
    left = draw_hud(frame, LaneResult(), Command(wheel=20, speed=22, state="hold", track_side=-1.0), t)
    right = draw_hud(frame, LaneResult(), Command(wheel=80, speed=22, state="search", track_side=1.0), t)
    amber = lambda img, x0, x1: int(np.sum((img[180:240, x0:x1, 0] < 60) & (img[180:240, x0:x1, 1] > 150)
                                           & (img[180:240, x0:x1, 2] > 200)))
    assert amber(left, 100, 180) > 50 and amber(left, 460, 540) == 0      # arrow on the left only
    assert amber(right, 460, 540) > 50 and amber(right, 100, 180) == 0

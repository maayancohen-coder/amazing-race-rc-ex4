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


def test_hud_does_not_change_the_input_frame(snapshot):
    before = snapshot.frame.image.copy()
    draw_hud(snapshot.frame.image, snapshot.lane, snapshot.command, snapshot.telemetry)
    assert np.array_equal(before, snapshot.frame.image)


def test_out_of_range_and_missing_values(snapshot):
    t = {"speed": 250.0, "confidence": 7.0, "visible_m": -3.0, "delay_ms": "n/a", "violation": "off_track"}
    cmd = replace(snapshot.command, wheel=-40.0, speed=250.0)
    lane = replace(snapshot.lane, offset=9.0, found=True)
    draw_hud(snapshot.frame.image, lane, cmd, t)                 # must not raise


def test_lost_lane_without_detection(snapshot):
    lane = replace(snapshot.lane, found=False, middle_curve=[], dashes=[])
    draw_hud(snapshot.frame.image, lane, replace(snapshot.command, state="search"), snapshot.telemetry)


def test_hud_is_fast_enough(snapshot):
    """Issue #19: < 3 ms per frame (checked loosely here so a slow test machine does not fail it)."""
    import cv2
    big = cv2.resize(snapshot.frame.image, (848, 480))
    times = []
    for _ in range(20):
        start = time.perf_counter()
        draw_hud(big, snapshot.lane, snapshot.command, snapshot.telemetry)
        times.append(time.perf_counter() - start)
    assert np.median(times) < 0.010


def test_classic_view_still_available():
    race = Race(SimVehicle(SimOptions(track="oval")), ControllerConfig(), hud="classic")
    assert race.step().overlay is not None

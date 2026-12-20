"""Tests for the video delay: the measuring tool (src/measure_latency.py), the simulator's camera delay
and the controller's compensation. Run from the repository root:  python -m pytest"""

import random

import numpy as np
import pytest

from sim import Simulator
from sim.config import SimConfig
from src.controller import Controller, ControllerConfig
from src.lane_detector import LaneResult
from src.measure_latency import find_delays, other_stream


def flashing_screen_seen_by_camera(delay, fps=25.0, seconds=20.0, seed=1):
    """Flash times and the brightness the camera would report, with a known delay."""
    rng = random.Random(seed)
    flashes, t, level = [], 1.0, 0
    while t < seconds:
        level = 1 - level
        flashes.append((t, level))
        t += rng.uniform(0.6, 1.0)
    samples = []
    for k in range(int(seconds * fps)):
        t_frame = k / fps + rng.uniform(0, 0.01)                 # when the camera took the picture
        shown = [lv for ft, lv in flashes if ft <= t_frame]
        bright = (200 if shown and shown[-1] else 30) + rng.gauss(0, 5)
        samples.append((t_frame + delay, bright))                # it arrives `delay` later
    return flashes, samples


@pytest.mark.parametrize("delay", [0.08, 0.18, 0.35])
def test_finds_the_known_delay(delay):
    flashes, samples = flashing_screen_seen_by_camera(delay)
    found = find_delays(flashes, samples)
    assert len(found) >= 15
    # a frame is taken every 40 ms, so a change is seen up to one frame later
    assert delay <= np.median(found) <= delay + 0.045


def test_no_result_when_the_camera_does_not_see_the_screen():
    flashes, _ = flashing_screen_seen_by_camera(0.2)
    samples = [(k / 25, 100 + random.gauss(0, 3)) for k in range(500)]
    assert find_delays(flashes, samples) == []


def test_other_stream_of_the_camera():
    assert other_stream("rtsp://172.16.11.1/live/ch00_1") == "rtsp://172.16.11.1/live/ch00_0"
    assert other_stream("rtsp://172.16.11.1/live/ch00_0") == "rtsp://172.16.11.1/live/ch00_1"


def test_simulator_video_delay():
    """With a delay, the program gets the picture from that long ago."""
    cfg = SimConfig()
    cfg.camera.delay = 0.2
    sim, live = Simulator("oval", config=cfg), Simulator("oval")
    sim.reset()
    live_frames = [live.reset()[0]]
    for _ in range(12):                                          # 12 steps of 1/30 s = 0.4 s
        delayed, _ = sim.step(50, 60, 1 / 30)
        live_frames.append(live.step(50, 60, 1 / 30)[0])
    diff = [np.abs(delayed.astype(int) - f.astype(int)).mean() for f in live_frames]
    assert int(np.argmin(diff)) == 12 - 6                        # 0.2 s = 6 steps ago


def test_compensation_steers_earlier_when_the_line_moves():
    """The line keeps moving to the right: with a delay the controller turns more, because the line
    is already further right than the (old) picture shows."""
    def wheel(latency):
        ctl = Controller(ControllerConfig(mode="center", latency=latency))
        cmd = None
        for k in range(10):
            cmd = ctl.step(LaneResult(found=True, confidence=1.0, lookahead=0.02 * k, offset=0.01 * k), 1 / 30)
        return cmd.wheel
    assert wheel(0.2) > wheel(0.0) + 3


def test_compensation_brakes_earlier():
    """A curve ahead: with a delay the car is already closer to it, so the speed limit is lower."""
    lane = LaneResult(found=True, confidence=1.0, far=0.3, far_distance=0.6, dashes=[(0, 0)] * 5,
                      source="dashes")
    limits = []
    for latency in (0.0, 0.3):
        ctl = Controller(ControllerConfig(latency=latency))
        ctl._speed = 80.0
        limits.append(ctl._speed_limit(lane))
    assert limits[1] < limits[0]

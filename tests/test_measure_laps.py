"""Lap time of a real drive from its video (src/measure_laps.py)."""

from pathlib import Path

import numpy as np
import pytest

from src.measure_laps import find_laps, lap_time, measure

RESULTS = Path(__file__).resolve().parent.parent / "results"


def drive(lap_s, seconds, fps=10):
    """Signatures of a car that sees the same 'room' again every lap_s seconds."""
    room = np.random.default_rng(0).normal(size=(int(lap_s * fps), 200))
    room /= np.linalg.norm(room, axis=1, keepdims=True)
    n = int(seconds * fps)
    return [room[i % len(room)] for i in range(n)], [i / fps for i in range(n)]


def test_finds_the_first_lap_and_not_a_later_one():
    assert lap_time(find_laps(*drive(15, 60))) == pytest.approx(15, abs=0.2)


def test_no_lap_when_the_car_never_comes_back():
    assert lap_time(find_laps(*drive(40, 30))) is None


@pytest.mark.parametrize("name, lap", [("real_20261223_151339", 36), ("real_20261222_222937", 14)])
def test_real_drives(name, lap):
    folder = RESULTS / name
    if not any((folder / v).exists() for v in ("original.mp4", "original_360p.mp4")):
        pytest.skip("no video")
    assert measure(folder)["lap_s"] == pytest.approx(lap, abs=2.5)

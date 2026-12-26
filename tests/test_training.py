"""Tests for the training (src/train.py) and the benchmark on real videos (src/benchmark_video.py)."""

import csv
import random

import cv2
import pytest

from sim.config import SimConfig
from sim.simulator import Simulator
from src import benchmark_video, train


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory):
    """A small recording: 20 frames of the track, then 10 frames with the car standing still."""
    folder = tmp_path_factory.mktemp("results") / "real_test"
    folder.mkdir()
    config = SimConfig()
    config.camera.noise_seed = 0
    sim = Simulator("oval", style="white", config=config)
    frame, _ = sim.reset()
    h, w = frame.shape[:2]
    video = cv2.VideoWriter(str(folder / "original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    with open(folder / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "frame", "speed"])
        for i in range(30):
            video.write(frame)
            writer.writerow([i * 0.04, i, 30 if i < 20 else 0])
            frame, _ = sim.step(50, 20, 0.04)
    video.release()
    return folder


def test_video_benchmark_measures_only_the_driving_frames(run_folder):
    path, = benchmark_video.find_videos([run_folder])
    # a simulator video: the simulator's tracks still take the middle of two solid lines (the real profile does
    # not since #56 - on the real mat two solids without dashes are not a lane)
    row = benchmark_video.measure(path, settings={"middle_from_boundaries": True})
    assert row["video"] == "real_test"
    assert row["frames"] == 20
    assert row["usable_percent"] > 90
    assert row["jumps_per_min"] == 0


def test_unreadable_video_is_skipped(tmp_path):
    (tmp_path / "original.mp4").write_bytes(b"not a video")
    assert benchmark_video.measure(tmp_path / "original.mp4") is None


def test_mutation_stays_inside_the_allowed_range():
    rng = random.Random(1)
    for target, space in train.SPACE.items():
        child = train.current_settings(target)
        for _ in range(200):
            child = train.mutate(child, target, rng, 0.5)
            assert all(low <= child[name] <= high for name, (low, high) in space.items())
        if target == "detector":
            assert child["line_kernel"] % 2 == 1        # OpenCV needs an odd kernel


def test_evolution_finds_a_better_setting_and_is_repeatable():
    start = train.current_settings("controller")
    score = lambda group: [-abs(s["k_lookahead"] - 1.6) for s in group]
    first = train.evolve(start, "controller", score, generations=5, children=6, seed=3)
    assert first[1] > first[2]                          # better than the start
    assert first == train.evolve(start, "controller", score, generations=5, children=6, seed=3)


def test_evolution_keeps_the_start_when_nothing_is_better():
    start = train.current_settings("detector")
    score = lambda group: [1.0 if s == start else 0.0 for s in group]
    best, _, _ = train.evolve(start, "detector", score, generations=2, children=4, seed=0)
    assert best == start


def test_race_score_counts_progress_and_stops_at_a_violation():
    run = ("oval", "white", 0)
    good = train.drive_score((run, {}, {}, False, 2.0))
    assert 0.02 < good < 1
    # steering the wrong way leaves the track at once, so more time does not give more score
    bad = {"k_lookahead": -2.0, "k_offset": -2.0}
    assert train.drive_score((run, bad, {}, False, 6.0)) == train.drive_score((run, bad, {}, False, 8.0))


def test_training_and_validation_do_not_overlap():
    assert not set(train.TRAIN_RUNS) & set(train.VALID_RUNS)
    assert "chicane" not in {track for track, _, _ in train.TRAIN_RUNS}
    learn, check = train.split_videos(list("abcdefg"))
    assert not set(learn) & set(check) and len(check) == 2

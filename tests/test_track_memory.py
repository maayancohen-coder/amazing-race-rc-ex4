"""Tests for learning the track (Track memory)."""

import numpy as np

from src.track_memory import MemoryConfig, TrackMemory


def lap_profile(length_m=6.0, spacing=0.05):
    """A made-up closed track (turns about one full circle): straight, right curve, straight,
    left curve, gentle right."""
    n = int(length_m / spacing)
    s = np.arange(n) / n
    bend = np.zeros(n)
    bend[(s > 0.15) & (s < 0.30)] = 0.6
    bend[(s > 0.45) & (s < 0.55)] = -0.4
    bend[(s > 0.70) & (s < 0.90)] = 0.3
    return bend


def oval_profile(length_m=6.0, spacing=0.05):
    """Two identical halves (straight + 180 deg curve): half a lap also repeats itself."""
    n = int(length_m / spacing)
    s = np.arange(n) / n
    bend = np.zeros(n)
    for start in (0.25, 0.75):            # each curve: 0.9 m long, turns half a circle
        bend[(s > start - 0.075) & (s < start + 0.075)] = 0.6
    return bend * (np.pi / (0.9 * np.tan(np.radians(18)) / 0.06))


def test_symmetric_track_is_learned_as_a_full_lap_not_half():
    memory = TrackMemory("oval")
    assert abs(memory.turns(oval_profile())) > 0.9                # the made-up oval really is one circle
    drive(memory, oval_profile(), laps=2.2)
    assert memory.ready
    assert abs(memory.lap_length - 6.0) < 0.4                     # not 3.0 (half of it repeats too)


def drive(memory, profile, laps, speed=50.0, dt=1 / 30, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    step_m = speed / 100 * memory.cfg.speed_scale * dt
    pos = 0.0
    total = laps * len(profile) * memory.cfg.spacing
    learned_at = None
    while pos < total:
        i = int(pos / memory.cfg.spacing) % len(profile)
        memory.update(dt, speed, profile[i] + rng.normal(0, noise))
        if memory.learned_now and learned_at is None:
            learned_at = pos
        pos += step_m
    return learned_at


def test_learns_the_lap_length_after_about_one_lap():
    profile = lap_profile(6.0)
    memory = TrackMemory("test")
    learned_at = drive(memory, profile, laps=2.2)
    assert memory.ready
    assert abs(memory.lap_length - 6.0) < 0.4
    assert learned_at < 6.0 * 1.6                              # learned during the second lap at the latest


def test_still_learns_when_the_steering_calibration_is_wrong():
    # the car thinks its wheels turn half as much as they do: a lap looks like half a circle
    memory = TrackMemory("real", MemoryConfig(max_steer=12.0))
    assert abs(memory.turns(lap_profile())) < 0.85
    drive(memory, lap_profile(), laps=4.0)
    assert memory.ready and abs(memory.lap_length - 6.0) < 0.4


def test_upcoming_curve_is_known_before_it_comes():
    profile = lap_profile(6.0)
    memory = TrackMemory("test")
    drive(memory, profile, laps=2.5)
    # we are at 0.5 of a lap (in the sharp left curve region end); the next strong curve is the gentle right
    dist, bends = memory.upcoming(2.0)
    assert len(dist) == 40 and np.abs(bends).max() > 0.2


def test_save_load_and_find_position(tmp_path):
    profile = lap_profile(6.0)
    memory = TrackMemory("loop")
    drive(memory, profile, laps=2.2)
    memory.save(tmp_path)
    loaded = TrackMemory.load("loop", tmp_path)
    assert loaded is not None and not loaded.ready             # must first find where it is
    drive(loaded, profile, laps=0.8, seed=1)
    assert loaded.ready
    assert TrackMemory.load("missing", tmp_path) is None

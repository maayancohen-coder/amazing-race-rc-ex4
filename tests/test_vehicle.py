"""Tests for the Simulator / Real car switch (Issue #18): one race loop, two vehicles."""

import json
import time
from pathlib import Path

import pytest

from sim import Simulator
from src.drive import build_race, build_vehicle, parse_args
from src.race import TELEMETRY, Race, load_profile
from src.controller import ControllerConfig
from src.vehicle import PreflightError, RealCarVehicle, RealOptions, SimOptions, SimVehicle, Vehicle


class FakeLink:
    """Stands in for CarLink: serves simulator pictures as 'camera' frames and remembers the commands."""

    def __init__(self, frames=True):
        self.sim = Simulator("oval")
        self.frames = frames
        self.commands = []
        self.closed = False
        self.packets_sent = 0
        self.last_bytes = (0x80, 0x80)
        self.video_fps, self.video_gap_ms, self.frames_skipped = 25.0, 40.0, 0
        self._id = 0

    def read(self, timeout=2.0):
        if not self.frames:
            return None, None, None
        self._id += 1
        return self.sim.render(), time.monotonic(), self._id

    def drive(self, wheel, speed):
        self.commands.append((wheel, speed))
        self.packets_sent += 1
        self.last_bytes = (int(0x80 + (wheel - 50)), int(0x80 + speed / 2))

    def close(self):
        self.closed = True


def real_vehicle(link=None):
    return RealCarVehicle(RealOptions(latency_ms=150.0), link=link or FakeLink())


def test_both_vehicles_implement_the_interface():
    assert issubclass(SimVehicle, Vehicle) and issubclass(RealCarVehicle, Vehicle)
    assert SimVehicle.starts_armed and not RealCarVehicle.starts_armed


def test_profiles_give_the_real_car_safe_defaults():
    sim, real = load_profile("sim"), load_profile("real")
    assert real["top_speed"] < sim["top_speed"]
    # whether a vehicle starts driving on its own is fixed in the code, never in an editable file
    assert "starts_armed" not in real and "starts_armed" not in sim
    assert RealCarVehicle.starts_armed is False


def test_real_car_never_moves_before_start():
    link = FakeLink()
    race = Race(real_vehicle(link), ControllerConfig(max_speed=40, corner_speed=26))
    for _ in range(20):
        snap = race.step()
        assert snap.command.state == "e-stop"
    assert all(speed == 0 for _, speed in link.commands)

    race.arm()
    for _ in range(20):
        race.step()
    assert any(speed > 0 for _, speed in link.commands[-20:])


def test_pause_is_an_emergency_stop():
    link = FakeLink()
    race = Race(real_vehicle(link), ControllerConfig())
    race.arm()
    for _ in range(10):
        race.step()
    race.pause()
    assert link.commands[-1] == (50.0, 0.0)
    race.step()
    assert link.commands[-1][1] == 0


def test_no_video_stops_the_car():
    link = FakeLink(frames=False)
    race = Race(real_vehicle(link), ControllerConfig())
    race.arm()
    assert race.step() is None
    assert link.commands[-1] == (50.0, 0.0)


def test_real_car_waits_for_the_operator_after_a_video_loss():
    link = FakeLink()
    race = Race(real_vehicle(link), ControllerConfig(max_speed=40, corner_speed=26))
    race.arm()
    for _ in range(10):
        race.step()
    link.frames = False
    assert race.step() is None
    assert not race.armed
    link.frames = True                      # the video comes back
    before = len(link.commands)
    for _ in range(20):
        assert race.step().command.state == "e-stop"
    assert all(speed == 0 for _, speed in link.commands[before:])
    race.arm()
    for _ in range(20):
        race.step()
    assert any(speed > 0 for _, speed in link.commands[-20:])


def test_the_same_seed_replays_the_same_simulator_run():
    def run(seed):
        race = Race(SimVehicle(SimOptions(track="oval", seed=seed)), ControllerConfig())
        return [race.step().command.wheel for _ in range(30)]
    assert run(3) == run(3)


def test_preflight_blocks_the_real_car_without_video():
    with pytest.raises(PreflightError) as error:
        real_vehicle(FakeLink(frames=False)).check_ready()
    assert any(c.name == "video" and not c.ok for c in error.value.checks)


def test_preflight_passes_with_video():
    checks = real_vehicle().check_ready()
    assert all(c.ok for c in checks if c.critical)


def test_same_telemetry_schema_in_both_modes(tmp_path):
    for vehicle in (SimVehicle(SimOptions(track="oval")), real_vehicle()):
        race = Race(vehicle, ControllerConfig(), record=True, results_dir=tmp_path, results_prefix=vehicle.mode)
        race.arm()
        for _ in range(5):
            snap = race.step()
        assert snap.telemetry["mode"] == vehicle.mode
        race.close()
    runs = sorted(Path(tmp_path).iterdir())
    assert len(runs) == 2
    for run in runs:
        header = (run / "telemetry.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header == ["time", "frame", *TELEMETRY]
        mode = json.loads((run / "race.json").read_text(encoding="utf-8"))["mode"]
        assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["mode"] == mode
    assert (runs[1] / "violations.csv").exists() or (runs[0] / "violations.csv").exists()


def test_sim_vehicle_logs_the_frame_before_stepping():
    vehicle = SimVehicle(SimOptions(track="oval"))
    race = Race(vehicle, ControllerConfig())
    first = race.step()
    assert first.frame.index == 0                 # the simulator steps only when the next frame is read
    second = race.step()
    assert second.frame.index == 1


def test_command_line_rejects_simulator_options_for_the_real_car():
    with pytest.raises(SystemExit):
        parse_args(["--vehicle", "real", "--track", "oval"])


def test_command_line_defaults_come_from_the_profile():
    real = parse_args(["--vehicle", "real"])
    assert real.top_speed == load_profile("real")["top_speed"]
    assert real.compensate is False
    sim = parse_args(["--track", "oval", "--headless", "--car", "ideal"])
    assert sim.vehicle == "sim" and sim.compensate is True and sim.mode == "racing"


def test_full_simulator_race_from_the_command_line_options():
    args = parse_args(["--track", "oval", "--headless", "--seconds", "2", "--no-memory"])
    vehicle = build_vehicle(args)
    race = build_race(args, vehicle)
    while not race.finished:
        race.step()
    race.close()
    assert vehicle.state.time >= 2


def test_detector_and_controller_know_nothing_about_the_vehicle():
    for module in ("src/controller.py", "src/lane_detector.py"):
        text = (Path(__file__).resolve().parent.parent / module).read_text(encoding="utf-8")
        assert "vehicle" not in text.lower() and "SimVehicle" not in text


def test_real_race_ends_after_the_time_limit_and_pauses_do_not_count():
    """FR-24: the clock runs only while the car is driving."""
    link = FakeLink()
    clock = iter(range(10_000))
    link.read = lambda timeout=2.0: (link.sim.render(), next(clock) * 0.1, 1)     # 10 pictures per second
    race = Race(real_vehicle(link), ControllerConfig(max_speed=40, corner_speed=26))
    race.time_limit = 1.0
    for _ in range(30):
        race.step()                      # paused: the race has not started
    assert not race.finished and race.driven_s == 0
    race.arm()
    for _ in range(5):
        race.step()
    race.pause()
    for _ in range(30):
        race.step()
    assert not race.finished
    race.arm()
    for _ in range(6):
        race.step()
    assert race.finished


def test_no_time_limit_by_default_and_seconds_works_for_both_vehicles():
    assert not parse_args(["--vehicle", "real"]).seconds
    assert parse_args(["--vehicle", "real", "--seconds", "60"]).seconds == 60
    assert parse_args(["--track", "oval", "--seconds", "60"]).seconds == 60
    args = parse_args(["--vehicle", "real", "--seconds", "60"])
    race = build_race(args, real_vehicle())
    assert race.time_limit == 60

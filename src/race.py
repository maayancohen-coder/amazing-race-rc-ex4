"""The race loop shared by the simulator and the real car (Issue #18).

    vehicle.read() -> detector -> controller -> vehicle.drive() -> overlay / recorder / listeners

`Race` has no window and no keyboard: the command-line program (src/drive.py) and the web app both
drive it through the same methods (arm, pause, faster, slower, reset) and read the same telemetry.
"""

import json
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from src.controller import Controller
from src.driving_options import save_if_learned
from src.speed_meter import SpeedMeter
from src.lane_detector import LaneDetector
from src.hud import draw_hud
from src.overlay import draw_overlay
from src.recorder import RaceRecorder

PROFILES_FILE = Path(__file__).resolve().parent.parent / "config" / "profiles.json"

# One telemetry schema for both modes: values a mode does not have stay empty.
TELEMETRY = ["mode", "armed", "wheel", "speed", "state", "track_type", "source", "confidence", "offset",
             "lookahead", "heading", "far", "far_distance", "n_dashes", "target", "track_side", "wall_free", "open_side", "speed_limit", "visible_m",
             "horizon_s", "process_ms", "frame_age_ms", "delay_ms", "fps",
             # real car
             "steer_byte", "throttle_byte",
             # simulator ground truth
             "true_offset_cm", "lap", "lap_time", "best_lap", "departures", "collisions", "violation",
             "active_violations", "measured_speed", "speed_scale", "map_active", "map_fallbacks", "map_position_m", "tier", "vote", "wall_m"]


def load_profile(mode: str) -> dict:
    """Defaults for one mode from config/profiles.json (NFR-13)."""
    data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
    if mode not in data:
        raise ValueError(f"unknown mode '{mode}' (profiles: {', '.join(k for k in data if not k.startswith('_'))})")
    return data[mode]


@dataclass
class Snapshot:
    """Everything about one frame, for the screen, the recorder and the web app."""
    frame: object
    overlay: object
    lane: object
    command: object
    telemetry: dict
    info: list


class Race:
    """One race, the same for the simulator and the real car: read, detect, decide, drive, draw, record."""

    def __init__(self, vehicle, controller_cfg, memory=None, max_speed: float = 100.0, record: bool = False,
                 results_dir: str = "results", results_prefix: str = None, hud: str = "aviation", detector_cfg=None):
        """`vehicle` is a SimVehicle or a RealCarVehicle; `memory` the learned map or None."""
        self.vehicle = vehicle
        self.mode = vehicle.mode
        self.memory = memory
        self.detector = LaneDetector(detector_cfg)
        self.controller = Controller(controller_cfg, memory=memory)
        self.speed_meter = SpeedMeter() if self.controller.floor is not None else None
        self.max_speed = max_speed
        self.record = record
        self.results_dir = Path(results_dir)
        self.results_prefix = results_prefix or vehicle.mode
        self.hud = hud
        self.recorder = None
        self.frames_recorded = 0
        self.listeners = []          # callables(snapshot) - the web app subscribes here
        self.armed = vehicle.starts_armed
        self.time_limit = 0.0        # [s] of driving, 0 = no limit (FR-24: a race is 60 s)
        self.driven_s = 0.0          # time driven so far; pauses do not count
        self.fps = 0.0
        self._mean_gap = 0.0
        self._prev_time = None
        self._prev_loop = None
        self._t0 = None
        self.started_at = None

    # ------------------------------------------------------------------ operator commands
    def arm(self):
        """Start / continue driving."""
        if self.armed:
            return
        self.armed = True
        self.controller.reset()
        if self.memory is not None:
            self.memory.interrupted()            # the car may have been carried: its place on the map is not known
        # learn the track surface from NOW (the car is on the mat): while paused the real car is
        # carried around and the camera may see the floor (results/real_20261214_204137)
        self.detector.reset()

    def pause(self):
        """Emergency stop: the car stops at once and waits for arm()."""
        self.armed = False
        self.vehicle.stop()

    def change_speed(self, step: float):
        """Top speed +- step %, corner speed in proportion."""
        cfg = self.controller.cfg
        top = max(10.0, min(self.max_speed, cfg.max_speed + step))
        cfg.corner_speed = cfg.corner_speed * top / cfg.max_speed     # keep the same ratio
        cfg.max_speed = top

    def reset(self):
        """Back to the start of the race."""
        self.vehicle.reset()
        self.controller.reset()
        self._prev_time = None

    @property
    def finished(self):
        """Is the race over (laps or time)?"""
        return self.vehicle.finished() or bool(self.time_limit and self.driven_s >= self.time_limit)

    # ------------------------------------------------------------------ one frame
    def step(self) -> Snapshot:
        """One frame of the race; returns a Snapshot with the picture and the telemetry."""
        frame = self.vehicle.read()
        if frame is None:            # no video: stop and let the caller decide
            if self.vehicle.starts_armed:
                self.vehicle.stop()
            else:
                # the real car must not drive off on its own when the video comes back:
                # pause, so the operator has to press DRIVE / ENTER again
                self.pause()
            return None
        if self.vehicle.put_back():
            self.controller.reset()
            self.detector.reset()
        start = time.perf_counter()
        dt = 1.0 / self.vehicle.nominal_fps if self._prev_time is None else max(1e-3, frame.time - self._prev_time)
        if self.armed and self._prev_time is not None:
            self.driven_s += dt
        self._prev_time = frame.time

        lane = self.detector.detect(frame.image)
        measured = self.speed_meter.update(frame.image, dt) if self.speed_meter else None
        cmd = self.controller.step(lane, dt, measured[0] if measured else None)
        if not self.armed:
            cmd = replace(cmd, speed=0.0, state="e-stop")
            self.controller.standing()           # paused: the car does not move, so nothing may count as driven
        cmd = replace(cmd, speed=max(-self.max_speed, min(self.max_speed, cmd.speed)))
        self.vehicle.drive(cmd.wheel, cmd.speed, dt)
        process_ms = (time.perf_counter() - start) * 1000
        age_ms = (time.monotonic() - frame.received) * 1000 if frame.received is not None else process_ms
        timing = self.vehicle.timing(age_ms)
        if "delay_ms" in timing:
            self.controller.note_timing(timing["delay_ms"], timing.get("frame_age_ms", age_ms))   # map speed gates
        self.controller.cfg.latency = self.vehicle.compensation_s
        if self.armed:
            save_if_learned(self.memory)

        now = time.perf_counter()
        if self._prev_loop is not None:
            # the mean time between frames, not the mean of 1 / time: frames come in bursts and the old number was
            # up to 25 % too high (run 15:34: 26.1 shown, 22.7 real)
            gap = min(max(now - self._prev_loop, 1e-6), 1.0)
            self._mean_gap = gap if self._mean_gap == 0 else 0.9 * self._mean_gap + 0.1 * gap
            self.fps = 1.0 / self._mean_gap
        self._prev_loop = now

        telemetry = {"mode": self.mode, "armed": int(self.armed), "wheel": cmd.wheel, "speed": cmd.speed,
                     "state": cmd.state, "track_type": lane.track_type, "source": lane.source,
                     "confidence": lane.confidence, "offset": lane.offset, "lookahead": lane.lookahead,
                     "heading": lane.heading, "far": lane.far, "far_distance": lane.far_distance,
                     "n_dashes": len(lane.dashes), "target": cmd.target, "speed_limit": cmd.speed_limit,
                     "track_side": cmd.track_side, "wall_free": lane.wall_free, "open_side": lane.open_side, "visible_m": cmd.visible_m, "horizon_s": cmd.horizon_s, "process_ms": process_ms,
                     "fps": self.fps, "top_speed": self.controller.cfg.max_speed,
                     "corner_speed": self.controller.cfg.corner_speed, "driving_mode": self.controller.cfg.mode,
                     "memory": self.memory.status() if self.memory else "track memory off",
                     "measured_speed": measured[0] if measured else "",
                     "speed_scale": self.controller.floor.scale if self.controller.floor else 1.0,
                     "map_active": int(self.controller.map_active),
                     "map_fallbacks": self.controller.map_fallbacks,
                     "map_position_m": (round(self.memory.position * self.memory.cfg.spacing, 2)
                                        if self.memory is not None and self.memory.ready else ""),
                     "tier": self.controller.tiers.tier if self.controller.tiers else "",
                     "vote": self.controller.tiers.vote if self.controller.tiers else "",
                     "wall_m": (self.controller.tiers.wall if self.controller.tiers and
                                self.controller.tiers.wall is not None else ""),
                     "race_time": frame.time, "frame": frame.index,
                     **timing, **self.vehicle.telemetry()}
        info = self._info_lines(telemetry)
        overlay = self.draw(frame.image, lane, cmd, telemetry, info)
        snapshot = Snapshot(frame, overlay, lane, cmd, telemetry, info)

        if self.record and self.armed:
            self._record(frame, snapshot)
        for listener in list(self.listeners):
            try:
                listener(snapshot)
            except Exception as error:       # NFR-11: a broken listener (dashboard) never stops the car
                print(f"telemetry listener failed: {error}")
                self.listeners.remove(listener)
        return snapshot

    def draw(self, image, lane, cmd, telemetry, info):
        """hud = "aviation" (Issue #19, default) or "classic" (the text panel, for debugging)."""
        if self.hud == "classic":
            overlay = draw_overlay(image, lane, cmd, info, mode=self.controller.cfg.mode.capitalize())
        else:
            overlay = draw_hud(image, lane, cmd, telemetry)
        return self.vehicle.decorate(overlay)

    def _info_lines(self, t):
        """The lines of text under the picture."""
        status = ("DRIVING" if self.armed else "PAUSED - press ENTER to drive") + f"   [{self.mode.upper()}]"
        return [status, *self.vehicle.status_lines(),
                f"top {t['top_speed']:.0f}%  corner {t['corner_speed']:.0f}%   processing {t['process_ms']:4.1f} ms"
                f"   delay {t['delay_ms']:4.0f} ms",
                t["memory"]]

    # ------------------------------------------------------------------ recording
    def _record(self, frame, snapshot):
        """Give this frame to the recorder; the first frame creates the race's folder."""
        if self.recorder is None:
            h, w = frame.image.shape[:2]
            self.started_at = datetime.now()
            out = self.results_dir / f"{self.results_prefix}_{self.started_at:%Y%m%d_%H%M%S}"
            self.recorder = RaceRecorder(out, self.vehicle.nominal_fps, (w, h), telemetry_columns=TELEMETRY)
            self._t0 = frame.time
            print(f"Recording to {out}/")
        self.recorder.write(frame.time - self._t0, self.frames_recorded, frame.image, snapshot.overlay,
                            snapshot.command.wheel, snapshot.command.speed, snapshot.telemetry)
        self.frames_recorded += 1

    def close(self):
        """Stop the vehicle and finish the recording (always call it, also after an error)."""
        try:
            self.vehicle.stop()
        finally:
            if self.recorder is not None:
                out = self.recorder.dir
                info = {**self.vehicle.describe(), "started": self.started_at.isoformat(timespec="seconds"),
                        "driving_mode": self.controller.cfg.mode, "top_speed": self.controller.cfg.max_speed,
                        "corner_speed": self.controller.cfg.corner_speed, "frames": self.frames_recorded}
                (out / "race.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
                self.vehicle.save_extras(out)
                self.recorder.close()            # also writes events.csv + summary.json
                print(f"Recorded {self.frames_recorded} frames in {out}/")
                self.recorder = None

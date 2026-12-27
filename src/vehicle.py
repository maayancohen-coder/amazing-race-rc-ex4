"""One interface for the simulator and the real car (Issue #18).

The race loop (src/race.py) talks only to a `Vehicle`: it reads a frame, sends Wheel / Speed, and asks
for the values that only this kind of vehicle knows (simulator ground truth, the car's command bytes).
The detector and the controller never know which vehicle they drive (FR-30, NFR-12).

    Vehicle            the interface (Adapter pattern: each class adapts one "device" to it)
    SimVehicle         the simulator (sim/simulator.py)
    RealCarVehicle     the real FPV car over WiFi (src/car_link.py)

Adding another vehicle later (a second car model, a replayed video) = one more class, no change in
the race loop.
"""

import csv
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MODES = ("sim", "real")


@dataclass
class Frame:
    """One picture of the camera, with its time and number."""

    image: np.ndarray
    time: float                  # [s] since the vehicle started (simulator: simulated time)
    index: int
    received: float = None       # time.monotonic() when the frame arrived (real car only)


@dataclass
class Check:
    """One line of the preflight checklist."""
    name: str
    ok: bool
    detail: str = ""
    critical: bool = True        # a failed critical check blocks the start; a failed non-critical one only warns

    def __str__(self):
        """One line of the preflight list."""
        mark = "OK  " if self.ok else ("FAIL" if self.critical else "WARN")
        return f"[{mark}] {self.name}: {self.detail}"


class PreflightError(RuntimeError):
    """A critical preflight check failed: the car must not be driven."""

    def __init__(self, checks):
        """`checks` = all the checks, also the good ones."""
        self.checks = checks
        failed = [c for c in checks if c.critical and not c.ok]
        super().__init__("Preflight failed: " + "; ".join(f"{c.name} ({c.detail})" for c in failed))


class Vehicle(ABC):
    """What the race loop needs from any vehicle."""

    mode: str = ""               # "sim" or "real"
    nominal_fps: float = 25.0    # expected frame rate (used for the first dt and for recording)
    starts_armed: bool = False   # True: drives as soon as the race starts; False: waits for Start

    @abstractmethod
    def read(self) -> Frame:
        """The newest frame, or None if no frame arrived (the race loop then stops the car)."""

    @abstractmethod
    def drive(self, wheel: float, speed: float, dt: float):
        """Wheel 0..100 % (50 = straight), Speed -100..100 % (negative = reverse)."""

    @abstractmethod
    def stop(self):
        """Stop the vehicle now (emergency stop, end of the race)."""

    def close(self):
        """Stop and let go of the vehicle."""
        self.stop()

    @property
    def frame_seconds(self) -> float:
        """How long the current frame should stay on the screen (simulator in real time)."""
        return 1.0 / self.nominal_fps

    def reset(self):
        """Put the vehicle back at the start (simulator only)."""

    def put_back(self) -> bool:
        """True once after somebody put the car back on the road: the controller then starts fresh, as it does
        when the operator presses DRIVE again (realistic simulator only)."""
        return False

    def finished(self) -> bool:
        """True when the race should end by itself (laps / time limit)."""
        return False

    def preflight(self) -> list:
        """Checklist before driving; critical failures raise PreflightError in check_ready()."""
        return []

    def check_ready(self) -> list:
        """Run the preflight; raises PreflightError if a critical check failed."""
        checks = self.preflight()
        if any(c.critical and not c.ok for c in checks):
            raise PreflightError(checks)
        return checks

    # ---- delay: how old the picture is when the command is sent, and how much the controller compensates
    def timing(self, age_ms: float) -> dict:
        """The age of the frame and the whole delay [ms], for the telemetry."""
        return {"frame_age_ms": age_ms, "delay_ms": age_ms}

    @property
    def compensation_s(self) -> float:
        """How much delay the driver should steer ahead for [s]; 0 = none."""
        return 0.0

    # ---- values for the shared telemetry schema (src/race.py TELEMETRY) and the screen
    def telemetry(self) -> dict:
        """More telemetry columns that only this vehicle has."""
        return {}

    def status_lines(self) -> list:
        """Lines of text for the live view."""
        return []

    def decorate(self, overlay):
        """Draw vehicle-specific marks on the overlay (simulator: violation alerts)."""
        return overlay

    def side_panel(self, fps: float, height: int):
        """An extra panel next to the video (simulator: minimap + ground truth), or None."""
        return None

    def describe(self) -> dict:
        """What is saved in race.json about this vehicle (track, style, car address...)."""
        return {"mode": self.mode}

    def save_extras(self, out_dir):
        """Extra files for a recorded race (simulator: violations.csv)."""

    def summary_lines(self) -> list:
        """Lines of text for the end of the race."""
        return []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------------------- simulator
def write_violations(path, log):
    """One row per violation: when it happened, which rule, and details."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "frame", "violation", "detail"])
        for v in log:
            writer.writerow([f"{v.time:.3f}", v.frame, v.kind, v.detail])


@dataclass
class SimOptions:
    """The choices for a simulator race."""

    track: str = "oval"
    style: str = "white"
    obstacles: bool = False
    fps: float = 30.0
    latency_ms: float = 0.0      # simulated video delay, like the real WiFi camera
    compensate: bool = True      # the controller compensates for latency_ms
    laps: int = 0                # end after this many laps (0 = never)
    seconds: float = 0.0         # end after this much simulated time (0 = never)
    max_seconds: float = 600.0   # safety limit for runs without a window
    sound: bool = False
    seed: Optional[int] = None   # camera-noise seed: the same seed replays the same run
    car: str = "ideal"           # "real" = the measured real car (sim/real_car.py), "ideal" = the simple car.
                                 # src.drive and the web app use "real" by default
    rescue: bool = True          # real car: put it back on the road after it left it (False: the run just goes on)


class SimVehicle(Vehicle):
    """The simulator behind the same interface as the real car."""

    mode = "sim"
    starts_armed = True

    def __init__(self, options: SimOptions = None):
        """Build the simulator: the copy of the real car, or the ideal one."""
        from sim.config import SimConfig, real_car_config
        from sim.simulator import Simulator
        self.opt = options or SimOptions()
        self.real_like = self.opt.car == "real"
        if self.real_like:
            cfg = real_car_config(seed=self.opt.seed)
            if not self.opt.rescue:
                cfg.rescue_after = 0.0
            if self.opt.latency_ms:
                cfg.camera.delay = self.opt.latency_ms / 1000.0
        else:
            cfg = SimConfig()
            cfg.camera.delay = self.opt.latency_ms / 1000.0
            cfg.camera.noise_seed = self.opt.seed
        self.latency_ms = cfg.camera.delay * 1000.0
        self.sim = Simulator(self.opt.track, style=self.opt.style, obstacles=self.opt.obstacles, config=cfg)
        self.nominal_fps = 25.0 if self.real_like else self.opt.fps
        self._frame, self.state = self.sim.reset()
        self._rescues = 0
        self._pending = None         # the last command; the simulator steps when the next frame is read

    def read(self) -> Frame:
        """Move the simulator by the last command and return its new picture."""
        if self._pending is not None:
            wheel, speed, dt = self._pending
            self._pending = None
            self._frame, self.state = self.sim.step(wheel, speed, dt)
            if self.state.new_violations and self.opt.sound:
                from sim.violations import beep
                beep()
        return Frame(self._frame, self.state.time, self.state.frame)

    def _next_dt(self):
        """Time to the next frame [s]: uneven like the real WiFi, or fixed."""
        return self.sim.frame_interval() if self.real_like else 1.0 / self.opt.fps

    @property
    def frame_seconds(self):
        """The simulated time of this frame [s]."""
        return self._pending[2] if self._pending else self.sim.last_dt

    def drive(self, wheel, speed, dt):
        """Keep the command; it is driven at the next read()."""
        # stepping here would change the ground truth before the race loop logged this frame's values
        self._pending = (wheel, speed, self._next_dt())

    def stop(self):
        """Wheel straight, Speed 0."""
        self._pending = (50.0, 0.0, self._next_dt())

    def reset(self):
        """Back to the start line."""
        self._frame, self.state = self.sim.reset()
        self._pending, self._rescues = None, 0

    def put_back(self):
        """Was the car put back on the track since the last call?"""
        changed = self.state.rescues != self._rescues
        self._rescues = self.state.rescues
        return changed

    def finished(self):
        """All laps driven, or the time is over."""
        st, opt = self.state, self.opt
        return bool((opt.laps and st.lap >= opt.laps) or (opt.seconds and st.time >= opt.seconds)
                    or st.time > opt.max_seconds)

    def preflight(self):
        """The simulator is always ready; the list only shows what was chosen."""
        t = self.sim.track
        car = "like the real car (measured lens, motor, steering, delay)" if self.real_like else "ideal"
        return [Check("simulated car", True, car),
                Check("track", True, f"{t.name} ({self.opt.style}), {t.length:.2f} m"),
                Check("obstacles", True, f"{len(t.obstacles)} on the track")]

    def timing(self, age_ms):
        """The frame's age plus the simulated video delay."""
        return {"frame_age_ms": age_ms, "delay_ms": self.latency_ms + age_ms}

    @property
    def compensation_s(self):
        """The simulated delay, if compensation is on."""
        return self.latency_ms / 1000.0 if self.opt.compensate else 0.0

    def telemetry(self):
        """What only a simulator knows: the true place, speed and laps."""
        st = self.state
        steer, throttle = self.sim.car.real.last_bytes if self.real_like else ("", "")
        return {"steer_byte": steer, "throttle_byte": throttle, "true_offset_cm": st.offset * 100, "speed_mps": st.speed_mps, "lap": st.lap, "lap_time": st.lap_time,
                "best_lap": min(st.lap_times) if st.lap_times else "",
                "departures": st.departures, "collisions": st.collisions,
                "violation": "+".join(v.kind for v in st.new_violations),
                "active_violations": "+".join(sorted(self.sim.violations.active))}

    def status_lines(self):
        """Lap, lap time and speed."""
        st = self.state
        lines = [f"lap {st.lap}  lap time {st.lap_time:5.2f} s"]
        if self.real_like:
            lines.append(f"{st.speed_mps * 100:4.1f} cm/s   put back on the road {st.rescues} times")
        return lines

    def decorate(self, overlay):
        """Draw the violation alert on the overlay."""
        from sim.violations import draw_alert
        return draw_alert(overlay, self.sim.violations.recent(self.state.time), self.state.time)

    def side_panel(self, fps, height):
        """The simulator's panel with the map."""
        from sim.run_sim import telemetry_panel
        return telemetry_panel(self.sim, fps, height)

    def describe(self):
        """The choices of this race, for race.json."""
        return {"mode": self.mode, "track": self.opt.track, "style": self.opt.style,
                "obstacles": self.opt.obstacles, "simulated_latency_ms": self.latency_ms,
                "simulated_car": self.opt.car, "seed": self.opt.seed, "rescues": self.state.rescues}

    def save_extras(self, out_dir):
        """Write violations.csv."""
        write_violations(f"{out_dir}/violations.csv", self.sim.violations.log)

    def summary_lines(self):
        """Track, laps and violations."""
        st = self.state
        lines = [f"Track: {self.sim.track.name} ({self.sim.style}), length {self.sim.track.length:.2f} m",
                 f"Laps: {st.lap}  lap times: {[round(t, 2) for t in st.lap_times]}",
                 self.sim.violations.summary()]
        if self.real_like:
            lines.append(f"Put back on the road by hand: {st.rescues} times")
        lines += [f"  {v.time:7.2f} s  {v.label:15s} {v.detail}" for v in self.sim.violations.log]
        return lines


# ---------------------------------------------------------------------------------------- real car
@dataclass
class RealOptions:
    """The choices for a race of the real car."""

    link: object = None          # CarLinkConfig
    latency_ms: float = None     # camera delay; None = the last measurement (results/latency.json)
    compensate: bool = False     # compensate for the delay (experimental, Issue #10)
    speed_scale: float = None    # car speed at Speed 100 % [m/s]
    min_video_fps: float = 10.0  # preflight: slower video than this blocks the start
    extra: dict = field(default_factory=dict)


class RealCarVehicle(Vehicle):
    """The real car: video and commands over its WiFi. It starts paused."""

    mode = "real"
    nominal_fps = 25.0
    starts_armed = False             # the real car never moves before the operator presses Start

    def __init__(self, options: RealOptions = None, link=None):
        """`link` lets the tests pass a fake car; normally a CarLink is opened here (connects to the car)."""
        from src.car_link import CarLink, CarLinkConfig
        from src.measure_latency import saved_latency_ms
        self.opt = options or RealOptions()
        cfg = self.opt.link or CarLinkConfig()
        self.link_cfg = cfg
        self.link = link if link is not None else CarLink(cfg)
        camera_ms = self.opt.latency_ms if self.opt.latency_ms is not None else saved_latency_ms()
        self.latency_measured = camera_ms is not None
        self.camera_ms = camera_ms or 0.0
        self._program_ms = 10.0      # smoothed time from receiving a frame to sending its command
        self._t0 = None
        self._index = 0

    def read(self) -> Frame:
        """The newest picture, or None if the video stopped."""
        image, received, _frame_id = self.link.read()
        if image is None:
            return None
        if self._t0 is None:
            self._t0 = received
        frame = Frame(image, received - self._t0, self._index, received=received)
        self._index += 1
        return frame

    def drive(self, wheel, speed, dt):
        """Send the command to the car now."""
        self.link.drive(wheel, speed)

    def stop(self):
        """Wheel straight, Speed 0."""
        self.link.drive(50.0, 0.0)

    def close(self):
        """Stop the car and close the connection."""
        self.link.close()        # CarLink.close() stops the car (several packets) before closing

    def preflight(self):
        """Look at the video for 1.5 s: does it arrive, how fast, and is the delay measured?"""
        checks = []
        start = time.monotonic()
        frames = 0
        while time.monotonic() - start < 1.5:
            image, _received, _id = self.link.read(timeout=2.0)
            if image is None:
                break
            frames += 1
        elapsed = time.monotonic() - start
        checks.append(Check("video", frames > 0,
                            f"{frames} frames in {elapsed:.1f} s" if frames else
                            f"no video from {self.link_cfg.rtsp_url} - is the laptop on the car's WiFi?"))
        fps = frames / elapsed if elapsed else 0.0      # measured now, not the stream's (possibly stale) value
        checks.append(Check("video rate", fps >= self.opt.min_video_fps, f"{fps:.1f} FPS"))
        checks.append(Check("delay measured", self.latency_measured,
                            f"{self.camera_ms:.0f} ms" if self.latency_measured
                            else "never measured: python -m src.measure_latency", critical=False))
        checks.append(Check("commands", True, f"UDP to {self.link_cfg.ip}:{self.link_cfg.control_port}, "
                                              f"{self.link.packets_sent} packets sent"))
        self._t0 = None
        return checks

    def timing(self, age_ms):
        """The frame's age plus the measured camera delay."""
        self._program_ms = 0.9 * self._program_ms + 0.1 * age_ms
        return {"frame_age_ms": age_ms, "delay_ms": self.camera_ms + age_ms}

    @property
    def compensation_s(self):
        """The measured delay, if compensation is on and the delay is known."""
        if not (self.latency_measured and self.opt.compensate):
            return 0.0
        return (self.camera_ms + self._program_ms) / 1000.0

    def telemetry(self):
        """The two bytes that were really sent to the car."""
        steer, throttle = self.link.last_bytes
        return {"steer_byte": steer, "throttle_byte": throttle}

    def status_lines(self):
        """Video rate, longest gap, skipped frames and delay."""
        link = self.link
        lines = [f"video {link.video_fps:4.1f} FPS   longest gap {link.video_gap_ms:4.0f} ms   "
                 f"skipped {link.frames_skipped}"]
        if self.latency_measured:
            lines.append(f"camera delay {self.camera_ms:.0f} ms - "
                         + ("compensating" if self.compensation_s else "not compensating"))
        else:
            lines.append("camera delay not measured (python -m src.measure_latency)")
        return lines

    def describe(self):
        """The car's addresses and delay, for race.json."""
        return {"mode": self.mode, "car_ip": self.link_cfg.ip, "rtsp": self.link_cfg.rtsp_url,
                "camera_delay_ms": self.camera_ms if self.latency_measured else None,
                "compensate": self.opt.compensate}

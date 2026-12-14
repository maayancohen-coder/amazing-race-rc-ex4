"""Controller: turns what the camera sees into Wheel and Speed commands.

Wheel: 0% = full left, 50% = straight, 100% = full right.
Speed: 0..100% forward (negative = reverse, used only by the optional reverse recovery).

TWO SENSORS (both come from the lane detector):
  - NEAR sensor: where the middle line is right in front of the car and where it points
    (offset, lookahead) -> steering: "where am I going now".
  - FAR sensor: the farthest visible point of the middle line (far)
    -> "what is the next curve": its direction and how sharp it is -> braking and racing line.

SPEED: as fast as possible on straights (max_speed), braking BEFORE a curve that the far
sensor (or the track map) sees, and accelerating again on the way out. The faster the car,
the earlier it brakes.

RACING LINE (mode "racing"): before a curve the car moves to the OUTSIDE of the track,
cuts to the INSIDE in the middle of the curve and drifts back to the OUTSIDE on the exit -
a wide arc that allows a higher speed in the curve. It never leaves the drivable area.
Other modes: "center" (follow the middle line), "road" (stay right of the middle line).

TRACK MEMORY: after one lap the track is learned (src/track_memory.py); from then on the
car knows the next curves even before the camera sees them, and brakes / positions earlier.

LANE LOST: the car does NOT stop. It keeps turning toward the side where it last saw the
middle line, at a lower "search" speed, until it finds the line again. Only if it searched
for longer than give_up_seconds (real car: it left the mat) does it stop and wait.
(The older reverse recovery is still available with lost_strategy = "reverse".)
"""

from dataclasses import dataclass

import numpy as np

from src.lane_detector import LaneResult


@dataclass
class ControllerConfig:
    mode: str = "racing"             # "racing", "center" or "road"

    # steering (near sensor)
    k_lookahead: float = 1.1         # steering per unit of lookahead error
    k_offset: float = 0.5            # steering per unit of offset error
    k_derivative: float = 0.04       # damping

    # speed (both sensors)
    max_speed: float = 100.0         # on a straight [%] (simulator; drive_real uses lower defaults)
    corner_speed: float = 55.0       # in the sharpest curve [%] (60 slid off the serpentine once)
    curve_gain: float = 1.8          # how much a bend reduces speed
    brake_per_meter: float = 45.0    # how much faster than the corner speed the car may be, per meter before it [%]
    accel_per_second: float = 60.0   # how fast the speed may rise [%/s] (braking is immediate)
    map_gain: float = 1.2            # how much a bend in the track map (steering fraction) reduces speed
    far_gain: float = 5.0            # far sensor: how much a bend at the farthest point reduces speed. A U-turn
                                     # ahead moves the far point only 0.1-0.2, so it needs a stronger gain
    brake_lag: float = 0.3           # the car slows down only ~0.25 s after the command: start braking this
                                     # much earlier [m]
    max_jump: float = 0.35           # with a short view, a jump of the line larger than this is not trusted
    learning_speed: float = 75.0     # top speed while the track is still being learned (no map yet) [%]
    min_view_dashes: int = 3         # fewer dashes than this in view: the far sensor cannot see the next
                                     # curve (e.g. the line turns away in a U-turn) -> do not speed up
    min_confidence: float = 0.4      # below this the lane counts as lost

    # video delay compensation: the picture is `latency` seconds old when it arrives
    latency: float = 0.0             # measured video delay [s] (src/measure_latency.py); 0 = no compensation
    speed_scale: float = 1.2         # car speed at Speed = 100 % [m/s] (to turn the delay into a distance)

    # racing line
    outside: float = 0.4             # how far to the outside before/after a curve (fraction of half the track)
    inside: float = 0.3              # how far to the inside at the apex
    line_change_per_second: float = 2.0
    hairpin: float = 0.5             # curves sharper than this are driven in the center
    half_track: float = 0.35         # half the track width in the image at the lookahead row, if not measured

    # lane lost
    lost_strategy: str = "search"    # "search" (keep turning toward the line) or "reverse"
    search_speed: float = 30.0       # speed while searching [%]
    search_turn: float = 0.6         # how hard to turn toward the last seen side (0..1)
    keep_going_frames: int = 3       # first frames without a line: just continue as before
    give_up_seconds: float = 0.0     # stop after searching this long [s] (0 = never; the real car uses it so
                                     # it does not drive off across the room after leaving the mat)
    # reverse strategy only
    stop_after_seconds: float = 1.0
    neutral_pause: float = 0.3
    reverse_speed: float = 25.0
    reverse_max_seconds: float = 1.5


@dataclass
class Command:
    wheel: float = 50.0
    speed: float = 0.0
    state: str = "drive"             # "drive", "search", "stop", "reverse", "e-stop"
    target: float = 0.0              # racing line: where the car aims, -1 = left edge .. +1 = right edge
    speed_limit: float = 0.0         # the speed the planner allows right now [%]


class Controller:
    def __init__(self, cfg: ControllerConfig = None, memory=None):
        self.cfg = cfg or ControllerConfig()
        self.memory = memory
        self.reset()

    def reset(self):
        self.lost_frames = 0
        self.lost_time = 0.0
        self.emergency_stop = False
        self._prev_error = None
        self._d_smooth = 0.0         # smoothed change of the steering error [1/s]
        self._last = Command()
        self._speed = 0.0
        self._target = 0.0
        self._last_side = 0.0        # where the line was last seen: <0 left, >0 right
        self._wheel_at_loss = 50.0   # wheel when the line was lost (search starts from it)
        self._prev_look = None       # lookahead in the previous frame (to catch sudden jumps)
        self._held = 0               # frames in a row a jump was not trusted

    # ------------------------------------------------------------------ main
    def step(self, lane: LaneResult, dt: float) -> Command:
        cfg = self.cfg
        if self.emergency_stop:
            self._speed = 0.0
            self._last = Command(50.0, 0.0, "e-stop")
            return self._last

        seen = lane.found and lane.confidence >= cfg.min_confidence
        if self.memory is not None:
            # the map stores how hard the car was steering (= how much the track bends there);
            # it is smoother and more repeatable from lap to lap than the raw camera signal
            self.memory.update(dt, self._last.speed, (self._last.wheel - 50.0) / 50.0 if seen else None)
        if not seen:
            return self._lost(dt)

        short_view = lane.source == "dashes" and len(lane.dashes) < cfg.min_view_dashes
        if (short_view and self._last.state == "drive" and self._prev_look is not None
                and abs(lane.lookahead - self._prev_look) > cfg.max_jump and self._held < 6):
            # the line suddenly jumped to another place and only one or two dashes support it:
            # most likely a wrong dash (the far boundary in a U-turn). Keep turning as before
            # (for at most 6 frames: if it is still there, it is real).
            self._held += 1
            self._last = Command(self._last.wheel, min(self._speed, cfg.corner_speed), "drive",
                                 self._target, self._last.speed_limit)
            self._speed = self._last.speed
            return self._last
        self._prev_look, self._held = lane.lookahead, 0

        self.lost_frames, self.lost_time = 0, 0.0
        if abs(lane.lookahead) > 0.05:
            self._last_side = lane.lookahead

        # ---- racing line target (where the car should be across the track)
        target = self._racing_target(lane, dt)
        half = self._half_track(lane)
        # the middle line should appear at -target * half (if we want to be right of it, it is on our left)
        error = cfg.k_lookahead * (lane.lookahead + target * half) + cfg.k_offset * (lane.offset + target * half)
        d_error = 0.0 if self._prev_error is None else (error - self._prev_error) / max(dt, 1e-3)
        self._prev_error = error
        # DELAY: the picture shows where the line was `latency` seconds ago. Predict where it is NOW
        # by continuing its recent change for that long (smoothed, so one noisy frame does not jerk the wheel).
        self._d_smooth = 0.6 * self._d_smooth + 0.4 * d_error
        predicted = error + cfg.latency * self._d_smooth
        steer = float(np.clip(predicted + cfg.k_derivative * d_error, -1.0, 1.0))
        wheel = 50.0 + 50.0 * steer

        # ---- speed: the lowest of what the near sensor, the far sensor and the map allow
        limit = self._speed_limit(lane)
        limit *= 0.7 + 0.3 * lane.confidence
        if limit < self._speed:
            self._speed = limit                                   # brake now
        else:
            self._speed = min(limit, self._speed + cfg.accel_per_second * dt)
        self._last = Command(wheel, float(np.clip(self._speed, 0, 100)), "drive", target, limit)
        return self._last

    # ----------------------------------------------------------------- speed
    def _allowed(self, bend: float) -> float:
        """Speed allowed in a curve of this bend."""
        cfg = self.cfg
        sharp = min(1.0, cfg.curve_gain * abs(bend))
        return cfg.max_speed - (cfg.max_speed - cfg.corner_speed) * sharp

    def _speed_limit(self, lane: LaneResult) -> float:
        cfg = self.cfg
        # with a video delay the car is already further than the picture shows: brake earlier by that distance
        lag = cfg.brake_lag + self._speed / 100.0 * cfg.speed_scale * cfg.latency
        near = self._allowed(lane.heading)                           # the curve we are in
        far_bend = lane.far - lane.lookahead                         # the curve the far sensor sees
        far_meters = 0.3 + 1.2 * lane.far_distance                   # rough distance to that point
        sharp = min(1.0, cfg.far_gain * abs(far_bend))
        far = (cfg.max_speed - (cfg.max_speed - cfg.corner_speed) * sharp
               + cfg.brake_per_meter * max(0.0, far_meters - lag) * 0.3)
        limit = min(cfg.max_speed, near, far)
        if lane.source == "dashes" and len(lane.dashes) < cfg.min_view_dashes:
            # short view: one or two dashes look like a straight line even inside a U-turn
            limit = min(limit, cfg.corner_speed)
        if self.memory is not None and not self.memory.ready:
            limit = min(limit, cfg.learning_speed)                   # first lap: curves come unannounced
        if self.memory is not None and self.memory.ready:            # curves beyond what the camera sees
            dist, bends = self.memory.upcoming(2.5)
            if len(dist):
                sharp = np.minimum(1.0, cfg.map_gain * np.abs(bends))
                allowed = (cfg.max_speed - (cfg.max_speed - cfg.corner_speed) * sharp
                           + cfg.brake_per_meter * np.maximum(0.0, dist - lag))
                limit = min(limit, float(allowed.min()))
        return limit

    # ----------------------------------------------------------- racing line
    def _half_track(self, lane: LaneResult) -> float:
        return self.cfg.half_track

    def _racing_target(self, lane: LaneResult, dt: float) -> float:
        cfg = self.cfg
        if cfg.mode == "center":
            goal = 0.0
        elif cfg.mode == "road":
            goal = 0.5
        else:
            now = lane.heading                                       # >0 we are turning right now
            ahead = lane.far - lane.lookahead                        # >0 a right curve is coming
            if self.memory is not None and self.memory.ready:
                dist, bends = self.memory.upcoming(1.0)
                if len(bends):
                    strongest = bends[np.argmax(np.abs(bends))] * 0.5   # steering fraction -> image bend
                    if abs(strongest) > abs(ahead):
                        ahead = strongest
            if abs(now) > 0.12 and abs(ahead) > 0.12 and np.sign(now) != np.sign(ahead):
                goal = 0.0                                           # S-bend: curves back to back, stay central
            elif max(abs(now), abs(ahead)) > cfg.hairpin:
                goal = 0.0                                           # hairpin: too tight to gain anything, stay central
            elif abs(now) > 0.12:                                    # in the curve: inside (apex)
                goal = cfg.inside * np.sign(now)
            elif abs(ahead) > 0.12:                                  # curve coming: outside
                goal = -cfg.outside * np.sign(ahead)
            else:
                goal = 0.0
        step = cfg.line_change_per_second * dt
        self._target += float(np.clip(goal - self._target, -step, step))
        return self._target

    # --------------------------------------------------------------- lost
    def _lost(self, dt: float) -> Command:
        cfg = self.cfg
        self.lost_frames += 1
        self.lost_time += dt
        self._prev_error = None
        if self.lost_frames <= cfg.keep_going_frames:
            self._wheel_at_loss = self._last.wheel
            return self._last
        if cfg.lost_strategy == "reverse":
            stopped_for = self.lost_time - cfg.stop_after_seconds
            if 0 < stopped_for - cfg.neutral_pause <= cfg.reverse_max_seconds:
                self._last = Command(self._last.wheel, -cfg.reverse_speed, "reverse")
            elif stopped_for > 0:
                self._last = Command(self._last.wheel, 0.0, "stop")
            else:
                self._last = Command(self._last.wheel, min(self._last.speed, cfg.search_speed), "search")
            self._speed = max(self._last.speed, 0.0)
            return self._last
        # search: turn toward where the line was last seen, at search speed
        # (based on the wheel when the line was lost, not on the last search command,
        #  otherwise the turn grows every frame until the wheel is at full lock)
        at_loss = self._wheel_at_loss
        if cfg.give_up_seconds and self.lost_time > cfg.give_up_seconds:
            self._speed = 0.0                                    # searched long enough: stop and wait
            self._last = Command(50.0, 0.0, "stop")
            return self._last
        if self._last_side:
            side = np.sign(self._last_side)
        elif abs(at_loss - 50.0) > 2:
            side = np.sign(at_loss - 50.0)
        else:
            side = -1.0          # never saw the line: circle (to the left) until it comes into view
        wheel = 50.0 + 50.0 * float(np.clip(side * cfg.search_turn + (at_loss - 50.0) / 100.0, -1, 1))
        self._speed = min(self._speed, cfg.search_speed) if self._speed > 0 else cfg.search_speed
        self._last = Command(wheel, self._speed, "search")
        return self._last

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

from dataclasses import dataclass, replace

import numpy as np

from src.horizon import CameraGeometry, visible_distance
from src.lane_detector import LaneResult


@dataclass
class ControllerConfig:
    mode: str = "racing"             # "racing", "center" or "road"

    # steering (near sensor)
    k_lookahead: float = 1.1         # steering per unit of lookahead error
    k_offset: float = 0.5            # steering per unit of offset error
    k_derivative: float = 0.04       # damping
    derivative_min_dt: float = 1 / 30   # [s] the error's rate is taken over at least this (one simulator frame)
    derivative_max: float = 0.3      # the damping term may move the wheel at most this much (of full lock)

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
    # WEAK GUIDE (#34): a single dash gets confidence 0.38 and counts as lost, even when it moves smoothly to one
    # side frame after frame (real run 2026-12-22 00:34, 13.4-15.0 s: +0.31 -> +0.98 in 1.5 s while the car
    # searched full LEFT, then left the mat and stopped). When weak readings (confidence >= weak_confidence)
    # agree for weak_frames frames in a row (each step <= max_jump), the hold / search turns toward them
    # (k_lookahead x lookahead, at least the hold arc) and the time does not count toward give-up. 0 = off.
    weak_frames: int = 0
    weak_confidence: float = 0.3
    min_horizon: float = 0.0         # never drive faster than the visible track allows: at least this many
                                     # seconds of visible middle line ahead [s] (0 = off: in the simulator
                                     # it made the runs less stable - see docs/turns.md)
    understeer_speed: float = 0.75   # wheel at full lock and the line still escaping: corner speed x this

    # STEERING ON THE FLOOR (third turn of results/real_20261222_212314): the car corrected full LEFT just before a
    # right turn. The rules above steer by positions in the picture; near the car a small error looks huge there.
    # With floor_reach > 0 and a detector that measures on the floor (DetectorConfig.metric), the wheel comes from the
    # circle that leads to the point of the middle line this far away, for where the car is NOW (src/ground.py).
    floor_reach: float = 0.0         # [m]; 0 = off
    floor_memory: float = 0.15       # the line is lost: follow it as last seen for this distance [m]
    floor_memory_seconds: float = 0.8   # ... and at most this long (#43: run 22:29 held full left at 28 % for 2 s,
                                     # the distance is estimated from the motor model and came slowly)
    floor_top: float = 0.16          # (not used since #45: the speed comes from max_speed / corner_speed)
    floor_corner: float = 0.06       # slowest speed in a curve [m/s]. The throttle for it comes from the measured motor: a fixed
                                     # Speed % almost stops the car in tight curves
    # LAP 2+ SPEED FROM THE MAP (#59, off by default): with a learned, matched map, slow down BEFORE the curves the
    # map shows in the next map_ahead meters (|bend| <= map_straight -> Top %, >= map_curve -> Corner %, linear
    # between). Only while the map matches (correlation >= map_min_match), the loop runs >= low_fps frames/s, the
    # delay p95 <= map_max_delay_ms and no loss longer than 0.5 s in the last map_quiet_s seconds; otherwise the
    # lap 1 speed. Places where the line was lost > 0.3 s are remembered on the map (hazards) and count as curves.
    map_speed: bool = False
    map_ahead: float = 1.0           # [m]
    map_straight: float = 0.3
    map_curve: float = 0.6
    map_min_match: float = 0.8
    map_max_delay_ms: float = 240.0
    map_quiet_s: float = 3.0
    # THROTTLED PC (#59): below low_fps frames/s (smoothed) the speed is capped at Corner % - on 2026-12-24 the PC ran
    # at 9-10 frames/s and the car left the track. 0 = off.
    low_fps: float = 15.0
    floor_delay: float = 0.22        # age of the picture when the wheels react: video 0.19 + program and wheels [s]

    # video delay compensation: the picture is `latency` seconds old when it arrives
    latency: float = 0.0             # measured video delay [s] (src/measure_latency.py); 0 = no compensation
    speed_scale: float = 1.2         # car speed at Speed = 100 % [m/s] (to turn the delay into a distance)

    # racing line
    outside: float = 0.4             # how far to the outside before/after a curve (fraction of half the track)
    inside: float = 0.3              # how far to the inside at the apex
    line_change_per_second: float = 2.0
    hairpin: float = 0.5             # a curve sharper than this is "tight"
    wide_tight_curves: bool = False  # tight curves: use the WHOLE width (outside -> inside -> outside), because a car
                                     # that cannot steer sharply enough (the real car) cannot follow the middle line there
    tight_outside: float = 0.8       # how far to the outside before a tight curve (fraction of half the track)
    tight_inside: float = 0.6        # how far to the inside at the apex of a tight curve
    turn_in: float = 0.45            # tight curve: move from the outside to the inside only when the near sensor
                                     # bends this much (the curve has begun)
    half_track: float = 0.35         # half the track width in the image at the lookahead row, if not measured

    # lane lost
    lost_strategy: str = "search"    # "search" (keep turning toward the line) or "reverse"
    search_speed: float = 30.0       # speed while searching [%]
    search_turn: float = 0.6         # how hard to turn toward the last seen side (0..1)
    keep_going_frames: int = 3       # first frames without a line: just continue as before
    distrust_boundary_jumps: bool = False   # also hold a sudden jump found only from the boundaries (see step)
    trusted_confidence: float = 0.6  # a frame this confident is "trusted" ...
    trusted_seconds: float = 0.6     # ... and decides the search direction if it is at most this old
    hold_turning: float = 0.4        # lost while steering at least this much (0..1): it was a curve -> keep the same
                                     # arc at corner speed toward where the line was, then search (#30). On by
                                     # default since 2026-12-21: neutral in the simulator (seeded runs), and the
                                     # real car left the mat when it went straight after losing the line in curves
    hold_seconds: float = 1.5        # hold the turn at most this long, then search
    commit_turn: float = 9.0         # TURN COMMITMENT (#30): after a confident turn of at least this much (0..1) ...
                                     # (OFF by default = 9; the real car turns it on in config/profiles.json:
                                     # in the simulator at 55-100 % it blocked real corrections on pink tracks)
    commit_seconds: float = 2.0      # ... for this long a WEAK reading (fewer than 3 dashes or low confidence) that asks
                                     # for a hard turn the other way is not followed: keep the turn (real run
                                     # 2026-12-22 00:34: in the 2nd right U-turn one weak dash on the left turned
                                     # the wheel full LEFT and the search went left while the track was on the right)
    # CORRIDOR (#32): the solid lines are the limits of the track; the car must not drive over the one in front
    # of it. When the solid line (or the mat edge) straight ahead is closer than wall_guard (0..1 of the picture
    # height, 0 = off), turn toward the side where the corridor opens, at least wall_steer, more when closer
    # (real run 2026-12-22 01:29, frames 3099-3111: weak readings eased the turn and the car drove at the edge)
    wall_guard: float = 0.0
    wall_steer: float = 0.5
    wall_open: float = 0.3           # the corridor must open clearly to one side (|open_side| at least this)
    # where the track is (#30): remembered from trusted frames, used when the line is lost and to check the
    # near sensor against the far one
    side_memory: float = 0.85        # smoothing of the remembered track side per trusted frame (0..1)
    max_disagree: float = 0.5        # boundaries say "turn one way", the dashes in view say the other way, by more
                                     # than this: do not trust the boundaries (real run 2026-12-21 22:27, frames
                                     # 558, 746, 1002: the mat edge was read as a boundary)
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
    state: str = "drive"             # "drive", "hold" (curve, line lost), "search", "stop", "reverse", "e-stop"
    target: float = 0.0              # racing line: where the car aims, -1 = left edge .. +1 = right edge
    speed_limit: float = 0.0         # the speed the planner allows right now [%]
    visible_m: float = 0.0           # how far ahead the middle line is visible [m]
    horizon_s: float = 0.0           # ... in seconds at the current speed
    track_side: float = 0.0          # where the car believes the track is: <0 left, >0 right (also when lost)


class Controller:
    def __init__(self, cfg: ControllerConfig = None, memory=None, camera: CameraGeometry = None):
        self.cfg = cfg or ControllerConfig()
        self.memory = memory
        self.camera = camera or CameraGeometry()
        self.floor = None
        if self.cfg.floor_reach > 0:
            from src.ground import FloorSteering
            self.floor = FloorSteering(self.cfg.floor_reach, self.cfg.floor_delay)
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
        self._saturated = 0          # frames in a row at full lock with the line escaping
        self._visible = None         # smoothed visible distance [m]
        self._trusted_wheel = 50.0   # wheel in the last frame the line was seen with HIGH confidence
        self._trusted_side = 0.0     # ... and where the line was then
        self._trusted_time = 1e9     # seconds since that frame
        self._trusted_look = 0.0     # lookahead in that frame
        self._track_side = 0.0       # remembered side of the track: <0 left, >0 right
        self._commit_dir = 0.0       # turn commitment: direction of the last confident hard turn (-1 / +1)
        self._commit_time = 1e9      # seconds since that turn
        self._weak_run = 0           # weak readings in a row that agree (weak guide)
        self._memory_time = 0.0      # seconds the floor memory has been followed since the line was last seen
        self._memory_wheel0 = 50.0   # the wheel when the floor memory started
        self._clock = 0.0            # seconds since reset
        self._fps = 0.0              # smoothed loop rate
        self._delays = []            # last frames' delays [ms] (note_delay)
        self._last_long_loss = -1e9  # when the line was last lost for more than 0.5 s
        self.map_active = False      # (#63) the map speed was used for this frame
        self.map_fallbacks = 0       # times the map speed had to be given up (match / FPS / delay / loss)
        self._map_was_ok = False
        self._weak_look = 0.0        # lookahead of the last weak reading
        self._commit_wheel = 50.0    # ... and the wheel then
        if self.floor is not None:
            self.floor.reset()

    # ------------------------------------------------------------------ main
    def step(self, lane: LaneResult, dt: float, measured_speed: float = None) -> Command:
        """measured_speed: how fast the car drove in the last two pictures [m/s] (src/speed_meter.py), None = unknown."""
        if self.floor is not None:
            self.floor.moved(self._last.wheel, self._last.speed, dt)
            if measured_speed is not None:
                self.floor.measured(measured_speed, dt)
        self._clock += dt
        self._fps = 0.9 * self._fps + 0.1 / max(dt, 1e-3) if self._fps else 1.0 / max(dt, 1e-3)
        cmd = self._step(lane, dt)
        if cmd.state in ("drive", "hold", "search"):
            cmd = self._corridor_guard(cmd, lane)
            cmd = self._health_cap(cmd)
        if self.lost_time > 0.5:
            self._last_long_loss = self._clock
        self._mark_hazard()
        self._last = cmd
        return cmd

    def note_delay(self, delay_ms: float):
        """The race loop reports each frame's total delay (camera + frame age); the map speed needs its p95."""
        self._delays.append(float(delay_ms))
        del self._delays[:-100]

    def _delay_p95(self) -> float:
        return float(np.percentile(self._delays, 95)) if self._delays else 0.0

    def _health_cap(self, cmd: Command) -> Command:
        """A throttled PC (low frame rate): not faster than Corner %."""
        cfg = self.cfg
        if cfg.low_fps > 0 and self._fps and self._fps < cfg.low_fps and cmd.speed > cfg.corner_speed:
            self._speed = min(self._speed, cfg.corner_speed)
            return replace(cmd, speed=cfg.corner_speed)
        return cmd

    def _mark_hazard(self):
        m = self.memory
        if m is not None and m.ready and self.lost_time > 0.3:
            m.mark_hazard()

    def _map_ok(self) -> bool:
        cfg, m = self.cfg, self.memory
        return (cfg.map_speed and m is not None and m.ready and m.match >= cfg.map_min_match
                and (cfg.low_fps <= 0 or self._fps >= cfg.low_fps)
                and self._delay_p95() <= cfg.map_max_delay_ms
                and self._clock - self._last_long_loss > cfg.map_quiet_s)

    def _map_speed(self):
        """Speed % the map allows for the next map_ahead meters, or None (not allowed to use the map now)."""
        ok = self._map_ok()
        if self._map_was_ok and not ok:
            self.map_fallbacks += 1                  # (#63) back to the lap 1 speed
        self._map_was_ok = ok
        self.map_active = ok
        if not ok:
            return None
        cfg = self.cfg
        _, bends = self.memory.upcoming(cfg.map_ahead)
        if not len(bends):
            return None
        hardest = float(np.max(np.abs(bends)))
        if self.memory.hazard_ahead(cfg.map_ahead):
            hardest = max(hardest, cfg.map_curve)
        share = float(np.clip((hardest - cfg.map_straight) / (cfg.map_curve - cfg.map_straight), 0.0, 1.0))
        return cfg.max_speed + (min(cfg.corner_speed, cfg.max_speed) - cfg.max_speed) * share

    def _corridor_guard(self, cmd: Command, lane: LaneResult) -> Command:
        """Do not drive over the solid line in front of the car: turn to the open side early enough."""
        cfg = self.cfg
        free = getattr(lane, "wall_free", 1.0)
        side = float(np.sign(getattr(lane, "open_side", 0.0)))
        if cfg.wall_guard <= 0 or free >= cfg.wall_guard or abs(getattr(lane, "open_side", 0.0)) < cfg.wall_open:
            return cmd
        steer = (cmd.wheel - 50.0) / 50.0
        if abs(steer) >= 0.3 and np.sign(steer) != side:
            return cmd                            # the line says the other way: a wrong wall is likelier than a wrong line
        need = min(1.0, cfg.wall_steer + (cfg.wall_guard - free) / cfg.wall_guard)
        if steer * side >= need:
            return cmd
        self._speed = min(self._speed, cfg.corner_speed)        # a turn forced by the wall: not faster than a corner
        return replace(cmd, wheel=50.0 + 50.0 * side * need, speed=min(cmd.speed, cfg.corner_speed),
                       track_side=side)

    def _step(self, lane: LaneResult, dt: float) -> Command:
        cfg = self.cfg
        self._trusted_time += dt
        self._commit_time += dt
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
            self._note_weak(lane)
            # (#62) weak readings that agree with each other show where the line went: they beat the memory
            # (run 2026-12-26 16:23, 16.35-16.45 s: one dash at +0.9 for three frames, the memory steered on 78 and
            # straightened up, the car left the mat)
            if not self._weak_ready():
                remembered = self._from_memory(dt)
                if remembered is not None:
                    return remembered
            return self._weak_guide(self._lost(dt), dt)
        self._weak_run = 0
        self._memory_time = 0.0
        if self.floor is not None and not lane.path:
            # only the solid lines (or a single point) are seen: a guess of the middle. The line as it was a moment
            # ago is better (right after a U-turn the guess turned the wheel full the other way)
            remembered = self._from_memory(dt)
            if remembered is not None:
                return remembered

        short_view = lane.source == "dashes" and len(lane.dashes) < cfg.min_view_dashes
        # the line found only from the boundaries is not trusted when it jumps either: on the real mat the edge of
        # the mat (pink -> floor) was taken for a boundary, the line "jumped" from -0.4 to +1.0 and the car
        # turned full right in a LEFT curve (results/real_20261220_171941, frames 459 and 511)
        suspicious = short_view or (lane.source == "boundaries" and cfg.distrust_boundary_jumps)
        # the near sensor (from the boundaries) and the dash(es) in view point to different sides of the car
        disagree = (lane.source == "boundaries" and len(lane.dashes) > 0
                    and abs(lane.lookahead - lane.far) > cfg.max_disagree
                    and np.sign(lane.lookahead) != np.sign(lane.far))
        # ... or the boundaries alone send the car hard to the side opposite to where the track has been going
        # (only when the line was not seen in the frame before, or jumps: a steady reading is real)
        fresh = self._prev_look is None or self._last.state != "drive" or abs(lane.lookahead - self._prev_look) > cfg.max_jump
        disagree = disagree or (lane.source == "boundaries" and fresh and abs(self._track_side) > 0.1
                                and abs(lane.lookahead) > 0.6 and np.sign(lane.lookahead) != np.sign(self._track_side))
        jumped = self._prev_look is not None and abs(lane.lookahead - self._prev_look) > cfg.max_jump
        if (self._last.state in ("drive", "search", "hold") and self._held < 6
                and (disagree or (suspicious and jumped and self._last.state == "drive"))):
            # the line suddenly jumped to another place and only one or two dashes support it:
            # most likely a wrong dash (the far boundary in a U-turn). Keep turning as before
            # (for at most 6 frames: if it is still there, it is real).
            self._held += 1
            self._last = Command(self._last.wheel, min(self._speed, cfg.corner_speed), "drive",
                                 self._target, self._last.speed_limit, track_side=self._track_side)
            self._speed = self._last.speed
            return self._last
        if disagree and lane.dashes:
            # still disagreeing after the hold: follow the dash, a painted line, not the boundary guess
            lane = replace(lane, lookahead=lane.far, offset=0.5 * (lane.offset + lane.far))
        self._prev_look, self._held = lane.lookahead, 0
        # trusted frame: confident, and if found only from the boundaries, not a jump away from the last trusted
        # line (on the mat the edge of the mat was read as a boundary with confidence 0.7 - frame 512 above)
        if lane.confidence >= cfg.trusted_confidence and (
                lane.source == "dashes" or self._trusted_time > cfg.trusted_seconds
                or abs(lane.lookahead - self._trusted_look) <= cfg.max_jump):
            self._trusted_time = 0.0                 # (the wheel itself is stored below, after it is computed)
            self._trusted_look = lane.lookahead
            # remember on which side the track goes: the far point says it best, the near one is the backup
            side = lane.far if lane.far_distance > 0 else lane.lookahead
            self._track_side = cfg.side_memory * self._track_side + (1 - cfg.side_memory) * float(np.clip(side, -1, 1))

        self.lost_frames, self.lost_time = 0, 0.0
        if abs(lane.lookahead) > 0.05:
            self._last_side = lane.lookahead

        # ---- racing line target (where the car should be across the track)
        target = self._racing_target(lane, dt)
        half = self._half_track(lane)
        # the middle line should appear at -target * half (if we want to be right of it, it is on our left)
        error = cfg.k_lookahead * (lane.lookahead + target * half) + cfg.k_offset * (lane.offset + target * half)
        # (#38) frames reach the program in bursts (dt 0.016 .. 0.2 s on the real car): dividing by a tiny dt made
        # the damping term alone swing the wheel 100 -> 0 (run 22:19, 8.59 s; half of all > 50 jumps in runs
        # 01:29 / 21:23 / 21:37). The rate is taken over at least derivative_min_dt and its term is bounded.
        d_error = 0.0 if self._prev_error is None else (error - self._prev_error) / max(dt, cfg.derivative_min_dt)
        self._prev_error = error
        # DELAY: the picture shows where the line was `latency` seconds ago. Predict where it is NOW
        # by continuing its recent change for that long (smoothed, so one noisy frame does not jerk the wheel).
        self._d_smooth = 0.6 * self._d_smooth + 0.4 * d_error
        predicted = error + cfg.latency * self._d_smooth
        raw = predicted + float(np.clip(cfg.k_derivative * d_error, -cfg.derivative_max, cfg.derivative_max))
        if self.floor is not None and lane.path:
            wheel = self.floor.wheel(lane.path)
            if wheel is not None:
                raw = (wheel - 50.0) / 50.0
        steer = float(np.clip(raw, -1.0, 1.0))
        weak = len(lane.dashes) < 3 or lane.confidence < 0.8
        committed = self._commit_dir != 0 and self._commit_time <= cfg.commit_seconds
        if committed and weak and np.sign(steer) == -self._commit_dir and abs(steer) >= cfg.commit_turn:
            # a weak reading wants a hard turn the OTHER way in the middle of a committed turn: keep turning
            steer = self._commit_dir * max(abs((self._commit_wheel - 50.0) / 50.0), cfg.commit_turn)
            self._speed = min(self._speed, min(cfg.corner_speed, cfg.search_speed))
            self._last = Command(50.0 + 50.0 * steer, self._speed, "hold", target, self._last.speed_limit,
                                 track_side=float(self._commit_dir))
            return self._last
        if abs(steer) >= cfg.commit_turn and not weak:
            self._commit_dir, self._commit_time, self._commit_wheel = float(np.sign(steer)), 0.0, 50.0 + 50.0 * steer
        wheel = 50.0 + 50.0 * steer

        # ---- speed: the lowest of what the near sensor, the far sensor and the map allow
        limit = self._speed_limit(lane)
        limit *= 0.7 + 0.3 * lane.confidence

        # UNDERSTEER: full lock and the line keeps moving out to that side -> the car cannot turn sharply
        # enough at this speed (tires slip, or it started late because of the video delay): slow down more
        escaping = self._prev_look is not None and abs(lane.lookahead) > 0.5 and np.sign(lane.lookahead) == np.sign(raw)
        self._saturated = self._saturated + 1 if (abs(raw) >= 1.0 and escaping) else 0
        if self._saturated >= 2:
            limit = min(limit, cfg.corner_speed * cfg.understeer_speed)

        # HORIZON: not faster than what can be seen
        # (smoothed: one short reading must not jerk the speed; never below the corner speed, which is safe anyway)
        visible = visible_distance(lane, self.camera)
        self._visible = visible if self._visible is None else 0.7 * self._visible + 0.3 * visible
        if cfg.min_horizon > 0 and self._visible > 0:
            horizon_limit = self._visible / cfg.min_horizon / cfg.speed_scale * 100.0
            limit = min(limit, max(cfg.corner_speed, horizon_limit))
        if self.floor is not None and lane.path:
            limit = self._floor_speed()
        speed_mps = self._speed / 100.0 * cfg.speed_scale
        horizon = visible / speed_mps if speed_mps > 0.02 else 0.0
        if limit < self._speed:
            self._speed = limit                                   # brake now
        else:
            self._speed = min(limit, self._speed + cfg.accel_per_second * dt)
        self._last = Command(wheel, float(np.clip(self._speed, 0, 100)), "drive", target, limit, visible, horizon,
                             self._track_side)
        if self._trusted_time == 0.0:
            self._trusted_wheel, self._trusted_side = wheel, self._last_side
        return self._last

    def _floor_speed(self) -> float:
        """Speed % for this bend. The driver's own settings decide it (#45): Top % on a straight, Corner % at full
        lock, in between by how hard the bend is - so --top-speed / --corner-speed, the Up / Down keys and the web
        app's fields really change the speed. Before, floor_top (0.16 m/s = about 30 %) capped every straight, so
        any top above ~30 % did nothing. Never so little throttle that the scrubbing wheels stop the car in a tight
        curve (floor_corner [m/s] through the measured motor)."""
        from src.ground import speed_percent
        cfg = self.cfg
        hardest = 9.0                                    # full lock [1/m]
        share = min(abs(self.floor.bend), hardest) / hardest
        wanted = cfg.max_speed + (min(cfg.corner_speed, cfg.max_speed) - cfg.max_speed) * share
        moving = speed_percent(cfg.floor_corner / self.floor.scale, share * hardest, self.floor.link)
        planned = self._map_speed()
        if planned is not None:
            wanted = min(wanted, planned)            # lap 2+: slow down before the curves the map shows
        return max(wanted, moving)

    def _from_memory(self, dt: float):
        """The line is not seen, but it was a moment ago: keep following it as it was (state "hold")."""
        if self.floor is None:
            return None
        wheel = self.floor.wheel_from_memory(self.cfg.floor_memory)
        if self._memory_time == 0.0:
            self._memory_wheel0 = self._last.wheel       # the turn when the line was lost
        self._memory_time += dt
        if wheel is not None:
            # (#62) in a turn the memory may turn MORE, never less than when the line was lost: on 16:23 it went
            # 80 -> 66 in 2 s while the turn went on, and the car straightened up off the mat
            side = np.sign(self._memory_wheel0 - 50.0)
            if side and abs(self._memory_wheel0 - 50.0) >= 10.0 and (wheel - self._memory_wheel0) * side < 0:
                wheel = self._memory_wheel0
        if wheel is None or self._memory_time > self.cfg.floor_memory_seconds:
            return None                           # (#43) then the ordinary hold / search / give-up with their limits
        self.lost_frames, self.lost_time = 0, 0.0
        self._wheel_at_loss, self._last_side = wheel, (wheel - 50.0) / 50.0
        self._speed = min(self._floor_speed(), self._speed + self.cfg.accel_per_second * dt)
        self._last = Command(wheel, self._speed, "hold", self._target, track_side=float(np.sign(wheel - 50.0)))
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
            elif max(abs(now), abs(ahead)) > cfg.hairpin and not cfg.wide_tight_curves:
                goal = 0.0                                           # tight curve, driven on the middle line
            elif max(abs(now), abs(ahead)) > cfg.hairpin:
                # TIGHT curve, whole width: stay on the OUTSIDE until the curve is really here (late turn-in),
                # then cut to the INSIDE. That is the widest arc the track allows.
                direction = np.sign(now) if abs(now) >= abs(ahead) else np.sign(ahead)
                goal = cfg.tight_inside * direction if abs(now) > cfg.turn_in else -cfg.tight_outside * direction
            elif abs(now) > 0.12:                                    # in the curve: inside (apex)
                goal = cfg.inside * np.sign(now)
            elif abs(ahead) > 0.12:                                  # curve coming: outside
                goal = -cfg.outside * np.sign(ahead)
            else:
                goal = 0.0
        step = cfg.line_change_per_second * dt
        self._target += float(np.clip(goal - self._target, -step, step))
        return self._target

    # --------------------------------------------------------------- weak guide
    def _note_weak(self, lane: LaneResult):
        cfg = self.cfg
        weak = lane.found and lane.source == "dashes" and lane.confidence >= cfg.weak_confidence
        if not weak:
            self._weak_run = 0
            return
        steady = self._weak_run > 0 and abs(lane.lookahead - self._weak_look) <= cfg.max_jump
        self._weak_run = self._weak_run + 1 if steady else 1
        self._weak_look = lane.lookahead

    def _weak_ready(self) -> bool:
        cfg = self.cfg
        return cfg.weak_frames > 0 and self._weak_run >= cfg.weak_frames and abs(self._weak_look) >= 0.15

    def _weak_guide(self, cmd: Command, dt: float) -> Command:
        """Lost, but a weak reading has agreed with itself for a few frames: turn toward it."""
        cfg = self.cfg
        look = self._weak_look
        if (cfg.weak_frames <= 0 or self._weak_run < cfg.weak_frames or cmd.state not in ("hold", "search")
                or abs(look) < 0.15):
            return cmd
        side = float(np.sign(look))
        committed = self._commit_dir != 0 and self._commit_time <= cfg.commit_seconds + self.lost_time
        if committed and side != self._commit_dir:
            return cmd                            # a committed turn the other way wins (#30)
        held = (cmd.wheel - 50.0) / 50.0 * side   # how hard the hold / search already turns that way
        wheel = 50.0 + 50.0 * side * min(1.0, max(cfg.k_lookahead * abs(look), held))
        self.lost_time = max(0.0, self.lost_time - dt)      # the track is in view: do not give up
        self._last_side = look
        self._speed = min(self._speed, max(min(cfg.corner_speed, cfg.search_speed), 0.0))
        self._last = Command(wheel, self._speed, cmd.state if cmd.state == "hold" else "search", track_side=side)
        return self._last

    # --------------------------------------------------------------- lost
    def _lost(self, dt: float) -> Command:
        cfg = self.cfg
        self.lost_frames += 1
        self.lost_time += dt
        self._prev_error = None
        if self.lost_frames <= cfg.keep_going_frames:
            self._wheel_at_loss = self._last.wheel
            if self._trusted_time <= cfg.trusted_seconds and abs(self._trusted_wheel - self._last.wheel) > 50.0:
                # the last frames before the loss were weak and turned the wheel to the OTHER side than the last
                # confident frame: they were probably wrong. Search from the last confident frame.
                self._wheel_at_loss = self._trusted_wheel
                self._last_side = self._trusted_side
                self._last = Command(self._trusted_wheel, self._last.speed, self._last.state, self._last.target,
                                     self._last.speed_limit)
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
        at_loss = self._wheel_at_loss
        if self._commit_dir != 0 and self._commit_time <= cfg.commit_seconds + self.lost_time:
            # lost in (or right after) a committed turn: continue THAT turn, whatever weak readings said since
            self._last_side = self._commit_dir
            if np.sign(at_loss - 50.0) != self._commit_dir:
                at_loss = self._commit_wheel
        # HOLD THE CURVE: the line was lost in the middle of a turn (in a tight curve it leaves the picture on the
        # inside). Keep turning the same way, as hard as before or harder, without speeding up, until it comes back.
        turning = (at_loss - 50.0) / 50.0
        if abs(turning) >= cfg.hold_turning and self.lost_time <= cfg.hold_seconds:
            side = np.sign(turning)
            if self._last_side and np.sign(self._last_side) != side and abs(self._last_side) > 0.3:
                side = np.sign(self._last_side)              # the line was last seen on the other side: go there
            # same arc as when the line was lost; a little sharper if the line was escaping to that side
            # (the car was not turning enough)
            strength = abs(turning) * (1.15 if abs(self._last_side) > 0.6 else 1.0)
            wheel = 50.0 + 50.0 * side * min(1.0, strength)
            self._speed = min(self._speed, max(min(cfg.corner_speed, cfg.search_speed), 0.0))   # blind: not faster
            self._last = Command(wheel, self._speed, "hold", track_side=float(side))
            return self._last
        # search: turn toward where the line was last seen, at search speed
        # (based on the wheel when the line was lost, not on the last search command,
        #  otherwise the turn grows every frame until the wheel is at full lock)
        if cfg.give_up_seconds and self.lost_time > cfg.give_up_seconds and not (cfg.weak_frames and self._weak_run):
            # (#34) not while a weak dash is in view: run 01:29 stopped at 137.3 s with a dash at +0.33..+0.44 in
            # view (it had come back 0.2 s before, too short for the weak guide)
            self._speed = 0.0                                    # searched long enough: stop and wait
            self._last = Command(50.0, 0.0, "stop", track_side=self._track_side)
            return self._last
        if self._last_side:
            side = np.sign(self._last_side)
        elif abs(at_loss - 50.0) > 2:
            side = np.sign(at_loss - 50.0)
        else:
            side = -1.0          # never saw the line: circle (to the left) until it comes into view
        turn = side * cfg.search_turn
        if np.sign(at_loss - 50.0) == side:
            turn += (at_loss - 50.0) / 100.0             # lost while turning that way: turn a bit more
        wheel = 50.0 + 50.0 * float(np.clip(turn, -1, 1))
        search_speed = cfg.search_speed
        if abs(at_loss - 50.0) > 20.0:
            # lost IN A CURVE: keep turning (above) but do not speed up to the search speed if the corner speed
            # is lower (the real car: search 30 %, corners 26 % - it accelerated out of the curve)
            search_speed = min(search_speed, cfg.corner_speed)
        self._speed = min(self._speed, search_speed) if self._speed > 0 else search_speed
        self._last = Command(wheel, self._speed, "search", track_side=float(side))
        return self._last

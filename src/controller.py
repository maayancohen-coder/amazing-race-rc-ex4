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

STEERING BY TIERS (`tiers`, on for the real car): what is seen decides how hard to steer - three dashes or more, two,
one, or only a solid line ahead (src/tiers.py). This is the version of the final run (4 laps in 40.7 s). It replaces
several older rules below (turn lock, corridor guard, re-entry), which still work when `tiers` is off.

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
    """Every setting of the driver. The real car's values are in config/profiles.json ("real" -> "controller")."""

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
    floor_top: float = 0.16          # speed on a straight [m/s] ...
    floor_corner: float = 0.06       # ... and at full lock. The throttle for it comes from the measured motor: a fixed
                                     # Speed % almost stops the car in tight curves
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
    # TURN ENTRY (#65): steady far dashes show a hard turn (|lookahead| > turn_lock) to the same side for
    # turn_lock_frames frames in a row -> a weak reading (fewer than 3 dashes or low confidence) may not turn the
    # wheel LESS toward that side. Released when steady dashes show the turn ended (|lookahead| < turn_lock_end) or
    # went the other way, or after turn_lock_seconds. 0 = off; the real car turns it on in config/profiles.json
    # (run 2026-12-26 21:59, frames 308-324: one near dash took the wheel 79 -> 58 in a right curve, the car
    # reached the outer solid line late and left the mat)
    turn_lock: float = 0.0
    turn_lock_frames: int = 2
    turn_lock_end: float = 0.3
    turn_lock_seconds: float = 1.5
    # SLOW VIDEO (#65): a gap between two frames longer than slow_frame_gap [s] means the car drove blind for that
    # long (run 2026-12-26 21:59, frames 342-355: gaps of 0.15-0.48 s with 8-22 ms processing, i.e. the video
    # stream, not the computer). Not faster than the corner speed until slow_frame_recover normal frames in a row.
    # 0 = off; on in the real profile
    slow_frame_gap: float = 0.0
    # BATTERY (run 2026-12-27 17:33 / 17:35): Top and Corner are throttle, not speed. The same 30 % drove 0.15 m/s with
    # a full battery and stood still in the curves with an empty one; a lap took 13 s or 40 s. With battery_max > 0
    # Top and Corner mean the speed they give with a normal battery (motor curve), the throttle is raised or lowered
    # by the speed measured in the picture, up to battery_max [%]. 0 = off; on in the real profile
    battery_max: float = 0.0
    slow_frame_recover: int = 3
    # STALL GUARD (#65): the car is told to move, the wheel is turned hard, but the camera shows it standing
    # still (median measured speed under stall_speed [m/s] for stall_seconds) -> add throttle, stall_ramp %/s,
    # at most stall_boost % above the normal speed; back to normal as soon as it moves. Runs 2026-12-26 16:59 and
    # 22:54: full lock to the right side, 29-36 %, the car stood 4-8 s (weak battery + tyre scrub at full lock).
    # 0 = off; on in the real profile. Needs measured_speed (the floor model's speed meter).
    stall_speed: float = 0.0
    stall_seconds: float = 0.6
    stall_wheel: float = 0.5         # only when |steer| is at least this (0..1)
    stall_boost: float = 8.0
    stall_ramp: float = 10.0
    # MAP SPEED (#67): from the second lap on (track memory learned and localized) the car may drive faster than
    # floor_top on what the map shows straight - up to map_top [m/s], at most map_extra % above the Top Speed - and
    # it slows down BEFORE a curve the map knows, map_ahead [m] ahead (map_brake [m/s] per meter before it). Not
    # while the video is late, and not for map_quiet [s] after the line was lost for more than 0.5 s. Off by
    # default; on in the real profile. The Top Speed keys still move the cap.
    map_speed: bool = False
    # CLEAN LEARNING (#67): while the first lap is learned, a pause (dt > 1 s), searching, or the line lost for more
    # than learn_lost [s] starts the learning again - such stretches are not the track. Run 2026-12-27 12:29: two
    # exits and two pauses in the profile, no lap closed in 104 s; with this the clean part closes a 7.8 m lap at
    # 81.8 s. 0 = off; on in the real profile
    learn_lost: float = 0.0
    # the lap profile measures distance with the floor model's speed (motor curve x the scale learned from the
    # measured speed) instead of the Speed % sent: in a curve the car is slower than its Speed % says, so the
    # profile of each lap came out stretched differently (run 13:05: lap correlation 0.22, never learned)
    learn_floor_odometry: bool = False
    learn_dashes_only: bool = False  # only steady dash frames go into the lap profile (others: no bend sample)
    # FULL LOCK (user, 2026-12-27 14:21): steady dashes show a curve (|lookahead| >= full_lock_look) -> the wheel goes
    # to full lock toward it at once. 0 = off
    full_lock_look: float = 0.0
    # LOCK RELEASE (run 14:44, 49.0-49.3 s: single dashes at +0.18 / -0.36 / -0.58 while the lock kept the wheel at
    # 100, the car crossed the INNER solid line): this many readings in a row with the line straight ahead or on the
    # other side (lookahead toward the turn <= lock_other_look) end the lock and the committed turn, also when only
    # one or two dashes are seen. 0 = off
    lock_other_frames: int = 0
    lock_other_look: float = 0.2
    # CURVE BRAKE (run 14:44, 8.1 / 23.3 / 45.0 s: full lock at 34-40 %, over the OUTER solid line): not faster than
    # the corner speed (a) when steady dashes first show a curve (|lookahead| or |far| >= curve_brake_look) until the
    # wheel has been turned in for turn_speedup_after, (b) at hard wheel (|steer| >= 0.8) with a solid line close
    # ahead (wall_free < wall_guard) or the line lost. The floor model only looks at the path's bend, and the
    # corridor guard's own speed cap is skipped when the wheel is already at full lock. 0 = off
    curve_brake_look: float = 0.0
    # MOVING SPEED (run 15:34, 51-55 s: the operator lowered the Top Speed to 30 %, the corner speed fell with it to
    # 22 %, and at full lock the car stood almost still for 4 s): the corner caps (curve brake, corridor guard, slow
    # video) never go below the throttle that drives this wheel angle at corner_min_mps [m/s]. 0 = off
    corner_min_mps: float = 0.0
    # TIERED STEERING (src/tiers.py): one mechanism decides the wheel, instead of the line + full lock + turn lock +
    # corridor guard + re-entry limits. Needs the floor steering. False = off
    tiers: bool = False
    # map speed safety gates (exp/stay-on-track-fast): no map speed unless the video is good - fps >= map_min_fps,
    # frame age <= map_max_age_ms, delay p95 (last 100 frames) <= map_max_delay_ms - and the map matches what the
    # car drives (correlation >= map_min_match); never near a hazard (a place where the line was lost > 0.3 s)
    map_min_fps: float = 20.0
    map_max_age_ms: float = 35.0
    map_max_delay_ms: float = 240.0
    map_min_match: float = 0.8
    hazard_lost: float = 0.3
    # RE-ENTRY: for reentry_frames frames after the state changes between drive / hold / search the wheel moves at
    # most reentry_max_step per frame (run 12:29, 15.38 s: hold 49 -> search 19 in one frame). 0 = off
    reentry_max_step: float = 0.0
    reentry_frames: int = 3
    # HOLD / SEARCH ramp-down: hold_slow [%/s] down to hold_min_speed [%] (the stall guard still adds throttle when
    # the car stands). 0 = off
    hold_slow: float = 0.0
    hold_min_speed: float = 23.0
    # the corridor guard turns at most guard_max_step per frame (run 13:25: all 9 wheel jumps > 50 - e.g. 0 -> 76,
    # 100 -> 35 - were the guard flipping sides while the line was lost; without it 0 jumps). 0 = no limit
    guard_max_step: float = 0.0
    # TURN SPEED-UP (user, run 2026-12-27 13:05): once the wheel has been turned into the curve (|steer| >= 0.5,
    # same side) for turn_speedup_after [s], the curve slows the car only (1 - turn_speedup) as much: the braking
    # belongs before the curve, inside it the car may drive on. 0 = off
    turn_speedup: float = 0.0
    turn_speedup_after: float = 0.3
    map_top: float = 0.24
    map_extra: float = 6.0           # 28 + 6 = 34 % first; step up once verified on the mat
    map_ahead: float = 1.2
    map_brake: float = 0.3
    map_quiet: float = 2.0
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
    """What the car gets for one frame: Wheel %, Speed % and why (`state`)."""

    wheel: float = 50.0
    speed: float = 0.0
    state: str = "drive"             # "drive", "hold" (curve, line lost), "search", "stop", "reverse", "e-stop"
    target: float = 0.0              # racing line: where the car aims, -1 = left edge .. +1 = right edge
    speed_limit: float = 0.0         # the speed the planner allows right now [%]
    visible_m: float = 0.0           # how far ahead the middle line is visible [m]
    horizon_s: float = 0.0           # ... in seconds at the current speed
    track_side: float = 0.0          # where the car believes the track is: <0 left, >0 right (also when lost)


class Controller:
    """The driver: what the camera sees (LaneResult) in, Wheel and Speed out, once per frame."""

    def __init__(self, cfg: ControllerConfig = None, memory=None, camera: CameraGeometry = None):
        """`memory` = the learned map of the track (TrackMemory) or None."""
        self.cfg = cfg or ControllerConfig()
        self.memory = memory
        self.camera = camera or CameraGeometry()
        self.floor = None
        if self.cfg.floor_reach > 0:
            from src.ground import FloorSteering
            self.floor = FloorSteering(self.cfg.floor_reach, self.cfg.floor_delay)
        self.reset()

    def reset(self):
        """Forget the drive until now (new race, or the car was put back on the track)."""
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
        self._weak_look = 0.0        # lookahead of the last weak reading
        self._commit_wheel = 50.0    # ... and the wheel then
        self._far_run = 0            # turn entry: steady frames in a row with a hard turn to one side
        self._far_dir = 0.0
        self._lock_dir = 0.0         # locked turn direction (-1 / +1), 0 = no lock
        self._lock_steer = 0.0       # the least the wheel turns toward it (0..1)
        self._lock_time = 0.0
        self._other_run = 0          # lock release: frames in a row with the line on the other side
        self._slow_left = 0          # slow video: normal frames still needed before full speed again
        self._stall_seen = []        # stall guard: (age [s], measured speed) of the last stall_seconds
        self._boost = 0.0            # extra throttle now [%]
        self._stall_time = 0.0       # seconds the car has been standing while told to move
        self._clock = 0.0            # map speed: seconds since the start
        self._lost_for = 0.0         # ... how long the line is lost now
        self._long_loss_at = -1e9    # ... when it was last lost for more than 0.5 s
        self.map_active = False      # ... the map raised or planned the speed in this step (telemetry)
        self.map_fallbacks = 0       # ... how often the map was active and a gate turned it off (telemetry)
        self._map_was_ok = False
        self._fps = 0.0              # frames per second (smoothed)
        self._mean_dt = 0.0          # [s] between frames (smoothed)
        self._frame_age = 0.0        # [ms] from the race loop (note_timing)
        self._delays = []            # [ms] the last 100 delays
        self._reentry_left = 0
        self._hold_t = 0.0
        self._hazard_marked = False
        self._turn_t, self._turn_side = 0.0, 0.0   # turn speed-up: how long the wheel is turned into the curve
        if self.floor is not None:
            self.floor.reset()
        self.tiers = None
        if self.cfg.tiers and self.floor is not None:
            from src.tiers import Tiers
            self.tiers = Tiers()

    # ------------------------------------------------------------------ main
    def step(self, lane: LaneResult, dt: float, measured_speed: float = None) -> Command:
        """measured_speed: how fast the car drove in the last two pictures [m/s] (src/speed_meter.py), None = unknown."""
        if self.floor is not None:
            self.floor.moved(self._last.wheel, self._last.speed, dt)
            if measured_speed is not None:
                self.floor.measured(measured_speed, dt)
        self._lock_time += dt                    # turn entry lock (#65): also counts while the line is lost
        self._clock += dt
        if dt > 0:                               # (the mean of dt, not of 1 / dt: frames come in bursts, #36)
            self._mean_dt = dt if self._mean_dt == 0 else 0.9 * self._mean_dt + 0.1 * min(dt, 1.0)
            self._fps = 1.0 / self._mean_dt
        self._lost_for = 0.0 if (lane.found and lane.confidence >= self.cfg.min_confidence) else self._lost_for + dt
        if self._lost_for > 0.5:
            self._long_loss_at = self._clock
        mem = self.memory
        if self._lost_for > self.cfg.hazard_lost and mem is not None and mem.ready and not self._hazard_marked:
            mem.mark_hazard()                    # lost here: slower here on the next laps
            self._hazard_marked = True
        elif self._lost_for == 0.0:
            self._hazard_marked = False
        self.map_active = False
        self._out = self._last                   # what the car got last step (_step may overwrite _last)
        side = float(np.sign(self._out.wheel - 50.0)) if abs(self._out.wheel - 50.0) >= 25.0 else 0.0
        self._turn_t = self._turn_t + dt if side and side == self._turn_side else 0.0
        self._turn_side = side
        if self.tiers is not None:
            cmd = self._tier_step(lane, dt)
            if cmd.state in ("drive", "hold", "search"):
                cmd = self._slow_video(cmd, dt)
            cmd = self._stall_guard(cmd, dt, measured_speed)
            self._last = cmd
            return cmd
        cmd = self._step(lane, dt)
        cmd = self._hold_lock(cmd)               # before the corridor guard: a wall ahead still wins
        cmd = self._reentry(cmd)
        cmd = self._hold_ramp(cmd, dt)
        if cmd.state in ("drive", "hold", "search"):
            cmd = self._corridor_guard(cmd, lane)
            cmd = self._slow_video(cmd, dt)
            cmd = self._curve_brake(cmd, lane)
        cmd = self._stall_guard(cmd, dt, measured_speed)
        self._last = cmd
        return cmd

    def _tier_step(self, lane: LaneResult, dt: float) -> Command:
        """One mechanism for the wheel and the speed: see src/tiers.py."""
        from src.ground import meters_ahead, speed_percent
        cfg, tiers, floor, t = self.cfg, self.tiers, self.floor, self.tiers.cfg
        if self.emergency_stop:
            self._speed = 0.0
            return Command(50.0, 0.0, "e-stop")
        wall = meters_ahead(getattr(lane, "wall_point", None), getattr(lane, "frame_w", 0), getattr(lane, "frame_h", 0))
        moved = floor.moved_since_picture()
        tier = tiers.update(lane, wall, moved, floor._speed * dt, dt)
        before = (self._last.wheel - 50.0) / 50.0
        side = tiers.side

        # ---- the angle: from the line, or how the line was seen last
        wheel = floor.wheel(lane.path) if tier <= 3 and lane.path else None
        if wheel is None and tier <= 3:                              # dashes without a path on the floor: the picture
            wheel = 50.0 + 50.0 * float(np.clip(cfg.k_lookahead * lane.lookahead, -1.0, 1.0))
        if tier == 3 and wheel is not None and side and abs(wheel - 50.0) > 10 and np.sign(wheel - 50.0) != side:
            wheel = None                                             # one dash against the vote: not followed
        if tiers.against:
            wheel = None                                             # against what 3+ dashes showed just now
        followed = wheel is not None
        if followed:
            self.lost_time = 0.0
        else:
            self.lost_time += dt
            wheel = floor.wheel_from_memory(cfg.floor_memory)
            if wheel is not None and tiers._strong_age <= t.strong_rules and (wheel - 50.0) * tiers.strong_side < -5:
                wheel = None                                         # (that memory came from such a weak reading)
        steer = before if wheel is None else (wheel - 50.0) / 50.0
        state = "drive" if followed else "hold"
        if not followed and self.lost_time > t.hold_seconds:
            state = "search"
            steer = (tiers.last_side or -1.0) * t.search_turn
        elif not followed and wheel is None and tiers.last_side:
            steer = tiers.last_side * max(abs(before), 0.3) if side else before
        if cfg.give_up_seconds and self.lost_time > cfg.give_up_seconds and tier > 3:   # (never with a dash in view)
            self._speed = 0.0
            return Command(50.0, 0.0, "stop", track_side=side)

        # ---- the wall ahead: harder toward the chosen side, smoothly, as it comes near the turning radius
        # (one or two dashes near the car look straight in the middle of a curve: there the vote is believed)
        look = max(lane.lookahead * side, lane.far * side)
        curve = bool(side) and (not followed or look >= t.curve_look or (tier >= 2 and look > -t.side_look))
        if curve:
            steer = side * max(steer * side, tiers.urgency(floor._speed))
        step = (t.fastest if tier == 1 else t.gentle) / 50.0 * min(dt, 0.055)
        steer = float(np.clip(np.clip(steer, before - step, before + step), -1.0, 1.0))
        wheel = 50.0 + 50.0 * steer

        # ---- the speed
        bend = floor.curve_of(wheel)
        floor.bend = float(np.sign(bend) * max(abs(bend), abs(floor.bend))) if followed else bend
        limit = self._floor_speed()
        cap = self._corner_cap(Command(wheel, limit), wheel)
        safe = tiers.safe_speed(wall, cfg.floor_delay + 0.1)
        if safe is not None and (curve or tier >= 4):
            limit = min(limit, max(cap, speed_percent(safe / floor.scale, bend, floor.link)))
        coming = tiers.wall is not None and tiers.wall < t.wall_brake and abs(lane.open_side) >= 0.3
        if tier >= 3 or coming or (curve and tiers.wall is not None and tiers.wall < t.wall_near):
            limit = min(limit, cap)                                  # a curve with a wall ahead: brake for it now
        self._speed = limit if limit < self._speed else min(limit, self._speed + cfg.accel_per_second * dt)
        return Command(wheel, float(np.clip(self._speed, 0, 100)), state, 0.0, limit,
                       visible_distance(lane, self.camera) if followed else 0.0, 0.0, side or tiers.last_side)

    def standing(self):
        """The operator paused the car: the command just computed is not driven."""
        self._speed = 0.0
        self._last = replace(self._last, speed=0.0)

    def note_timing(self, delay_ms: float, frame_age_ms: float):
        """From the race loop, once per frame: the video delay and frame age gate the map speed."""
        self._delays = (self._delays + [float(delay_ms)])[-100:]
        self._frame_age = float(frame_age_ms)

    def _reentry(self, cmd: Command) -> Command:
        """Limit the wheel's step when the line is found again, so the car does not jerk."""
        cfg, last = self.cfg, self._out
        if cfg.reentry_max_step <= 0:
            return cmd
        # back to driving after hold / search, or into search: not drive -> hold (run 22:19, 9.67 s: the line was
        # lost in a right turn and the hold had to go 48 -> 100 at once)
        if (cmd.state != last.state and last.state in ("drive", "hold", "search")
                and (cmd.state == "search" or (cmd.state == "drive" and last.state in ("hold", "search")))):
            self._reentry_left = cfg.reentry_frames
        holding = cmd.state in ("hold", "search") and last.state in ("hold", "search")
        if self._reentry_left <= 0 and not holding:
            return cmd
        # (inside hold / search too: run 13:25 swung 91 -> 38 -> 91 and 0 -> 76 while the line was lost; the first
        # hold frame stays free - 22:19, 9.67 s: drive 48 -> hold 100 at once was right)
        self._reentry_left = max(0, self._reentry_left - 1)
        step = float(np.clip(cmd.wheel - last.wheel, -cfg.reentry_max_step, cfg.reentry_max_step))
        return replace(cmd, wheel=last.wheel + step)

    def _hold_ramp(self, cmd: Command, dt: float) -> Command:
        """Slow down little by little while the line is lost."""
        cfg = self.cfg
        if cfg.hold_slow <= 0 or cmd.state not in ("hold", "search"):
            self._hold_t = 0.0
            return cmd
        self._hold_t += dt
        floor = min(cmd.speed, cfg.hold_min_speed)
        speed = max(floor, cmd.speed - cfg.hold_slow * self._hold_t)
        if speed >= cmd.speed:
            return cmd
        self._speed = min(self._speed, speed)
        return replace(cmd, speed=speed)

    def _curve_brake(self, cmd: Command, lane: LaneResult) -> Command:
        """Brake before the curve and while a hard turn is not yet safe (see curve_brake_look)."""
        cfg = self.cfg
        cap = self._corner_cap(cmd)
        if cfg.curve_brake_look <= 0 or cmd.speed <= cap:
            return cmd
        steady = lane.source == "dashes" and len(lane.dashes) >= 3 and lane.confidence >= 0.8
        coming = (steady and max(abs(lane.lookahead), abs(lane.far)) >= cfg.curve_brake_look
                  and self._turn_t < cfg.turn_speedup_after)
        lost = not (lane.found and lane.confidence >= cfg.min_confidence)
        close = getattr(lane, "wall_free", 1.0) < cfg.wall_guard
        tight = abs(cmd.wheel - 50.0) >= 40.0 and (close or lost)
        if not (coming or tight):
            return cmd
        self._speed = min(self._speed, cap)
        return replace(cmd, speed=cap)

    def _corner_cap(self, cmd: Command, wheel: float = None) -> float:
        """The corner speed, but never so little that the car stands still at this wheel angle."""
        cfg = self.cfg
        if self.floor is None or (cfg.corner_min_mps <= 0 and cfg.battery_max <= 0):
            return cfg.corner_speed
        from src.ground import speed_percent
        curve = self.floor.curve_of(cmd.wheel if wheel is None else wheel)
        top = self._battery_percent(cfg.max_speed, curve)
        slowest = speed_percent(cfg.corner_min_mps, curve, self.floor.link) if cfg.corner_min_mps > 0 else 0.0
        return max(self._battery_percent(cfg.corner_speed, curve), min(top, slowest))

    def _hold_lock(self, cmd: Command) -> Command:
        """Turn entry lock (#67) also when the line is held, remembered or only the solids are seen: inside a confirmed
        turn the wheel does not straighten (run 12:29, 31.70 s: a solids-only reading took it 84 -> 71, then the hold
        let it fall 90 -> 68 while the car drove off the mat). Released as in _turn_entry, at the latest after
        turn_lock_seconds."""
        if self._lock_dir and self._lock_time > self.cfg.turn_lock_seconds:
            self._lock_dir = 0.0
        if not self._lock_dir or cmd.state not in ("drive", "hold"):
            return cmd
        steer = (cmd.wheel - 50.0) / 50.0
        if steer * self._lock_dir >= self._lock_steer:
            return cmd
        return replace(cmd, wheel=50.0 + 50.0 * self._lock_dir * self._lock_steer)

    def _stall_guard(self, cmd: Command, dt: float, measured_speed) -> Command:
        """Told to move, turning hard, standing still: a little more throttle until it moves (#65)."""
        cfg = self.cfg
        if cfg.stall_speed <= 0 or measured_speed is None:
            return cmd
        window = 0.4                                 # noisy meter: the median of the last 0.4 s
        self._stall_seen = [(age + dt, v) for age, v in self._stall_seen if age + dt <= window]
        self._stall_seen.append((0.0, float(measured_speed)))
        median = float(np.median([v for _, v in self._stall_seen]))
        hard = abs(cmd.wheel - 50.0) / 50.0 >= cfg.stall_wheel
        if cmd.state in ("drive", "hold", "search") and cmd.speed > 0 and hard and median < cfg.stall_speed:
            self._stall_time += dt
        else:
            self._stall_time = 0.0
        if self._stall_time >= cfg.stall_seconds:
            self._boost = min(cfg.stall_boost, self._boost + cfg.stall_ramp * dt)
        else:
            self._boost = 0.0
        if self._boost <= 0:
            return cmd
        return replace(cmd, speed=min(100.0, cmd.speed + self._boost))

    def _slow_video(self, cmd: Command, dt: float) -> Command:
        """Frames arrive late: not faster than a corner until they arrive normally again (#65)."""
        cfg = self.cfg
        if cfg.slow_frame_gap <= 0:
            return cmd
        if dt > cfg.slow_frame_gap:
            self._slow_left = cfg.slow_frame_recover
        elif self._slow_left > 0:
            self._slow_left -= 1
            if self._slow_left == 0:
                return cmd
        cap = self._corner_cap(cmd)
        if self._slow_left <= 0 or cmd.speed <= cap:
            return cmd
        self._speed = min(self._speed, cap)
        return replace(cmd, speed=cap)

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
        wheel = 50.0 + 50.0 * side * need
        if cfg.guard_max_step > 0:                # no wheel jumps: from where the wheel is now, a bit each frame
            prev = self._out.wheel
            wheel = prev + float(np.clip(wheel - prev, -cfg.guard_max_step, cfg.guard_max_step))
        cap = self._corner_cap(cmd, wheel)        # a turn forced by the wall: not faster than a corner
        self._speed = min(self._speed, cap)
        return replace(cmd, wheel=wheel, speed=min(cmd.speed, cap), track_side=side)

    def _step(self, lane: LaneResult, dt: float) -> Command:
        """The older driver, without tiers: steer to the line, limit the speed, handle a lost line."""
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
            dirty = cfg.learn_lost > 0 and self.memory.map is None and (
                dt > 1.0 or self._lost_for > cfg.learn_lost or self._last.state == "search")
            if dirty:
                self.memory.restart_learning()
            else:
                # only what the car did while really following the dashes goes into the lap profile
                strict = cfg.learn_lost > 0 or cfg.learn_dashes_only
                clean = seen and (not strict or (lane.source == "dashes" and self._last.state == "drive"))
                pace = self._last.speed
                if cfg.learn_floor_odometry and self.floor is not None:
                    pace = 100.0 * self.floor._speed / self.memory.cfg.speed_scale     # [m/s] as a Speed %
                self.memory.update(dt, pace, (self._last.wheel - 50.0) / 50.0 if clean else None)
        if not seen:
            remembered = self._from_memory(dt)
            if remembered is not None:
                return remembered
            self._note_weak(lane)
            return self._weak_guide(self._lost(dt), dt)
        self._weak_run = 0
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
        steer = self._turn_entry(lane, steer, weak, dt)
        committed = self._commit_dir != 0 and self._commit_time <= cfg.commit_seconds
        if cfg.lock_other_frames > 0 and self._other_run >= cfg.lock_other_frames:
            committed = False        # (the commitment itself stays: a line lost now still holds the turn, run 22:19)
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

    def _turn_entry(self, lane: LaneResult, steer: float, weak: bool, dt: float) -> float:
        """Keep a confirmed turn: a weak reading does not straighten the wheel (#65)."""
        cfg = self.cfg
        if cfg.turn_lock <= 0:
            return steer
        steady = not weak and lane.source == "dashes"
        if self._lock_dir:
            if self._lock_time > cfg.turn_lock_seconds:
                self._lock_dir = 0.0                                      # at most this long
            elif steady and lane.lookahead * self._lock_dir < cfg.turn_lock_end:
                self._lock_dir = 0.0                                      # the turn ended, or goes the other way
        turning = self._lock_dir or float(self._commit_dir)
        if cfg.lock_other_frames > 0 and turning and lane.source == "dashes" \
                and lane.lookahead * turning <= cfg.lock_other_look:
            self._other_run += 1
            if self._other_run >= cfg.lock_other_frames:
                self._lock_dir = 0.0                                      # weak, but again and again: believe it
        else:
            self._other_run = 0
        if steady and abs(lane.lookahead) > cfg.turn_lock:
            side = float(np.sign(lane.lookahead))
            self._far_run = self._far_run + 1 if side == self._far_dir else 1
            self._far_dir = side
        elif steady:
            self._far_run, self._far_dir = 0, 0.0
        if steady and self._far_run >= cfg.turn_lock_frames and steer * self._far_dir > 0:
            self._lock_dir, self._lock_time, self._lock_steer = self._far_dir, 0.0, abs(steer)
        elif self._lock_dir and steady and steer * self._lock_dir > 0:
            self._lock_steer = abs(steer)                                 # steady readings may ease the turn
        if self._lock_dir and weak and steer * self._lock_dir < self._lock_steer:
            steer = self._lock_dir * self._lock_steer
        if cfg.full_lock_look > 0 and steady and abs(lane.lookahead) >= cfg.full_lock_look \
                and np.sign(lane.lookahead) == np.sign(steer):
            steer = float(np.sign(steer))                                 # a curve: break the wheel all the way
            if self._lock_dir == np.sign(steer):
                self._lock_steer = 1.0
        return steer

    def _floor_speed(self) -> float:
        """Speed % for this bend: slower in curves, but never so little throttle that the car stands still."""
        from src.ground import speed_percent
        cfg = self.cfg
        hardest = 9.0                                    # full lock [1/m]
        bend = min(abs(self.floor.bend), hardest)
        top, cap = cfg.floor_top, cfg.max_speed
        if self._map_ok():                               # map speed (#67): the second lap on
            top, cap = cfg.map_top, cfg.max_speed + cfg.map_extra
            self.map_active = True
        share = bend / hardest
        if cfg.turn_speedup > 0 and self._turn_t >= cfg.turn_speedup_after:
            share *= 1.0 - cfg.turn_speedup                # already turned in: drive on through the curve
        speed = top + (cfg.floor_corner - top) * share
        if self.map_active:
            speed = min(speed, self._map_plan(top))
        return min(self._battery_percent(cap, bend), speed_percent(speed / self.floor.scale, bend, self.floor.link))

    def _battery_percent(self, percent: float, curve: float) -> float:
        """The throttle [%] that gives the speed `percent` gives with a normal battery."""
        cfg = self.cfg
        if cfg.battery_max <= 0 or self.floor is None:
            return percent
        from src.ground import percent_speed, speed_percent
        speed = percent_speed(percent, curve, self.floor.link)
        if speed <= 0:
            return percent
        wanted = speed_percent(speed / self.floor.battery, curve, self.floor.link)
        return min(wanted, max(percent, cfg.battery_max))

    def _map_ok(self) -> bool:
        """May the learned map set the speed now? Only with a ready map and video that arrives in time."""
        cfg, mem = self.cfg, self.memory
        if not (cfg.map_speed and mem is not None and mem.ready):
            self._map_was_ok = False
            return False
        p95 = float(np.percentile(self._delays, 95)) if self._delays else 0.0
        ok = (not mem.learned_now and self._clock - self._long_loss_at > cfg.map_quiet and self._slow_left <= 0
              and self._fps >= cfg.map_min_fps and self._frame_age <= cfg.map_max_age_ms
              and p95 <= cfg.map_max_delay_ms and getattr(mem, "match", 1.0) >= cfg.map_min_match
              and not mem.hazard_ahead(cfg.map_ahead))
        if self._map_was_ok and not ok:
            self.map_fallbacks += 1
        self._map_was_ok = ok
        return ok

    def _map_plan(self, top: float) -> float:
        """The fastest speed [m/s] from which every curve of the next map_ahead meters can still be taken."""
        cfg = self.cfg
        dist, bends = self.memory.upcoming(cfg.map_ahead)
        if not len(dist):
            return top
        lag = top * cfg.floor_delay                      # what the car drives before a command acts
        allowed = (top + (cfg.floor_corner - top) * np.minimum(1.0, np.abs(bends))
                   + cfg.map_brake * np.maximum(0.0, dist - lag))
        return float(min(top, allowed.min()))

    def _from_memory(self, dt: float):
        """The line is not seen, but it was a moment ago: keep following it as it was (state "hold")."""
        if self.floor is None:
            return None
        wheel = self.floor.wheel_from_memory(self.cfg.floor_memory)
        if wheel is None:
            return None
        self.lost_frames, self.lost_time = 0, 0.0
        self._wheel_at_loss, self._last_side = wheel, (wheel - 50.0) / 50.0
        # blind: never speeds up beyond the corner speed (run 15:34, 19.7-20.2 s: 33 -> 40 % while leaving the mat)
        faster = self._speed + self.cfg.accel_per_second * dt
        self._speed = min(self._floor_speed(), max(self._speed, min(self.cfg.corner_speed, faster)))
        self._last = Command(wheel, self._speed, "hold", self._target, track_side=float(np.sign(wheel - 50.0)))
        return self._last

    # ----------------------------------------------------------------- speed
    def _allowed(self, bend: float) -> float:
        """Speed allowed in a curve of this bend."""
        cfg = self.cfg
        sharp = min(1.0, cfg.curve_gain * abs(bend))
        return cfg.max_speed - (cfg.max_speed - cfg.corner_speed) * sharp

    def _speed_limit(self, lane: LaneResult) -> float:
        """The highest Speed % for the curve the car is in and for the one that is coming."""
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
        """Half of the lane's width, in the units of LaneResult.offset."""
        return self.cfg.half_track

    def _racing_target(self, lane: LaneResult, dt: float) -> float:
        """Where to drive across the lane: 0 = on the middle line, + = right of it, by the driving mode."""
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
        """Count the frames in a row with the same weak reading of the line."""
        cfg = self.cfg
        weak = lane.found and lane.source == "dashes" and lane.confidence >= cfg.weak_confidence
        if not weak:
            self._weak_run = 0
            return
        steady = self._weak_run > 0 and abs(lane.lookahead - self._weak_look) <= cfg.max_jump
        self._weak_run = self._weak_run + 1 if steady else 1
        self._weak_look = lane.lookahead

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
        """No line in this frame: keep the turn for a moment, then slow down and search, and in the end stop."""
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

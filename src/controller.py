"""Controller: turns a LaneResult into Wheel and Speed commands.

Wheel: 0% = full left, 50% = straight, 100% = full right.
Speed: 0..100% forward; negative = reverse (used only for recovery, FR-57).

Steering looks at two points of the middle line:
  - lookahead: where the line is a bit ahead of the car (anticipates curves)
  - offset:    where the line is right in front of the car (keeps the car on it)
Speed drops when the line bends (adaptive speed, FR-13) and when the detection is unsure.

Fail-safe (FR-15..FR-17): if the lane is lost for more than `slow_after_frames`
frames the car slows down; if it is lost for more than `stop_after_seconds`
it stops. It resumes by itself once the lane is found again.

Recovery with reverse (FR-57): after stopping, the car waits a moment
(many RC speed controllers need a pause at neutral before they accept
reverse), then backs up slowly with the same wheel angle it had while
driving forward, so it retraces its path back toward the track. As soon as
the lane is seen again it drives forward. If the lane is still not found
after `reverse_max_seconds`, it stops for good until the lane reappears.
"""

from dataclasses import dataclass

import numpy as np

from src.lane_detector import LaneResult


@dataclass
class ControllerConfig:
    k_lookahead: float = 1.1         # steering per unit of lookahead error
    k_offset: float = 0.5            # steering per unit of offset error
    k_derivative: float = 0.04       # damping: reacts to how fast the lookahead error changes
    base_speed: float = 55.0         # speed on a straight line [%]
    min_speed: float = 25.0          # speed in the sharpest curve [%]
    curve_slowdown: float = 1.6      # how strongly curves reduce speed
    min_confidence: float = 0.4      # below this the lane counts as lost
    slow_after_frames: int = 5       # FR-15
    slow_speed: float = 20.0         # FR-15: max speed while the lane is lost [%]
    stop_after_seconds: float = 1.0  # FR-16
    allow_reverse: bool = True       # FR-57: back up to find the lane again
    neutral_pause: float = 0.3       # wait at speed 0 before reversing [s]
    reverse_speed: float = 25.0      # reverse speed during recovery [%]
    reverse_max_seconds: float = 1.5 # give up reversing after this long [s]


@dataclass
class Command:
    wheel: float = 50.0
    speed: float = 0.0
    state: str = "drive"             # "drive", "slow", "stop", "reverse" (recovery), "e-stop"


class Controller:
    def __init__(self, cfg: ControllerConfig = None):
        self.cfg = cfg or ControllerConfig()
        self.reset()

    def reset(self):
        self.lost_frames = 0
        self.lost_time = 0.0
        self.emergency_stop = False
        self._prev_error = None
        self._last = Command()
        self._forward_wheel = 50.0   # last wheel used while driving forward

    def step(self, lane: LaneResult, dt: float) -> Command:
        cfg = self.cfg
        if self.emergency_stop:                       # FR-18
            self._last = Command(50.0, 0.0, "e-stop")
            return self._last

        if not lane.found or lane.confidence < cfg.min_confidence:
            self.lost_frames += 1
            self.lost_time += dt
            stopped_for = self.lost_time - cfg.stop_after_seconds
            reverse_for = stopped_for - cfg.neutral_pause
            if cfg.allow_reverse and 0 < reverse_for <= cfg.reverse_max_seconds:
                cmd = Command(self._forward_wheel, -cfg.reverse_speed, "reverse")
            elif stopped_for > 0:
                cmd = Command(self._forward_wheel, 0.0, "stop")
            elif self.lost_frames > cfg.slow_after_frames:
                cmd = Command(self._last.wheel, min(self._last.speed, cfg.slow_speed), "slow")
            else:
                cmd = Command(self._last.wheel, self._last.speed, "drive")  # keep going for a few frames
            self._last = cmd
            return cmd

        self.lost_frames, self.lost_time = 0, 0.0
        error = cfg.k_lookahead * lane.lookahead + cfg.k_offset * lane.offset
        d_error = 0.0 if self._prev_error is None else (error - self._prev_error) / max(dt, 1e-3)
        self._prev_error = error
        steer = float(np.clip(error + cfg.k_derivative * d_error, -1.0, 1.0))
        wheel = 50.0 + 50.0 * steer

        bend = min(1.0, cfg.curve_slowdown * (abs(lane.heading) + 0.5 * abs(lane.lookahead)))
        speed = cfg.base_speed - (cfg.base_speed - cfg.min_speed) * bend
        speed *= 0.6 + 0.4 * lane.confidence
        self._forward_wheel = wheel
        self._last = Command(wheel, float(np.clip(speed, 0, 100)), "drive")
        return self._last

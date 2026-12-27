"""TIERED STEERING (user's idea, 2026-12-27): one mechanism decides the wheel, from how good the evidence is.

Before, three mechanisms pulled at the wheel (the line, the full-lock rule and the corridor guard) and it swung right
and left (run 15:34: 67 sharp moves a minute, 17 without two of them). Here every frame gets one tier:

    tier  what is seen                    weight   wheel                               speed
    1     3+ dashes                       1.0      follow the line, at once            by the bend
    2     2 dashes                        0.7      follow the line, gently             by the bend
    3     1 dash                          0.4      only if it agrees with the side     corner
    4     a wall, one side clearly open   0.2      toward the side                     corner
    5     a wall, no clear side           0        goes on toward the last side        corner
    6     nothing                         0        goes on, then searches              corner

The SIDE (left / right) is a vote of the last VOTE_FRAMES frames. The history decides only the side, never the angle:
4 frames are ~0.18 s, 9 cm at full speed. Two tier 1 frames in a row change the side at once.

HOW HARD to turn near a wall is decided in meters: the picture is `delay` old, so the wall is closer than it looks;
when what is left comes near the turning radius, the wheel goes smoothly to full lock.

The weights are measured (runs 14:30, 14:44, 15:34: how often the side agreed with the next tier 1 frame): 97 %, 92 %,
84 % and 67 % for a wall. A wall is a good reason to slow down and a poor one to choose a side.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

WEIGHTS = {1: 1.0, 2: 0.7, 3: 0.4, 4: 0.2, 5: 0.0, 6: 0.0}
FULL_SCORE = {1: 0.2, 2: 0.45}              # LaneDetector's confidence for 1 / 2 dashes alone; 3+ = 0.65


@dataclass
class TierConfig:
    """The settings of the tiers. Where the numbers come from: see the top of the file."""

    vote_frames: int = 4
    vote_age: float = 0.4            # older votes do not count (the video can stall) [s]
    vote_min: float = 0.25           # |vote| needed to choose a side
    side_look: float = 0.15          # |lookahead| below this = straight ahead
    curve_look: float = 0.35         # a wall ahead is a curve to steer into only if the line bends at least this much
    turn_radius: float = 0.105       # measured, full lock right [m]
    margin: float = 0.03             # [m]
    react: float = 0.10              # the wheel needs this long to act: servo + one frame [s]
    dash_rules: float = 1.0          # a wall does not change a side the dashes chose in the last ... [s]
    strong_rules: float = 1.0        # one or two dashes do not turn the side against what 3+ dashes showed in the last
                                     # ... [s]. Measured in 4 runs: such readings were right 21 % of the time (66
                                     # cases), readings that agree 97 % (584)
    ramp: float = 0.08               # the wheel goes from the line's angle to full lock over this distance [m]
    wall_brake: float = 0.36         # a wall this close with one side open: a curve is coming, brake before it is seen
                                     # (run 15:34, 3.26 s: 0.33 m and open to the right, the bend came 0.2 s later) [m]
    wall_near: float = 0.30          # a wall closer than this makes tier 4 / 5 [m]
    wall_keep: float = 0.3           # the wall ray misses the thin line in single frames: remember it this long [s]
    gentle: float = 350.0            # tier 2 - 6: the wheel moves at most this fast [%/s]
    fastest: float = 900.0           # tier 1 [%/s]
    hold_seconds: float = 1.5        # line lost: hold the turn this long, then search
    search_turn: float = 0.75


class Tiers:
    """The state of the vote and of the wall ahead. Controller._tier_step turns it into a command."""

    def __init__(self, cfg: TierConfig = None):
        """Start without votes."""
        self.cfg = cfg or TierConfig()
        self.reset()

    def reset(self):
        """Forget the votes and the chosen side."""
        self.votes = deque(maxlen=self.cfg.vote_frames)     # (clock, side, weight)
        self.clock = 0.0
        self.side = 0.0              # the chosen side: -1 left, 0 straight, +1 right
        self.last_side = 0.0         # the last side that was not straight (for the search)
        self.vote = 0.0
        self.tier = 6
        self.wall = None             # meters from the camera to the solid line ahead, NOW (delay taken off)
        self._wall_age = 1e9
        self._strong = deque(maxlen=2)
        self.strong_side, self._strong_age = 0.0, 1e9   # the last curve side 3+ dashes showed, and when [s]
        self.against = False         # this frame's weak reading contradicts it: neither voted nor followed
        self._dash_age = 1e9         # seconds since dashes last showed a curve side

    def classify(self, lane) -> int:
        """The tier of this frame: 1 = three dashes or more ... 6 = nothing (table at the top of the file)."""
        n = len(lane.dashes) if lane.found and lane.source == "dashes" else 0
        # the detector multiplies the score by 0.3 when the surface is not one color (a wall, a shoe): not a reading
        if n and lane.confidence >= 0.6 * FULL_SCORE.get(n, 0.65):
            return 1 if n >= 3 else 2 if n == 2 else 3
        if self.wall is not None and self.wall < self.cfg.wall_near:
            return 4 if abs(lane.open_side) >= 0.3 else 5
        return 6

    def update(self, lane, wall_seen, moved: float, distance: float, dt: float) -> int:
        """wall_seen: meters in the picture or None; moved: driven since the picture was taken; distance: this dt."""
        cfg = self.cfg
        self.clock += dt
        if wall_seen is not None:
            self.wall, self._wall_age = max(0.0, wall_seen - moved), 0.0
        elif self.wall is not None:
            self._wall_age += dt
            self.wall = max(0.0, self.wall - distance) if self._wall_age <= cfg.wall_keep else None
        self.tier = self.classify(lane)
        look = lane.lookahead if self.tier <= 3 else lane.open_side if self.tier == 4 else 0.0
        side = float(np.sign(look)) if abs(look) >= cfg.side_look else 0.0
        # (run 16:30, 66.5 s, a RIGHT curve: the dashes ran together into a "solid line", two wrong pieces on the left
        # were left over, the side went LEFT, and the wall ahead then broke the wheel all the way to the left)
        self._strong_age += dt
        if self.tier == 1 and abs(look) >= cfg.curve_look:
            self.strong_side, self._strong_age = side, 0.0
        elif self.tier == 1 and self._strong and self._strong[-1] is not None and side != self.strong_side:
            self._strong_age = 1e9                                  # strong frames show that this curve is over
        self.against = self.tier in (2, 3) and bool(side) and side == -self.strong_side \
            and self._strong_age <= cfg.strong_rules
        if self.against:
            side = 0.0
        self._dash_age = 0.0 if self.tier <= 3 and side else self._dash_age + dt
        # (run 15:34, 19.2 s: near dashes were read as a wall that opens to the left, in a RIGHT curve)
        overruled = self.tier == 4 and self._dash_age <= cfg.dash_rules and side != self.last_side
        if WEIGHTS[self.tier] > 0 and not overruled and not self.against:
            self.votes.append((self.clock, side, WEIGHTS[self.tier]))
        while self.votes and self.clock - self.votes[0][0] > cfg.vote_age:
            self.votes.popleft()
        total = sum(w for _, _, w in self.votes)
        self.vote = sum(s * w for _, s, w in self.votes) / total if total else 0.0
        self._strong.append(side if self.tier == 1 else None)
        if len(self._strong) == 2 and self._strong[0] is not None and self._strong[0] == self._strong[1]:
            self.side = side                                        # two strong frames in a row: believed at once
        elif abs(self.vote) >= cfg.vote_min:
            self.side = float(np.sign(self.vote))
        if self.side:
            self.last_side = self.side
        return self.tier

    def urgency(self, speed: float) -> float:
        """0 = the line's own angle is enough, 1 = full lock now, else the solid line cannot be avoided."""
        if self.wall is None:
            return 0.0
        cfg = self.cfg
        needed = cfg.turn_radius + cfg.margin + max(speed, 0.0) * cfg.react
        return float(np.clip((needed + cfg.ramp - self.wall) / cfg.ramp, 0.0, 1.0))

    def safe_speed(self, wall_seen, delay: float):
        """The fastest speed [m/s] at which the turn can still start in time; None = no wall ahead."""
        if wall_seen is None:
            return None
        return max(0.0, wall_seen - self.cfg.turn_radius - self.cfg.margin) / max(delay, 0.05)

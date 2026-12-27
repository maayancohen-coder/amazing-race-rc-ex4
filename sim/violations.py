"""Rule violations: detect them, show an alert, and keep a log (Issue #3).

Violations:
    lane_departure  the car crossed a solid boundary line
    off_track       the car left the track completely (beyond the paper / mat)
    collision       the car hit an obstacle
    wrong_way       the car is driving forward around the track in the wrong direction

Each violation is counted once when it starts (not on every frame while it lasts).
"""

import math
import sys
import threading
from dataclasses import dataclass

import cv2
import numpy as np

LABELS = {
    "lane_departure": "LANE DEPARTURE",
    "off_track": "OFF TRACK",
    "collision": "COLLISION",
    "wrong_way": "WRONG WAY",
}
ALERT_SECONDS = 1.5          # how long an alert stays on screen
WRONG_WAY_SECONDS = 0.5      # driving the wrong way for this long counts as a violation
OFF_TRACK_MARGIN = 0.10      # beyond the boundary by this much = completely off the track [m]


@dataclass
class Violation:
    """One violation of the race: when, what and its details."""

    time: float
    frame: int
    kind: str
    detail: str = ""

    @property
    def label(self) -> str:
        """Its name on the screen."""
        return LABELS[self.kind]


class ViolationMonitor:
    """Finds lane departures, off track, collisions and wrong way, and counts each once when it starts."""

    def __init__(self):
        """A new race: nothing happened yet."""
        self.log = []                 # every violation of the race, in order
        self.active = set()           # violations happening right now
        self._wrong_way_time = 0.0

    def counts(self) -> dict:
        """How many violations of each kind there were."""
        totals = {kind: 0 for kind in LABELS}
        for v in self.log:
            totals[v.kind] += 1
        return totals

    def update(self, time_s, frame, dt, offset, half_width, car_half_width, line_half_width,
               hit_obstacle, direction_error, speed_mps):
        """Check all rules for this frame. Returns the list of violations that started now."""
        now = set()
        edge = abs(offset) + car_half_width
        if edge > half_width + line_half_width:
            now.add("lane_departure")
        if abs(offset) - car_half_width > half_width + OFF_TRACK_MARGIN:
            now.add("off_track")
        if hit_obstacle:
            now.add("collision")

        # wrong way: driving forward while facing against the track direction
        # (backing up during recovery is allowed and does not count)
        if speed_mps > 0.05 and math.cos(direction_error) < -0.5:
            self._wrong_way_time += dt
        else:
            self._wrong_way_time = 0.0
        if self._wrong_way_time >= WRONG_WAY_SECONDS:
            now.add("wrong_way")

        started = []
        for kind in sorted(now - self.active):
            side = "left" if offset > 0 else "right"
            detail = f"{side} side, {abs(offset) * 100:.0f} cm from the middle line" \
                if kind in ("lane_departure", "off_track") else ""
            v = Violation(round(time_s, 3), frame, kind, detail)
            self.log.append(v)
            started.append(v)
        self.active = now
        return started

    def recent(self, time_s: float):
        """Violations that started in the last ALERT_SECONDS (to keep showing the alert)."""
        return [v for v in self.log if time_s - v.time <= ALERT_SECONDS]

    def summary(self) -> str:
        """One line for the end of the race."""
        counts = self.counts()
        total = sum(counts.values())
        if total == 0:
            return "Violations: none"
        parts = ", ".join(f"{LABELS[k].lower()} {n}" for k, n in counts.items() if n)
        return f"Violations: {total} ({parts})"


def draw_alert(frame: np.ndarray, recent, time_s: float) -> np.ndarray:
    """Red flashing border and a banner with the violation name."""
    if not recent:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    if int(time_s * 6) % 2 == 0:            # flash 3 times per second
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), max(6, w // 80))
    text = " + ".join(dict.fromkeys(v.label for v in recent)) + "!"
    scale = w / 640 * 0.9
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x0, y0 = (w - tw) // 2, int(h * 0.82)
    cv2.rectangle(out, (x0 - 12, y0 - th - 12), (x0 + tw + 12, y0 + 12), (0, 0, 200), -1)
    cv2.putText(out, text, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def beep():
    """Short alert sound, without blocking the simulation."""
    def _play():
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.Beep(1200, 150)
            else:
                print("\a", end="", flush=True)
        except Exception:
            pass
    threading.Thread(target=_play, daemon=True).start()

"""Track memory: learn the track during the first lap, then know what comes next.

There is no GPS on the car, so the track is learned from what the camera sees:
every few centimeters we store how much the middle line bends ("bend profile").
The distance driven is estimated from the speed command (dead reckoning).

  1. LEARN   - record the bend profile while driving.
  2. CLOSE   - when the last stretch of the profile matches the very beginning,
               the car has completed a lap: the lap is the track map.
  3. FOLLOW  - from then on the car knows where it is on the map (dead reckoning,
               corrected by matching the recent profile to the map), so it can see
               curves BEFORE the camera does: brake earlier, prepare the racing line.

Every learned map is saved in maps/<name>.json and can be loaded next time,
so a known track does not have to be learned again.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"


@dataclass
class MemoryConfig:
    """The settings of learning the track and finding the place on it."""

    spacing: float = 0.05        # one profile sample every 5 cm
    speed_scale: float = 1.2     # m/s at Speed = 100 % (only needs to be consistent, not exact)
    window: float = 2.0          # length of profile compared when matching [m]
    min_lap: float = 2.5         # shortest possible lap [m]
    match_threshold: float = 0.8   # correlation needed to say "this is the same place"
    # a closed lap turns the car by one full circle (360 deg); half of a symmetric track (an oval)
    # repeats itself too, but turns only 180 deg - this is how the two are told apart.
    max_steer: float = 30.0      # steering angle at full lock [deg]
    wheelbase: float = 0.06      # [m]
    min_turns: float = 0.85      # a lap must turn at least this many full circles (measured in the
                                 # simulator: full lap 0.95-1.7, half an oval 0.6-0.77; sliding adds to it)


def _smooth(values, k: int = 5):
    """Moving average of `k` values; the ends are mirrored."""
    values = np.asarray(values, float)
    if len(values) < k:
        return values
    padded = np.concatenate([values[:k // 2][::-1], values, values[-(k // 2):][::-1]])
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def _corr(a, b) -> float:
    """How alike two profiles are: 1 = the same shape, 0 = nothing in common."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class TrackMemory:
    """The map of the track: how much it bends, every 5 cm. Learned in the first lap, then used to know the next curve."""

    def __init__(self, name: str = "track", cfg: MemoryConfig = None):
        """An empty map with this name."""
        self.name = name
        self.cfg = cfg or MemoryConfig()
        self.profile = []            # learned while driving
        self.map = None              # the lap, once learned (np.array of bend values)
        self.position = 0.0          # where we are on the map [samples]
        self._pending = []           # bend values inside the current 5 cm
        self._distance = 0.0         # distance since the last sample [m]
        self.learned_now = False     # True for one step when a lap was just closed
        self.localized = False       # we know where we are on the map
        self.learning = True         # False for a map loaded from a file
        self.corrections = 0
        self.match = 0.0             # how well the recent drive matches the map at our position (correlation)
        self.hazards = []            # map positions [samples] where the line was lost (slower there next laps)

    # ---------------------------------------------------------------- status
    @property
    def ready(self) -> bool:
        """A map exists AND we know where we are on it."""
        return self.map is not None and self.localized

    @property
    def lap_length(self) -> float:
        """The length of the learned lap (0 = not learned)."""
        return len(self.map) * self.cfg.spacing if self.map is not None else 0.0

    def status(self) -> str:
        """One line for the screen."""
        if self.ready:
            return f"map {self.name}: {self.lap_length:.1f} m, at {self.position * self.cfg.spacing:.1f} m"
        if self.map is not None:
            return f"map {self.name} loaded: finding position..."
        return f"learning track: {len(self.profile) * self.cfg.spacing:.1f} m"

    def restart_learning(self):
        """Throw away a half-learned lap (the car was off the line, searching or paused): learn again from here."""
        if self.map is None:
            self.profile, self._pending, self._distance = [], [], 0.0

    def interrupted(self):
        """The car was paused and maybe carried to another place: a half-learned lap is useless, and where the car is
        on a finished map has to be found again."""
        self.profile, self._pending, self._distance = [], [], 0.0
        self.localized = False

    # --------------------------------------------------------------- update
    def update(self, dt: float, speed: float, bend):
        """Call once per frame. bend = lane.heading (None if the lane is not seen)."""
        self.learned_now = False
        ds = max(speed, 0.0) / 100.0 * self.cfg.speed_scale * dt
        if bend is not None:
            self._pending.append(bend)
        self._distance += ds
        while self._distance >= self.cfg.spacing:
            self._distance -= self.cfg.spacing
            value = float(np.mean(self._pending)) if self._pending else (self.profile[-1] if self.profile else 0.0)
            self._pending = []
            self._add_sample(value)

    def _add_sample(self, value: float):
        """Add the bend of the next 5 cm, and look for a full lap or for our place on the map."""
        self.profile.append(value)
        if self.map is None or (self.learning and len(self.profile) < 2.3 * len(self.map)):
            if len(self.profile) % 4 == 0:
                self._try_close_lap()
        if self.map is None:
            return
        if not self.localized:
            if len(self.profile) % 4 == 0:
                self._find_position()
        elif not self.learned_now:
            self.position = (self.position + 1) % len(self.map)
            if len(self.profile) % 10 == 0:
                self._relocate()

    def _try_close_lap(self):
        """Look for a lap length L such that the profile repeats itself: profile[i] == profile[i + L].

        The repetition must hold over a long enough stretch, not only a short window.
        A first map is made as soon as a repetition is found (usually after one lap); while
        the car keeps driving the check is repeated, and if a longer lap length fits better
        (e.g. a track whose two halves look alike was first taken as half as long), the map
        is replaced.
        """
        w = int(self.cfg.window / self.cfg.spacing)
        n = len(self.profile)
        min_lap = int(self.cfg.min_lap / self.cfg.spacing)
        if n < min_lap + w:
            return
        prof = _smooth(self.profile)
        best, best_partial = None, None
        for L in range(min_lap, n - w + 1):
            overlap = n - L
            if overlap < max(1.5 * w, 0.4 * L):
                continue
            a, b = prof[L:], prof[:overlap]
            if a.std() < 0.02 or _corr(a, b) < self.cfg.match_threshold:
                continue
            error = float(np.abs(a - b).mean())
            if error >= 0.12:
                continue
            if abs(self.turns(prof[n - L:n])) < self.cfg.min_turns:
                # repeats, but turns less than a circle: probably half of a symmetric track
                if best_partial is None or error < 0.8 * best_partial[1]:
                    best_partial = (L, error)
                continue
            if best is None or error < 0.8 * best[1]:
                best = (L, error)
        if best is None and self.map is None and best_partial and n > 3.5 * best_partial[0]:
            # driven 3.5 times that length and still no full circle: the steering calibration
            # (max_steer, wheelbase) is probably off on this car - take it anyway rather than never learn
            best = best_partial
        if best is None:
            return
        L = best[0]
        if self.map is not None and abs(L - len(self.map)) < 4:
            return                                   # same lap length as we already have
        self.map = prof[n - L:n].copy()
        self.position = 0.0
        self.localized = True
        self.learned_now = True
        self.match = 1.0

    def turns(self, profile) -> float:
        """How many full circles the car turns while driving this stretch of profile (+ = right)."""
        curvature = np.tan(np.asarray(profile) * np.radians(self.cfg.max_steer)) / self.cfg.wheelbase
        return float(np.sum(curvature) * self.cfg.spacing / (2 * np.pi))

    def _find_position(self):
        """For a loaded map: search the whole map for the place that matches what we just drove."""
        w = int(self.cfg.window / self.cfg.spacing)
        if len(self.profile) < w:
            return
        recent = _smooth(self.profile[-3 * w:])[-w:]
        if recent.std() < 0.02:
            return
        L = len(self.map)
        scores = [(_corr(self.map[np.arange(end - w, end) % L], recent), end) for end in range(L)]
        c, end = max(scores)
        if c > self.cfg.match_threshold:
            self.position = float(end % L)
            self.localized = True
            self.match = float(c)

    def _relocate(self):
        """Correct the position estimate by matching the recent profile to the map."""
        w = int(self.cfg.window / self.cfg.spacing)
        if len(self.profile) < w:
            return
        recent = _smooth(self.profile[-3 * w:])[-w:]
        if recent.std() < 0.02:
            return
        L = len(self.map)
        best_shift, best_c = 0, 0.6
        here = _corr(self.map[np.arange(int(self.position) - w, int(self.position)) % L], recent)
        for shift in range(-12, 13):
            end = int(self.position) + shift
            idx = np.arange(end - w, end) % L
            c = _corr(self.map[idx], recent)
            if c > best_c:
                best_shift, best_c = shift, c
        self.match = float(max(here, best_c if best_shift else here))
        if best_shift:
            self.position = (self.position + best_shift) % L
            self.corrections += 1

    # --------------------------------------------------------------- preview
    def upcoming(self, distance: float):
        """Bend values of the next `distance` meters of the map: (distances [m], bends)."""
        if not self.ready:
            return np.array([]), np.array([])
        k = int(distance / self.cfg.spacing)
        idx = (int(self.position) + np.arange(1, k + 1)) % len(self.map)
        return np.arange(1, k + 1) * self.cfg.spacing, self.map[idx]

    def mark_hazard(self):
        """The line was lost here: remember the place (slower here on the next laps)."""
        if self.ready and all(abs(int(self.position) - h) > 10 for h in self.hazards):
            self.hazards.append(int(self.position))

    def hazard_ahead(self, distance: float) -> bool:
        """Was the line lost here before, within the next `distance` meters?"""
        if not self.ready or not self.hazards:
            return False
        L, k = len(self.map), int(distance / self.cfg.spacing)
        return any(0 <= (h - int(self.position)) % L <= k for h in self.hazards)

    # ------------------------------------------------------------ save/load
    def save(self, folder: Path = None) -> Path:
        """Write the map to maps/<name>.json."""
        folder = Path(folder or MAPS_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}.json"
        path.write_text(json.dumps({
            "name": self.name, "spacing": self.cfg.spacing, "speed_scale": self.cfg.speed_scale,
            "lap_length_m": round(self.lap_length, 2), "learned": time.strftime("%Y-%m-%d %H:%M"),
            "profile": [round(float(v), 4) for v in self.map], "hazards": self.hazards}, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, name: str, folder: Path = None):
        """Read a saved map, or None if there is none."""
        path = Path(folder or MAPS_DIR) / f"{name}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        memory = cls(name, MemoryConfig(spacing=data["spacing"], speed_scale=data["speed_scale"]))
        memory.map = np.array(data["profile"])
        memory.hazards = [int(h) for h in data.get("hazards", [])]
        memory.localized = False   # where we are on the map is found while driving
        memory.learning = False
        return memory

"""Track model: centerline geometry, car-to-track projection and top-down rendering.

A track is defined in a JSON file by a list of control points (meters).
The centerline is a closed Catmull-Rom spline through those points,
resampled at a fixed spacing. The track has two lanes: the dashed middle
line is the centerline, and the solid boundaries are at +-width/2.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sim.config import RenderConfig

TRACKS_DIR = Path(__file__).parent / "tracks"

# Track styles. Colors are BGR.
#   kind "paper": a printed sheet with painted lines, floor visible around it
#   kind "mat":   a racing mat with red/white kerbs along the edges
WHITE_STYLE = {
    "kind": "paper",
    "floor": (62, 66, 74),
    "surface": (232, 234, 234),
    "boundary": (25, 25, 25),
    "middle": (25, 25, 25),
}
BLACK_STYLE = {
    "kind": "mat",
    "floor": (0, 120, 235),      # orange border area
    "surface": (30, 30, 32),
    "boundary": (235, 235, 235),
    "middle": (235, 235, 235),
    "kerb_a": (40, 40, 220),     # red
    "kerb_b": (235, 235, 235),   # white
}
PINK_STYLE = {                   # pink sheet with white lines
    "kind": "paper",
    "floor": (62, 66, 74),
    "surface": (185, 135, 245),
    "boundary": (245, 245, 245),
    "middle": (245, 245, 245),
}
PINK_LINES_STYLE = {             # white sheet with pink lines
    "kind": "paper",
    "floor": (62, 66, 74),
    "surface": (232, 234, 234),
    "boundary": (150, 60, 235),
    "middle": (150, 60, 235),
}
PINK_MAT_STYLE = {               # the real class mat: pink with black lines
    "kind": "paper",
    "floor": (62, 66, 74),
    "surface": (170, 120, 235),
    "boundary": (25, 25, 25),
    "middle": (25, 25, 25),
}
STYLES = {
    "white": WHITE_STYLE,
    "pink_mat": PINK_MAT_STYLE,
    "black": BLACK_STYLE,
    "pink": PINK_STYLE,
    "pink_lines": PINK_LINES_STYLE,
}


@dataclass
class Obstacle:
    x: float
    y: float
    size: float
    color: tuple


@dataclass
class TrackPosition:
    index: int          # index of the nearest centerline sample
    distance: float     # distance along the centerline from the start line [m]
    offset: float       # signed lateral offset from the middle line, left is positive [m]
    heading: float      # direction of the centerline at that point [rad]


def _catmull_rom_closed(points: np.ndarray, samples_per_segment: int = 50) -> np.ndarray:
    """Return a dense closed curve passing through all control points."""
    n = len(points)
    curve = []
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)[:, None]
    for i in range(n):
        p0, p1, p2, p3 = points[(i - 1) % n], points[i], points[(i + 1) % n], points[(i + 2) % n]
        segment = 0.5 * (
            2 * p1
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3
        )
        curve.append(segment)
    return np.vstack(curve)


def _resample_closed(curve: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a closed curve so that consecutive points are `spacing` meters apart."""
    closed = np.vstack([curve, curve[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = cumulative[-1]
    targets = np.arange(0.0, total, spacing)
    x = np.interp(targets, cumulative, closed[:, 0])
    y = np.interp(targets, cumulative, closed[:, 1])
    return np.column_stack([x, y])


class Track:
    SPACING = 0.005  # distance between centerline samples [m]

    def __init__(self, name: str, width: float, control_points, obstacles=None):
        self.name = name
        self.width = width
        pts = np.asarray(control_points, dtype=float)
        self.centerline = _resample_closed(_catmull_rom_closed(pts), self.SPACING)

        nxt = np.roll(self.centerline, -1, axis=0)
        prv = np.roll(self.centerline, 1, axis=0)
        tangent = nxt - prv
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangent = tangent
        self.normal_left = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        self.heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        self.length = len(self.centerline) * self.SPACING

        # Signed curvature (positive = turning left), used for ground truth and tests
        dh = np.angle(np.exp(1j * (np.roll(self.heading, -1) - np.roll(self.heading, 1))))
        self.curvature = dh / (2 * self.SPACING)

        self.obstacles = [self._make_obstacle(o) for o in (obstacles or [])]

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, name: str) -> "Track":
        path = Path(name)
        if not path.suffix:
            path = TRACKS_DIR / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        track = cls(data["name"], data["width"], data["points"], data.get("obstacles"))
        track.points = data["points"]
        return track

    @staticmethod
    def available() -> list:
        return sorted(p.stem for p in TRACKS_DIR.glob("*.json"))

    def save(self, path=None, points=None, obstacles=None) -> Path:
        """Save the track as JSON (by default in sim/tracks/<name>.json)."""
        path = Path(path) if path else TRACKS_DIR / f"{self.name}.json"
        data = {"name": self.name, "width": self.width,
                "points": [[round(float(x), 3), round(float(y), 3)] for x, y in points],
                "obstacles": obstacles or []}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def _make_obstacle(self, spec: dict) -> Obstacle:
        i = int(spec["at"] * len(self.centerline)) % len(self.centerline)
        x, y = self.centerline[i] + spec.get("offset", 0.0) * self.normal_left[i]
        return Obstacle(float(x), float(y), spec.get("size", 0.04), tuple(spec.get("color", (0, 90, 255))))

    # ---------------------------------------------------------------- geometry
    @property
    def boundaries(self):
        half = self.width / 2
        return (self.centerline + half * self.normal_left,
                self.centerline - half * self.normal_left)

    def start_pose(self):
        x, y = self.centerline[0]
        return float(x), float(y), float(self.heading[0])

    def locate(self, x: float, y: float, hint: int = None) -> TrackPosition:
        """Project a world point onto the centerline."""
        n = len(self.centerline)
        if hint is None:
            idx = np.arange(n)
        else:  # search only near the previous position (faster, avoids jumping between close segments)
            idx = np.arange(hint - 60, hint + 61) % n
        d = self.centerline[idx] - (x, y)
        i = int(idx[np.argmin(np.einsum("ij,ij->i", d, d))])
        rel = np.array([x, y]) - self.centerline[i]
        offset = float(rel @ self.normal_left[i])
        return TrackPosition(i, i * self.SPACING, offset, float(self.heading[i]))

    # Rules every track must follow (see docs/how-to-add-a-track.md)
    MIN_POINTS = 4
    MIN_RADIUS = 0.20       # tightest curve allowed [m]; tighter folds the inner boundary over itself
    MIN_CLEARANCE = 0.45    # distance between two parts of the track [m]; closer and the lines touch
    MIN_LENGTH = 2.0        # shortest track [m]

    @classmethod
    def validate_points(cls, points, width: float = 0.30) -> list:
        """Check a track before it is used. Returns a list of problems (empty = the track is OK)."""
        if len(points) < cls.MIN_POINTS:
            return [f"Need at least {cls.MIN_POINTS} points (have {len(points)})"]
        problems = []
        track = cls("check", width, points)
        if track.length < cls.MIN_LENGTH:
            problems.append(f"Track too short: {track.length:.1f} m (min {cls.MIN_LENGTH} m)")
        if track.min_radius() < cls.MIN_RADIUS:
            problems.append(f"Curve too tight: radius {track.min_radius() * 100:.0f} cm "
                            f"(min {cls.MIN_RADIUS * 100:.0f} cm) - spread the points out")
        if track.min_clearance() < cls.MIN_CLEARANCE:
            problems.append(f"Two parts of the track are too close: {track.min_clearance() * 100:.0f} cm "
                            f"(min {cls.MIN_CLEARANCE * 100:.0f} cm) - or the track crosses itself")
        return problems

    def tightest_point(self):
        """(x, y) of the tightest curve, for showing the user where the problem is."""
        i = int(np.argmax(np.abs(self.curvature)))
        return tuple(self.centerline[i])

    def min_radius(self) -> float:
        return float(1.0 / max(np.abs(self.curvature).max(), 1e-9))

    def min_clearance(self) -> float:
        """Smallest distance between two parts of the centerline that are not neighbors."""
        pts = self.centerline[::4]
        n = len(pts)
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        along = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
        along = np.minimum(along, n - along) * self.SPACING * 4
        d[along < 2 * self.width] = np.inf
        return float(d.min())

    # --------------------------------------------------------------- rendering
    def render(self, style: str, cfg: RenderConfig):
        """Draw the track from above. Returns (texture, origin) where origin maps world -> pixels."""
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        colors = STYLES[style]
        ppm = cfg.pixels_per_meter
        margin = self.width
        x0, y0 = self.centerline.min(axis=0) - margin
        x1, y1 = self.centerline.max(axis=0) + margin
        w, h = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
        tex = np.empty((h, w, 3), np.uint8)
        tex[:] = colors["floor"]

        def px(points):
            p = np.column_stack([(points[:, 0] - x0) * ppm, (y1 - points[:, 1]) * ppm])
            return np.round(p * 16).astype(np.int32)  # 4 bits of sub-pixel precision

        def band(points, width_m, color):
            cv2.polylines(tex, [px(points)], True, color, max(1, int(width_m * ppm)), cv2.LINE_AA, shift=4)

        def dashed(points, width_m, color_a, color_b=None, dash=cfg.dash_length, gap=cfg.dash_gap):
            s = np.arange(len(points)) * self.SPACING
            phase = (s % (dash + gap)) < dash
            for on, color in ((True, color_a), (False, color_b)):
                if color is None:
                    continue
                mask = phase if on else ~phase
                edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
                for a, b in zip(edges[::2], edges[1::2]):
                    seg = points[a:b + 1]
                    if len(seg) > 1:
                        cv2.polylines(tex, [px(seg)], False, color, max(1, int(width_m * ppm)), cv2.LINE_AA, shift=4)

        left, right = self.boundaries
        if colors["kind"] == "paper":
            band(self.centerline, self.width + 2 * cfg.paper_margin, colors["surface"])
            band(left, cfg.line_width, colors["boundary"])
            band(right, cfg.line_width, colors["boundary"])
        else:
            kerb = 0.015
            band(self.centerline, self.width + 2 * kerb, colors["kerb_b"])
            for side, sign in ((left, 1), (right, -1)):
                kerb_line = self.centerline + sign * (self.width / 2 + kerb / 2) * self.normal_left
                dashed(kerb_line, kerb, colors["kerb_a"], colors["kerb_b"], dash=0.025, gap=0.025)
            band(self.centerline, self.width, colors["surface"])
        dashed(self.centerline, cfg.line_width, colors["middle"])

        for ob in self.obstacles:
            c = np.array([[(ob.x - x0) * ppm, (y1 - ob.y) * ppm]])
            half = ob.size * ppm / 2
            cv2.rectangle(tex, tuple((c[0] - half).astype(int)), tuple((c[0] + half).astype(int)), ob.color, -1)

        return tex, (x0, y1, ppm)

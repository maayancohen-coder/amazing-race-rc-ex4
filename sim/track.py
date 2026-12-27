"""Track model: centerline geometry, car-to-track projection and top-down rendering.

A track is defined in a JSON file by a list of control points (meters).
The centerline is a closed Catmull-Rom spline through those points,
resampled at a fixed spacing. The track has two lanes: the dashed middle
line is the centerline, and the solid boundaries are at +-width/2.
"""

import json
from dataclasses import dataclass, replace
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
CLASS_MAT_STYLE = {              # the same mat with the colors measured in the real car's video
    "kind": "board",             # the whole board has one color, also between the roads
    "floor": (101, 110, 115),    # grey floor tiles
    "surface": (136, 107, 187),
    "boundary": (50, 30, 48),    # black marker, a little purple
    "middle": (46, 26, 44),
}
STYLES = {
    "white": WHITE_STYLE,
    "pink_mat": PINK_MAT_STYLE,
    "class_mat": CLASS_MAT_STYLE,
    "black": BLACK_STYLE,
    "pink": PINK_STYLE,
    "pink_lines": PINK_LINES_STYLE,
}


@dataclass
class Obstacle:
    """A box on the track: its place, size [m] and color."""

    x: float
    y: float
    size: float
    color: tuple


@dataclass
class TrackPosition:
    """Where a point is, measured along the track."""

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
    """A closed track: middle line, boundaries, obstacles, and its painted picture."""

    SPACING = 0.005  # distance between centerline samples [m]

    def __init__(self, name: str, width: float, control_points, obstacles=None):
        """`control_points` are joined by a smooth closed curve, sampled every SPACING meters."""
        self.name = name
        self.width = width
        self.board, self.best_style, self.paint, self.photo, self.half_widths = None, None, {}, None, None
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
        """Read a track by its name (sim/tracks/<name>.json) or from a file."""
        path = Path(name)
        if not path.suffix:
            path = TRACKS_DIR / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        track = cls(data["name"], data["width"], data["points"], data.get("obstacles"))
        track.points = data["points"]
        track.board = data.get("mat")               # the board the track is drawn on: x0, y0, x1, y1 [m]
        track.best_style = data.get("style")        # the colors that belong to this track
        track.photo = data.get("photo")             # a picture of the board from above, used as its surface
        if "half_widths" in data:                   # a hand-drawn road: the distance to each line changes on the way
            at = np.arange(len(track.centerline)) / len(track.centerline)
            track.half_widths = {
                side: np.interp(at, np.arange(len(v)) / len(v), v, period=1.0)
                for side, v in data["half_widths"].items()}
        track.paint = data.get("paint", {})         # line width, dash length... of this track (RenderConfig names)
        return track

    @staticmethod
    def available() -> list:
        """The names of all the tracks in sim/tracks."""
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
        """An obstacle from its JSON: `at` = part of the lap (0..1), `offset` = meters to the left of the middle line."""
        i = int(spec["at"] * len(self.centerline)) % len(self.centerline)
        x, y = self.centerline[i] + spec.get("offset", 0.0) * self.normal_left[i]
        return Obstacle(float(x), float(y), spec.get("size", 0.04), tuple(spec.get("color", (0, 90, 255))))

    # ---------------------------------------------------------------- geometry
    @property
    def boundaries(self):
        """The left and the right solid line, as two lists of points [m]."""
        if self.half_widths is not None:
            left, right = self.half_widths["left"][:, None], self.half_widths["right"][:, None]
        else:
            left = right = self.width / 2
        return (self.centerline + left * self.normal_left,
                self.centerline - right * self.normal_left)

    def half_width_at(self, index: int, offset: float) -> float:
        """Distance from the middle line to the solid line on the car's side (offset > 0 = left) [m]."""
        if self.half_widths is None:
            return self.width / 2
        return float(self.half_widths["left" if offset > 0 else "right"][index])

    def start_pose(self):
        """(x, y, heading) of the start line."""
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

    @property
    def mat(self):
        """The rectangle of the mat [m]: the board of the track, or the track with a margin."""
        if self.board:
            return tuple(self.board)
        margin = self.width / 2 + 0.06
        return (*(self.centerline.min(axis=0) - margin), *(self.centerline.max(axis=0) + margin))

    # Rules every track must follow (see docs/how-to-add-a-track.md)
    # (for a road 30 cm wide; for another width the radius and the distance change in proportion)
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
        radius, clearance = cls.MIN_RADIUS * width / 0.30, cls.MIN_CLEARANCE * width / 0.30
        if track.min_radius() < radius:
            problems.append(f"Curve too tight: radius {track.min_radius() * 100:.0f} cm "
                            f"(min {radius * 100:.0f} cm) - spread the points out")
        if track.min_clearance() < clearance:
            problems.append(f"Two parts of the track are too close: {track.min_clearance() * 100:.0f} cm "
                            f"(min {clearance * 100:.0f} cm) - or the track crosses itself")
        return problems

    def tightest_point(self):
        """(x, y) of the tightest curve, for showing the user where the problem is."""
        i = int(np.argmax(np.abs(self.curvature)))
        return tuple(self.centerline[i])

    def min_radius(self) -> float:
        """The radius of the tightest curve [m]."""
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
        if self.paint:
            cfg = replace(cfg, **self.paint)
        ppm = cfg.pixels_per_meter
        margin = self.width
        x0, y0 = self.centerline.min(axis=0) - margin
        x1, y1 = self.centerline.max(axis=0) + margin
        board = colors["kind"] == "board"
        if board:                                   # some floor around the board, with its tiles
            mx0, my0, mx1, my1 = self.mat
            x0, y0, x1, y1 = mx0 - 0.5, my0 - 0.5, mx1 + 0.5, my1 + 0.5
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
        middle = self.centerline
        if cfg.wobble:                              # drawn by hand: the lines are not perfectly smooth
            rng = np.random.default_rng(3)
            left, right, middle = (line + self._wander(rng, cfg.wobble)[:, None] * self.normal_left
                                   for line in (left, right, middle))
        if board:
            photo = self._load_photo(colors)
            self._draw_board(tex, px, colors, (mx0, my0, mx1, my1), (x0, y0, x1, y1), ppm, photo)
            if photo is not None:                   # the lines are in the photo
                return tex, (x0, y1, ppm)
            band(left, cfg.line_width, colors["boundary"])
            band(right, cfg.line_width, colors["boundary"])
        elif colors["kind"] == "paper":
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
        dashed(middle, cfg.line_width, colors["middle"])

        for ob in self.obstacles:
            c = np.array([[(ob.x - x0) * ppm, (y1 - ob.y) * ppm]])
            half = ob.size * ppm / 2
            cv2.rectangle(tex, tuple((c[0] - half).astype(int)), tuple((c[0] + half).astype(int)), ob.color, -1)

        return tex, (x0, y1, ppm)

    def _wander(self, rng, size: float) -> np.ndarray:
        """A smooth random line (one value per centerline sample) that closes on itself, `size` meters strong."""
        n = len(self.centerline)
        s = np.arange(n) / n * 2 * np.pi
        total = np.zeros(n)
        for k in range(3, 22):
            total += rng.normal() / np.sqrt(k) * np.sin(k * s + rng.uniform(0, 2 * np.pi))
        return total / total.std() * size

    def _load_photo(self, colors):
        """The photo of the board, with its colors changed to the ones the car's camera sees."""
        if not self.photo:
            return None
        image = cv2.imread(str(TRACKS_DIR / self.photo))
        if image is None:
            return None
        image = cv2.GaussianBlur(image, (0, 0), 2.5)        # the ribs of the board (1 mm) cut the ink into stripes
        paper = np.median(image[::7, ::7].reshape(-1, 3), axis=0)
        ink = np.percentile(image[::3, ::3].reshape(-1, 3), 1, axis=0)
        dark, light = np.array(colors["boundary"], float), np.array(colors["surface"], float)
        # 0 = ink, 1 = paper. The limits remove the glare on the ink and the fine ribs of the board, which the phone
        # sees and the car's camera does not.
        level = lambda i, p: np.clip(((np.arange(256) - i) / (p - i) - 0.30) / 0.50, 0, 1)
        tables = [d + level(i, p) * (s - d)
                  for i, p, d, s in zip(ink, paper, dark, light)]
        return cv2.LUT(image, np.array(tables).T.reshape(256, 1, 3).astype(np.uint8))

    @staticmethod
    def _draw_board(tex, px, colors, mat, area, ppm, photo=None):
        """Floor tiles, the board with its uneven color, the arrow sign and the marks near the corners."""
        rng = np.random.default_rng(5)
        h, w = tex.shape[:2]
        x0, y0, x1, y1 = area
        spots = cv2.resize(rng.normal(0, 1, (h // 40 + 2, w // 40 + 2)).astype(np.float32), (w, h),
                           interpolation=cv2.INTER_CUBIC)
        tex[:] = np.clip(tex + spots[..., None] * 3, 0, 255).astype(np.uint8)
        for x in np.arange(np.ceil((x0 + 0.13) / 0.6) * 0.6 - 0.13, x1, 0.6):
            cv2.polylines(tex, [px(np.array([[x, y0], [x + 0.02, y1]]))], False, (66, 72, 76), 3, cv2.LINE_AA, shift=4)
        for y in np.arange(np.ceil((y0 + 0.21) / 0.6) * 0.6 - 0.21, y1, 0.6):
            cv2.polylines(tex, [px(np.array([[x0, y], [x1, y + 0.02]]))], False, (66, 72, 76), 3, cv2.LINE_AA, shift=4)
        mx0, my0, mx1, my1 = mat
        corners = px(np.array([[mx0, my0], [mx1, my0], [mx1, my1], [mx0, my1]]))
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [corners], 255, cv2.LINE_AA, shift=4)
        shadow = cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5), np.uint8)), (15, 15), 0)
        tex[:] = (tex * (1 - 0.35 * (shadow / 255.0))[..., None]).astype(np.uint8)
        surface = np.clip(np.array(colors["surface"]) + spots[..., None] * 2, 0, 255).astype(np.uint8)
        cv2.copyTo(surface, mask, tex)
        if photo is not None:
            ph, pw = photo.shape[:2]
            move = cv2.getPerspectiveTransform(np.float32([[0, ph], [pw, ph], [pw, 0], [0, 0]]),
                                               (corners.reshape(4, 2) / 16).astype(np.float32))
            cv2.copyTo(cv2.warpPerspective(photo, move, (w, h), flags=cv2.INTER_AREA), mask, tex)
            return
        # the red arrow sign on the right edge, between the two hairpins, and a scribble in two corners
        ww, hh = mx1 - mx0, my1 - my0
        cx, cy = mx0 + 0.86 * ww, my0 + 0.5 * hh
        dot = lambda x, y, r, c: cv2.circle(tex, tuple(int(v) for v in px(np.array([[x, y]]))[0]), int(r * ppm * 16), c,
                                            -1, cv2.LINE_AA, shift=4)
        cv2.polylines(tex, [px(np.array([[cx, cy], [cx + 0.075, cy - 0.01]]))], False, (40, 26, 36), int(0.007 * ppm), cv2.LINE_AA, shift=4)
        dot(cx, cy, 0.026, (40, 26, 36))
        dot(cx, cy, 0.0235, (58, 42, 176))
        dot(cx, cy, 0.017, (140, 112, 192))
        arrow = np.array([[cx - .011, cy], [cx + .001, cy + .010], [cx + .001, cy + .004], [cx + .011, cy + .004],
                          [cx + .011, cy - .004], [cx + .001, cy - .004], [cx + .001, cy - .010]])
        cv2.fillPoly(tex, [px(arrow)], (40, 26, 36), cv2.LINE_AA, shift=4)
        for x, y in ((mx0 + 0.94 * ww, my0 + 0.965 * hh), (mx0 + 0.94 * ww, my0 + 0.03 * hh)):
            t = np.linspace(0, 9, 40)
            mark = np.column_stack([x + 0.008 * np.cos(2.3 * t) + 0.0015 * t - 0.007, y + 0.009 * np.sin(3.1 * t)])
            cv2.polylines(tex, [px(mark)], False, colors["boundary"], 2, cv2.LINE_AA, shift=4)

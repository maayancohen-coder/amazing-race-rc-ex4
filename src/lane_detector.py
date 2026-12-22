"""Lane detection: find the dashed middle line and the solid track boundaries in an FPV frame.

Works on any track colors without changing settings: dark lines on white paper,
white lines on a black mat, white lines on pink paper, pink lines on white paper...
The color of the road in front of the car is measured, and every pixel is scored
by how different its color is from the road (color distance in the Lab color space,
so a change in hue counts, not only a change in brightness). Painted lines come out
bright in that "distance image" whatever their color.

Pipeline (per frame):
  1. resize to a fixed working width, keep only the region below the horizon (ROI)
  2. measure the road color and build the color-distance image
  3. extract thin painted lines with a morphological top-hat filter
     (large areas that differ from the road, such as the floor or the mat border, are removed)
  4. find the top edge of the track surface (the mat) and drop line pixels above it (#25)
  5. split the line pixels into blobs: short blobs = dashes, long thin blobs = solid lines;
     drop "dashes" that are the broken far end of a solid line (#25)
  6. chain the dashes from the bottom of the image upwards -> the middle line
  7. fit a curve x = f(y) through the chain; fall back to the boundaries if dashes are missing
All positions in the result are in pixels of the ORIGINAL frame.
"""

from collections import deque
from math import hypot
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    work_width: int = 424            # frames are resized to this width for processing
    roi_top: float = 0.52            # top of the region of interest, as a fraction of image height
    line_kernel: int = 21            # top-hat kernel size [px at work width]; wider than a line, narrower than the floor
    min_contrast: int = 35           # minimum color distance between a line and the road
    dash_max_length: int = 50        # blobs longer than this are not dashes [px]
    solid_min_length: int = 55       # blobs at least this long and thin are solid lines [px]
    max_link_gap: int = 100          # max vertical gap between two consecutive dashes [px]
    reference_row: float = 0.92      # row where the car's lateral offset is measured
    lookahead_row: float = 0.66      # row used to anticipate the upcoming curve
    horizon_band: float = 0.08       # ignore dashes in this top part of the ROI (far clutter near the horizon)
    max_ring_distance: int = 45      # dashes are surrounded by road color; kerbs are surrounded by other colors
    # OFF THE TRACK: the color of the track surface is learned in the first frames. If the surface
    # in front of the car is a different color (the floor next to the mat), the car has left the
    # track: lines seen there (floor tile seams, cables) are NOT the middle line.
    off_track_distance: float = 25.0 # color difference from the learned track surface that means "off the track"
    off_track_frames: int = 3        # frames in a row before the car counts as off the track
    learn_frames: int = 8            # confident frames used to learn the track surface color
    # REAL MAT (#25): the camera is low, the mat is only the bottom of the picture, and the middle-line
    # tape is glossy (it reflects the ceiling lights and looks grey, not black).
    mat_edge: bool = True            # ignore line pixels above the top edge of the track surface
    surface_distance: int = 30       # color distance that still counts as track surface (for the mat edge)
    mat_edge_margin: int = 2         # [px] below the edge
    chroma_drop_gain: float = 0.0    # colored road (pink): a loss of the road's color counts as a line. OFF:
                                     # no gain on the real run, worse in the simulator (docs/simulation-review.md)
    min_road_chroma: float = 20.0    # the road counts as colored above this Lab chroma
    solid_extension: float = 20.0    # [px] a dash this close beyond the far end of a solid line, and ...
    solid_extension_px: float = 3.0  # ... this close to its direction, is a piece of that line, not a dash
    # LINE ACROSS THE PICTURE (sharp curves on the real mat, results/real_20261221_235038): seen from the side a
    # near dash is long, the next dash is beside it and not above it, and the far solid line breaks into pieces.
    history_frames: int = 3          # number of preceding frames for geometric agreement
    sideways: bool = True            # handle dashes that run across the picture
    near_dash_ratio: float = 0.9     # a blob in the lower part may be a dash up to this length x its row
    piece_gap: float = 4.0           # sideways pieces this close, end to end, are one line [px]
    way_frames: int = 12             # a flat line keeps the last known direction this many frames
    steep_ratio: float = 2.0         # |dx| > this x |dy|: the middle line runs across the picture
    # CORRIDOR (#32): the solid lines are the limits of the track. The middle line the car follows must be
    # reachable from the car WITHOUT crossing a solid line: dashes beyond a solid line belong to another part
    # of the track (the car "cut" toward the far part of a U-turn: real run 2026-12-22 01:29, frames 3100, 4075)
    corridor: bool = True
    wall_width: int = 3              # [px] thickness of a solid line when checking whether a link crosses it
    wall_min_length: float = 0.3     # a solid line is a wall if it reaches the picture's edge or is this long (x width):
                                     # a middle-line dash seen sideways can look like a short solid piece (run 01:29, 3110)


@dataclass
class LaneResult:
    track_type: str = "unknown"      # "white" or "black"
    found: bool = False              # a middle line estimate exists
    confidence: float = 0.0          # 0..1
    source: str = "none"             # "dashes", "boundaries" or "none"
    dashes: list = field(default_factory=list)        # dash centers in the chain [(x, y)]
    middle_curve: list = field(default_factory=list)  # points along the fitted middle line [(x, y)]
    left_boundary: list = field(default_factory=list)
    right_boundary: list = field(default_factory=list)
    offset: float = 0.0              # middle line x at the reference row, -1 (left edge) .. +1 (right edge)
    lookahead: float = 0.0           # middle line x at the lookahead row, same scale
    heading: float = 0.0             # lookahead - offset: >0 the line goes to the right ahead of the car
    far: float = 0.0                 # FAR SENSOR: x of the farthest visible point of the middle line, same scale
    far_distance: float = 0.0        # how far up the image that point is: 0 = at the car, 1 = at the horizon
    far_y: int = 0                   # row of that point in the frame (for drawing)
    frame_w: int = 0                 # size of the analysed frame (to turn pixels into meters, src/horizon.py)
    frame_h: int = 0
    road_uniformity: float = 0.0     # how uniform the road surface in front of the car is (0..1)
    on_track: bool = True            # False: the surface in front of the car is not the track (e.g. the floor)
    reference_y: int = 0
    lookahead_y: int = 0


class LaneDetector:
    def __init__(self, cfg: DetectorConfig = None):
        self.cfg = cfg or DetectorConfig()
        self.reset()

    def reset(self):
        """Forget everything learned (call it when the car is put on a new track)."""
        self._history = deque(maxlen=1 + self.cfg.history_frames)  # measured dashes only, one entry per frame
        self._prev_x = None   # last middle-line x at the reference row (work coordinates)
        self._road_color = None   # smoothed Lab color of the road surface
        self._raw_road = None     # this frame's road color (not smoothed)
        self._track_type = None   # track type stays the same unless the new type is seen for a while
        self._type_streak = 0
        self._track_color = None  # learned Lab color of the track surface
        self._learned = 0         # confident frames that went into _track_color
        self._off_streak = 0      # frames in a row with a surface that is not the track
        self._way, self._way_age = 0.0, 0   # side the line went to in the last frames (see _remember_way)
        self._axis = {}           # dash -> (unit vector along it, pointing away from the car, length)
        self._mat_top = None      # top edge of the track surface per column (work coordinates, ROI rows)
        self._walls = None        # the solid lines of this frame as a mask (corridor check, #32)

    # ------------------------------------------------------------------ public
    def detect(self, frame: np.ndarray) -> LaneResult:
        cfg = self.cfg
        h0, w0 = frame.shape[:2]
        scale = cfg.work_width / w0
        W, H = cfg.work_width, int(round(h0 * scale))
        small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        top = int(H * cfg.roi_top)
        roi = small[top:]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        road = self._measure_road_color(lab, W)
        distance = self._color_distance(lab, road)
        distance = self._add_chroma_drop(distance, lab, road)

        result = LaneResult()
        self._history.append(())  # age even on missing or ambiguous frames
        fit_quality = 1.0
        if self._off_track():
            # the floor next to the track: whatever lines are there, they are not our middle line
            self._history.clear()
            self._way = 0.0
            result.on_track = False
            result.track_type = self._track_type or "unknown"
            self._prev_x = None
            return result
        result.track_type = self._stable_track_type(self._classify_track(road))
        mask = self._line_mask(distance)
        self._mat_top = self._surface_top(distance, mask)
        if self._mat_top is not None:
            rows = np.arange(mask.shape[0])[:, None]
            mask[rows < self._mat_top[None, :] + cfg.mat_edge_margin] = 0   # above the mat: not our lines

        dashes, solids = self._blobs(mask, distance)
        dashes = self._drop_solid_pieces(dashes, solids)
        dashes = self._drop_line_pieces(dashes, solids)
        self._walls = self._wall_mask(solids, mask.shape)
        ref_y = int(H * cfg.reference_row) - top
        look_y = int(H * cfg.lookahead_row) - top
        chain = self._chain(dashes, ref_y)

        left, right = self._split_boundaries(solids, chain, W)
        fit, source = self._fit_middle(chain, left, right)

        def to_frame(points):
            return [(float(x / scale), float((y + top) / scale)) for x, y in points]

        result.dashes = to_frame([(d[0], d[1]) for d in chain])
        result.left_boundary = to_frame(left)
        result.right_boundary = to_frame(right)
        result.reference_y = int((ref_y + top) / scale)
        result.lookahead_y = int((look_y + top) / scale)

        if fit is None:
            self._prev_x = None
            self._remember_way(0)
            return result

        # (when the chain reaches the lookahead row, the normal rules below are better: they do not look too far)
        across = source == "dashes" and self._across(chain) and min(c[1] for c in chain) > look_y
        if across:
            x_ref, x_look, path = self._follow_across(chain, ref_y, W)
            if self._crosses_wall(path[-2], path[-1]):
                path, x_look = path[:-1], float(path[-2][0])   # the guess ahead is behind a solid line
            result.middle_curve = to_frame(path)
        elif source == "dashes" and len(chain) >= 3 and not self._goes_up(chain):
            # the line bends sideways (U-turn): x = f(y) does not describe it, follow the chain itself
            x_ref, x_look, path = self._follow_chain(chain, ref_y, look_y)
            result.middle_curve = to_frame(path)
        else:
            y_min = min([p[1] for p in chain] + [look_y]) if chain else look_y
            ys = np.linspace(y_min, roi.shape[0] - 1, 25)
            rows = np.r_[ys, ref_y, look_y]
            xs, fit_quality = self._project(fit, rows, chain if source == "dashes" else [])
            curve = self._clip_to_corridor(list(zip(xs[:-2], ys))[::-1])
            result.middle_curve = to_frame(curve)
            x_ref, x_look = xs[-2:]
            if curve and curve[-1][1] > look_y + 1:
                x_look = curve[-1][0]             # the line ends at a solid line before the lookahead row
        x_ref, x_look = np.clip([x_ref, x_look], 0, W - 1)
        result.offset = float((x_ref - W / 2) / (W / 2))
        result.lookahead = float((x_look - W / 2) / (W / 2))
        result.heading = result.lookahead - result.offset
        if chain:
            fx, fy = chain[-1][0], chain[-1][1]
        else:
            fx, fy = x_look, look_y
        result.far = float((fx - W / 2) / (W / 2))
        result.far_distance = float(np.clip(1 - fy / roi.shape[0], 0, 1))
        result.far_y = int((fy + top) / scale)
        result.frame_w, result.frame_h = w0, h0
        result.found = True
        result.source = source
        result.road_uniformity = self._road_uniformity(distance, mask, x_ref)
        result.confidence = self._confidence(len(chain), bool(left), bool(right), source,
                                             result.road_uniformity)
        if across and len(chain) == 1 and result.road_uniformity >= 0.6:
            result.confidence = max(result.confidence, 0.45)      # one long dash also shows the direction
        result.confidence *= fit_quality
        if source == "dashes":
            _, penalty, drift = self._chain_score(chain)
            if len(chain) > 1:
                result.confidence *= max(0.4, 1 - max(0, penalty / (len(chain) - 1) - 0.33))
            if drift > 0.14 and len(chain) < 4:
                result.confidence *= 0.55
            if len(chain) >= 2 and result.confidence >= 0.6:
                self._history[-1] = tuple(chain)
        self._prev_x = x_ref if result.confidence >= 0.45 else None
        self._remember_way(result.heading if source == "dashes" and abs(result.heading) > 0.2 else 0)
        if not across:                            # learn the mat color only from the ordinary, clear view
            self._learn_track_color(result)
        return result

    # --------------------------------------------------------------- internals
    @staticmethod
    def _surface_difference(c1, c2) -> float:
        """How different two surface colors are. Brightness counts little (light and shadows change
        it along the same mat); hue counts more (pink mat vs grey floor)."""
        d = np.asarray(c1, np.float32) - np.asarray(c2, np.float32)
        return float(np.sqrt((0.4 * d[0]) ** 2 + (1.5 * d[1]) ** 2 + (1.5 * d[2]) ** 2))

    def _learn_track_color(self, result: LaneResult):
        """Learn the track surface color from confident frames; afterwards follow slow light changes."""
        if self._raw_road is None or result.confidence < 0.6 or result.road_uniformity < 0.8:
            return
        if self._learned < self.cfg.learn_frames:
            n = self._learned
            self._track_color = (self._raw_road.copy() if n == 0 else
                                 (self._track_color * n + self._raw_road) / (n + 1))
            self._learned += 1
        elif self._surface_difference(self._raw_road, self._track_color) < 0.5 * self.cfg.off_track_distance:
            self._track_color = 0.98 * self._track_color + 0.02 * self._raw_road

    def _off_track(self) -> bool:
        """True after a few frames in a row whose surface in front of the car is not the track."""
        if self._learned < self.cfg.learn_frames or self._raw_road is None:
            return False            # the track color is not known yet
        if self._surface_difference(self._raw_road, self._track_color) > self.cfg.off_track_distance:
            self._off_streak += 1
        else:
            self._off_streak = 0
        return self._off_streak >= self.cfg.off_track_frames
    def _stable_track_type(self, seen: str) -> str:
        """Change the track type only after it was seen in 10 frames in a row.

        In a sharp curve the camera can see mostly the border (orange / floor), which
        would flip a single-frame decision.
        """
        if self._track_type is None or seen == self._track_type:
            self._track_type, self._type_streak = seen, 0
        else:
            self._type_streak += 1
            if self._type_streak >= 10:
                self._track_type, self._type_streak = seen, 0
        return self._track_type

    def _measure_road_color(self, lab: np.ndarray, W: int) -> np.ndarray:
        """Median Lab color of the road right in front of the car, smoothed over time."""
        h = lab.shape[0]
        cx = self._prev_x if self._prev_x is not None else W / 2
        x0 = int(np.clip(cx - W / 8, 0, W - 1))
        x1 = int(np.clip(cx + W / 8, x0 + 1, W))
        patch = lab[h // 2:, x0:x1].reshape(-1, 3)
        color = np.median(patch, axis=0).astype(np.float32)
        self._raw_road = color
        if self._road_color is None or np.linalg.norm(color - self._road_color) > 60:
            self._road_color = color          # first frame, or a big change: take it as is
        else:
            self._road_color = 0.8 * self._road_color + 0.2 * color
        return self._road_color

    @staticmethod
    def _color_distance(lab: np.ndarray, road: np.ndarray) -> np.ndarray:
        """Per-pixel color distance from the road color (0-255)."""
        diff = lab.astype(np.float32) - road
        diff[:, :, 1:] *= 1.5   # hue differences count a bit more: a pink line on white is only a bit darker
        return np.clip(np.sqrt((diff ** 2).sum(axis=2)), 0, 255).astype(np.uint8)

    def _add_chroma_drop(self, distance: np.ndarray, lab: np.ndarray, road: np.ndarray) -> np.ndarray:
        """On a colored road (pink), any line - black, grey or glossy tape reflecting the lights - is a
        place where the road's color is missing. The plain color distance misses glossy grey tape
        (#25: tape L 70-120, chroma ~12; pink road L ~100, chroma ~26), so the loss of chroma counts too."""
        gain = self.cfg.chroma_drop_gain
        road_chroma = float(np.hypot(road[1] - 128, road[2] - 128))
        if gain <= 0 or road_chroma < self.cfg.min_road_chroma:
            return distance
        L = lab[:, :, 0].astype(np.float32)
        a = lab[:, :, 1].astype(np.float32) - 128
        b = lab[:, :, 2].astype(np.float32) - 128
        # a shadow or the dark corners of the lens make the road darker AND less colored in the same
        # proportion: compare with the chroma the road would have at this brightness
        expected = road_chroma * np.clip(L / max(float(road[0]), 1.0), 0, 1.2)
        drop = np.clip(expected - np.hypot(a, b), 0, None) * gain
        # added to the color distance (not instead of it): grey tape differs a little in brightness AND
        # in chroma; camera noise on its own stays far below the line threshold
        return np.clip(np.hypot(distance.astype(np.float32), drop), 0, 255).astype(np.uint8)

    def _surface_top(self, distance: np.ndarray, mask: np.ndarray):
        """Row of the top edge of the track surface in each column (None = no edge found).

        The surface is the road-colored area (lines included) that touches the bottom of the picture.
        Above it is the floor, a shoe, a door: whatever is dark there is not a line of the track."""
        if not self.cfg.mat_edge:
            return None
        H, W = distance.shape
        surface = ((distance < self.cfg.surface_distance) | (mask > 0)).astype(np.uint8)
        surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(surface, connectivity=4)
        keep = np.zeros_like(surface)
        for i in range(1, n):
            if stats[i, 1] + stats[i, 3] >= H - 2 and stats[i, 4] > 0.05 * H * W:
                keep[labels == i] = 1
        if not keep.any():
            return None
        top = np.where(keep.any(axis=0), keep.argmax(axis=0), H).astype(np.float32)
        # a narrow notch in the edge (a line or a shadow at the edge) should not cut the surface
        return cv2.erode(top.reshape(1, -1), np.ones((1, 9), np.uint8)).ravel()

    def _drop_solid_pieces(self, dashes, solids):
        """Remove dashes that continue a solid line: far away a thin line breaks into short pieces
        that look like dashes (#25, frame 198: the far part of the right boundary).

        Only right beyond the line's far end: in perspective every line points to the vanishing point,
        so a longer reach would also remove the real dashes up there."""
        reach, width = self.cfg.solid_extension, self.cfg.solid_extension_px
        if not dashes or not solids or reach <= 0:
            return dashes
        ends = []
        for pts in solids:
            p = np.asarray(pts, np.float32)
            far = p[p[:, 1] <= np.percentile(p[:, 1], 40)]          # the far part of the line (top)
            if len(far) < 5:
                continue
            vx, vy, _, _ = cv2.fitLine(far, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            if vy > 0:
                vx, vy = -vx, -vy                                   # point away from the car (up)
            tip = far[np.argmax(far[:, 0] * vx + far[:, 1] * vy)]   # the farthest point along that direction
            ends.append((tip, vx, vy))
        kept = []
        for d in dashes:
            piece = False
            for tip, vx, vy in ends:
                dx, dy = d[0] - tip[0], d[1] - tip[1]
                along = dx * vx + dy * vy                            # > 0: beyond the far end
                if 0 < along <= reach and abs(dx * vy - dy * vx) <= width:
                    piece = True
                    break
            if not piece:
                kept.append(d)
        return kept

    def _drop_line_pieces(self, dashes, solids):
        """Remove a long "dash" that is really a piece of a solid line broken by a reflection: the solid line
        goes on right at its end, in the same direction. Between two dashes the gap is much bigger."""
        if not self.cfg.sideways or not solids:
            return dashes
        points = np.vstack([np.asarray(p, np.float32) for p in solids])
        kept = []
        for d in dashes:
            axis, length = self._axis.get(d, (None, 0.0))
            if axis is not None and length >= 14:
                v = points - np.array(d[:2])
                gap = np.abs(v @ axis) - length / 2
                beside = np.abs(v[:, 0] * axis[1] - v[:, 1] * axis[0])
                if np.any((gap > -3) & (gap < max(6.0, 0.35 * length)) & (beside < 4 + 0.15 * np.maximum(gap, 0))):
                    continue
            kept.append(d)
        return kept

    @staticmethod
    def _classify_track(road_lab: np.ndarray) -> str:
        """Name the track by the color of its surface (for display and logs)."""
        L, a, b = road_lab
        chroma = np.hypot(a - 128, b - 128)
        if chroma > 20:
            return "pink" if a > 145 and b < 140 else "colored"
        if L > 150:
            return "white"
        if L < 90:
            return "black"
        return "grey"

    @staticmethod
    def _road_uniformity(distance, mask, x_center) -> float:
        """Fraction of the road around the middle line (lines excluded) whose color is close to the road color.

        A real track surface is uniform; when the camera sees something else
        (the car flipped, a wall, a person) this value drops. The patch follows
        the middle line, so curves (where the border enters the image) do not lower it.
        """
        h, w = distance.shape
        x0 = int(np.clip(x_center - w / 8, 0, w - 1))
        x1 = int(np.clip(x_center + w / 8, x0 + 1, w))
        road = distance[h // 2:, x0:x1]
        free = road[mask[h // 2:, x0:x1] == 0]
        if free.size == 0:
            return 0.0
        return float(np.mean(free < 40))

    @staticmethod
    def _confidence(n_dashes, has_left, has_right, source, uniformity) -> float:
        if source == "dashes":
            base = {0: 0.0, 1: 0.2, 2: 0.45}.get(n_dashes, 0.65)
        else:
            base = 0.35
        conf = base + 0.175 * has_left + 0.175 * has_right
        if uniformity < 0.6:
            conf *= 0.3
        return float(min(1.0, conf))

    def _line_mask(self, distance: np.ndarray) -> np.ndarray:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.cfg.line_kernel, self.cfg.line_kernel))
        lines = cv2.morphologyEx(distance, cv2.MORPH_TOPHAT, k)   # thin features that differ from the road
        _, mask = cv2.threshold(lines, self.cfg.min_contrast, 255, cv2.THRESH_BINARY)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    def _blobs(self, mask: np.ndarray, distance: np.ndarray):
        """Split line pixels into dashes [(x, y, size)] and solid lines [array of points]."""
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dashes, solids = [], []
        self._axis = {}
        self._solid_pixels = []                   # (x, y, piece mask) of every solid line, for the corridor walls
        if self.cfg.sideways:
            n, labels, stats, centroids = self._join_pieces(n, labels, stats, centroids)
        min_y = self.cfg.horizon_band * mask.shape[0]
        H, W = mask.shape
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 6:
                continue
            length = max(w, h)
            near_dash = self._is_near_dash(x, w, h, centroids[i][1], H, W)
            if not near_dash and length >= self.cfg.solid_min_length and area < 0.5 * w * h + 4 * length:
                piece = labels[y:y + h, x:x + w] == i
                self._solid_pixels.append((x, y, piece))
                ys, xs = np.nonzero(piece)
                pts = np.column_stack([xs + x, ys + y])
                solids.append(pts[np.argsort(pts[:, 1])][:: max(1, len(pts) // 60)])
            elif (near_dash or length <= self.cfg.dash_max_length) and area >= 6 and min(w, h) >= 2:
                cx, cy = centroids[i]
                if cy < min_y:
                    continue
                # look at the ring of pixels around the blob: a middle-line dash sits on the road,
                # a kerb stripe sits next to red / orange (a different color than the road)
                x0, y0 = max(0, x - 4), max(0, y - 4)
                x1, y1 = min(W, x + w + 4), min(H, y + h + 4)
                ring = (labels[y0:y1, x0:x1] != i) & (mask[y0:y1, x0:x1] == 0)
                if ring.any() and distance[y0:y1, x0:x1][ring].mean() > self.cfg.max_ring_distance:
                    continue
                # right at the mat edge: a dash lies ON the road, so there is road above it too. The lower
                # edge of an object standing on the mat edge (a shoe, #25) has road only below it.
                top_edge = None if self._mat_top is None else self._mat_top[int(np.clip(cx, 0, W - 1))]
                if top_edge is not None and cy - top_edge < 20:
                    above = ring[: max(1, y - y0)]
                    if above.any() and np.median(distance[y0:y, x0:x1][above]) > self.cfg.max_ring_distance:
                        continue
                dash = (float(cx), float(cy), float(np.sqrt(area)))
                dashes.append(dash)
                if self.cfg.sideways:
                    ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
                    self._axis[dash] = self._main_axis(xs, ys)
        return dashes, solids

    def _is_near_dash(self, x, w, h, cy, H, W) -> bool:
        """A dash close to the car that lies across the picture is longer than dash_max_length. A solid line
        that long leaves the picture; a dash is seen from end to end."""
        length = max(w, h)
        return (self.cfg.sideways and length > self.cfg.dash_max_length and w > h and cy > 0.6 * H
                and length <= self.cfg.near_dash_ratio * cy and x > 1 and x + w < W - 1)

    @staticmethod
    def _main_axis(xs, ys):
        """(unit vector along the blob, length); the vector points up = away from the car."""
        pts = np.column_stack([xs, ys]).astype(np.float64)
        pts -= pts.mean(axis=0)
        _, vectors = np.linalg.eigh(pts.T @ pts)
        v = vectors[:, 1]
        if v[1] > 0:
            v = -v
        along = pts @ v
        return v, float(along.max() - along.min() + 1)

    def _join_pieces(self, n, labels, stats, centroids):
        """Join the pieces of a broken line that runs across the picture (gap much smaller than between dashes):
        many pieces = the far solid line, two or three = one dash."""
        wide = [i for i in range(1, n) if stats[i, 4] >= 3 and stats[i, 2] >= stats[i, 3]]
        wide.sort(key=lambda i: stats[i, 0])
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i

        ends = {}                                 # row of the blob at its left and right end
        for i in wide:
            x, y, w, h = stats[i, :4]
            box = labels[y:y + h, x:x + w] == i
            ends[i] = (y + np.nonzero(box[:, 0])[0].mean(), y + np.nonzero(box[:, -1])[0].mean())
        for a, i in enumerate(wide):
            right = stats[i, 0] + stats[i, 2]
            for j in wide[a + 1:]:
                gap = stats[j, 0] - right
                if gap > self.cfg.piece_gap:
                    break
                if gap >= -2 and abs(ends[j][0] - ends[i][1]) <= 2.5:
                    parent[root(j)] = root(i)
        groups = {}
        for i in wide:
            groups.setdefault(root(i), []).append(i)
        joined = [g for g in groups.values() if len(g) > 1]
        if not joined:
            return n, labels, stats, centroids
        labels, stats, centroids = labels.copy(), stats.copy(), centroids.copy()
        for g in joined:
            s = stats[g]
            x0, y0 = s[:, 0].min(), s[:, 1].min()
            x1, y1 = (s[:, 0] + s[:, 2]).max(), (s[:, 1] + s[:, 3]).max()
            area = s[:, 4].sum()
            centroids[g[0]] = (centroids[g] * s[:, 4:5]).sum(axis=0) / area
            box = labels[y0:y1, x0:x1]
            box[np.isin(box, g)] = g[0]
            stats[g, 4] = 0                       # the other pieces are gone (area 0 = skipped)
            stats[g[0]] = (x0, y0, x1 - x0, y1 - y0, area)
        return n, labels, stats, centroids

    def _project(self, fit, rows, chain):
        """Outside measured rows use a short tangent, never quadratic acceleration."""
        W = self.cfg.work_width
        raw = np.polyval(fit, rows)
        if len(chain) < 2:
            return np.clip(raw, 0, W - 1), 1.0
        x, y, _ = np.asarray(chain).T
        lo, hi = y.min(), y.max()
        error = np.mean(np.abs(np.polyval(fit, y) - x)) / W
        # Large residual or high leverage beyond the measured span: compare
        # with a line fitted to the same observations, retaining the original
        # prediction for the reliability penalty.
        tangent_fit = fit
        outside = max(0, lo - rows[-1], rows[-1] - hi)
        if fit[0] and (error > 0.035 or outside > 0.5 * (hi - lo)):
            linear = np.r_[0., np.polyfit(y, x, 1)]
            if error > 0.035 or abs(raw[-1] - np.polyval(linear, rows[-1])) > 0.10 * W:
                tangent_fit = linear
                if error > 0.035:
                    fit = linear
        quality = 1 / (1 + 12 * error)
        edge = np.clip(rows, lo, hi)
        reach = min(0.12 * W, 0.65 * (hi - lo)) * quality
        extra = np.clip(rows - edge, -reach, reach)
        slope = np.clip(2 * tangent_fit[0] * edge + tangent_fit[1], -1.8, 1.8)
        projected = np.polyval(fit, edge) + slope * extra
        projected = np.clip(projected, max(0, x.min() - reach), min(W - 1, x.max() + reach))
        # Last two rows are control samples. Ignore unused overlay endpoints.
        ref_error, look_error = np.abs(raw[-2:] - projected[-2:]) / W
        # The near extrapolation is often long when the bottom dash is occluded.
        disagreement = max(min(0.12, ref_error), look_error)
        return projected, float(quality / (1 + 4 * max(0, disagreement - 0.04)))

    def _alignment(self, dash, dx, dy):
        """Unsigned tangent agreement. Short or round blobs have no useful axis."""
        axis, length = self._axis.get(dash, (None, 0))
        if length < max(13, 1.5 * dash[2]):
            return None
        return abs(axis[0] * dx + axis[1] * dy)

    @staticmethod
    def _direction_change(a, b, c, d):
        dx, dy = b[0] - a[0], b[1] - a[1]
        ux, uy = d[0] - c[0], d[1] - c[1]
        return 1 - (dx * ux + dy * uy) / max(1, hypot(dx, dy) * hypot(ux, uy))

    def _margin_cost(self, point):
        """Penalize a dash hugging one wall relative to the visible corridor width."""
        if self._walls is None:
            return 0
        x, y = map(int, point[:2])
        walls = np.flatnonzero(self._walls[y])
        split = walls.searchsorted(x)
        if not 0 < split < len(walls):
            return 0
        left, right = walls[split - 1], walls[split]
        margin = min(x - left, right - x) / (right - left)
        return max(0, 1 - 4 * margin)

    def _chain_score(self, chain):
        # Compare to observed segments, including bends that double back in y.
        distances = []
        turns = []
        for old in self._history:
            if not old:
                continue
            if len(chain) >= 2:
                turns.append(self._direction_change(chain[0], chain[1], old[0], old[1]))
            errors = []
            for x, y, _ in chain[:3]:
                best = self.cfg.work_width
                for a, b in zip(old, old[1:]):
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    t = ((x - a[0]) * dx + (y - a[1]) * dy) / max(1, dx * dx + dy * dy)
                    t = min(1, max(0, t))
                    best = min(best, hypot(x - a[0] - t * dx, y - a[1] - t * dy))
                errors.append(best)
            distances.append(sum(errors) / len(errors) / self.cfg.work_width)
        drift = sum(distances) / len(distances) if distances else 0
        penalty = 0.0
        previous = None
        for a, b in zip(chain, chain[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            gap = hypot(dx, dy)
            ux, uy = dx / gap, dy / gap
            if previous:
                px, py, last = previous
                penalty += 0.7 * (1 - ux * px - uy * py) + 0.4 * max(0, gap / last - 1.4)
            for d in (a, b):
                alignment = self._alignment(d, ux, uy)
                if alignment is not None:
                    penalty += 0.65 * (1 - alignment)
            previous = ux, uy, gap
        # Extra far points support a turn, but a long kerb must not win on count alone.
        support = min(4, len(chain)) + 0.25 * max(0, len(chain) - 4)
        drift_cost = min(3.5, 18 * max(0, drift - 0.07))
        # Edge starts need stronger evidence, including in the sideways fallback.
        edge = abs(chain[0][0] / self.cfg.work_width - 0.5)
        edge_cost = 5 * max(0, edge - 0.22)
        direction_cost = 0.55 * sum(turns) / max(1, len(turns))
        margin = self._margin_cost(chain[0])
        score = support - penalty - drift_cost - edge_cost - direction_cost - margin
        return score, penalty + margin, drift

    def _chain(self, dashes, ref_y):
        """Rank current candidates. History can veto weak jumps but cannot supply points."""
        if not dashes:
            return []
        W = self.cfg.work_width
        expected_x = self._prev_x if self._prev_x is not None else W / 2
        max_jump = W * (0.45 if self._prev_x is None else 0.3)
        car = (W / 2.0, float(self._walls.shape[0] - 1) if self._walls is not None else float(ref_y))   # the camera
        lower = [d for d in dashes if d[1] > ref_y * 0.35 and abs(d[0] - expected_x) <= max_jump
                 and not self._crosses_wall(car, d)]
        starts = sorted(lower, key=lambda d: abs(d[0] - expected_x) - 0.6 * d[1])[:4]
        best_chain, best_score = [], -float("inf")
        for start in starts:
            if self._sideways_axis(start) is not None:
                continue                          # this dash lies across the picture: the next one is beside it
            chain = self._grow_chain(start, dashes)
            score, _, drift = self._chain_score(chain)
            if score > best_score and (drift <= 0.16 or len(chain) >= 3):
                best_chain, best_score = chain, score
        if not self.cfg.sideways or len(best_chain) >= 3:
            return best_chain                     # a clear line going away from the car
        # dashes that lie across the picture: follow them along their own direction, from the nearest ones
        for start in sorted((d for d in dashes if d[1] > ref_y * 0.35 and abs(d[0] - expected_x) <= 0.45 * W
                             and not self._crosses_wall(car, d)), key=lambda d: -d[2])[:3]:
            axis = self._sideways_axis(start)
            if axis is None:
                continue
            if axis[1] < -0.2:
                ways = [axis]                     # it climbs to one side: away from the car is that way
            elif self._way:
                ways = [axis if axis[0] * self._way > 0 else -axis]   # flat: keep the direction we were driving
            else:
                ways = [axis, -axis]
            for way in ways:
                chain = self._grow_chain(start, dashes, way)
                score, _, drift = self._chain_score(chain)
                score += min(0.8, sum(d[2] for d in chain) / 50)
                if score > best_score and (drift <= 0.16 or len(chain) >= 3):
                    best_chain, best_score = chain, score
        return best_chain

    def _wall_mask(self, solids, shape):
        """The solid lines drawn into a mask (work coordinates, ROI rows): the walls of the corridor."""
        H, W = shape
        edge = self._mat_top
        has_edge = edge is not None and bool(((edge > 2) & (edge < H)).any())
        if not self.cfg.corridor or not (solids or has_edge):
            return None
        walls = np.zeros(shape, np.uint8)
        if has_edge:
            # the edge of the mat is the last wall: the outer solid line runs right along it, and is often cut
            # away with the floor above it (run 01:29, frames 3100-3110: the car drove at it)
            cols = np.nonzero((edge > 2) & (edge < H))[0]
            pts = np.column_stack([cols, np.minimum(edge[cols], H - 1)]).astype(np.int32)
            for run in np.split(pts, np.nonzero(np.diff(cols) > 1)[0] + 1):
                cv2.polylines(walls, [run.reshape(-1, 1, 2)], False, 1, 1)
        for x, y, piece in getattr(self, "_solid_pixels", []):
            h, w = piece.shape
            at_edge = x <= 2 or x + w >= W - 3 or y + h >= H - 3
            if not at_edge and max(w, h) < self.cfg.wall_min_length * W:
                continue                          # a short piece in the middle of the picture: not a wall
            walls[y:y + h, x:x + w] |= piece.astype(np.uint8)
        k = max(1, self.cfg.wall_width)
        return cv2.dilate(walls, np.ones((k, k), np.uint8))

    def _crosses_wall(self, a, b) -> bool:
        """True if the straight path from point a to point b crosses a solid line."""
        walls = self._walls
        if walls is None:
            return False
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        if n < 3:
            return False
        t = np.linspace(0.0, 1.0, n)[1:-1]                 # not the end points themselves
        xs = np.clip(np.round(a[0] + (b[0] - a[0]) * t).astype(int), 0, walls.shape[1] - 1)
        ys = np.clip(np.round(a[1] + (b[1] - a[1]) * t).astype(int), 0, walls.shape[0] - 1)
        return bool(walls[ys, xs].any())

    def _clip_to_corridor(self, path):
        """Cut a middle-line path (near to far) where it would cross a solid line."""
        if self._walls is None or len(path) < 2:
            return path
        for i in range(1, len(path)):
            if self._crosses_wall(path[i - 1], path[i]):
                return path[:i]
        return path

    def _sideways_axis(self, dash):
        """The direction of a dash that clearly lies across the picture, or None."""
        axis, length = self._axis.get(dash, (None, 0.0))
        if not self.cfg.sideways or axis is None or length < 14 or abs(axis[0]) < 1.5 * abs(axis[1]):
            return None
        return axis

    def _remember_way(self, side):
        """Which side the line goes to (+1 right, -1 left, 0 = no clear side); forgotten after way_frames."""
        if side:
            self._way, self._way_age = float(np.sign(side)), 0
        else:
            self._way_age += 1
            if self._way_age > self.cfg.way_frames:
                self._way = 0.0

    def _across(self, chain) -> bool:
        """True if the middle line runs across the picture (x = f(y) does not describe it)."""
        if not self.cfg.sideways or not chain:
            return False
        if len(chain) == 1:
            axis, length = self._axis.get(chain[0], (None, 0.0))
            return axis is not None and length >= 25 and abs(axis[0]) > self.cfg.steep_ratio * abs(axis[1])
        dx, dy = abs(chain[-1][0] - chain[0][0]), abs(chain[-1][1] - chain[0][1])
        return dx > 25 and dx > self.cfg.steep_ratio * dy

    def _follow_across(self, chain, ref_y, W):
        """Middle-line x now and ahead for a line across the picture: from the nearest dash along the line."""
        pts = np.array([(c[0], c[1]) for c in chain])
        if len(chain) >= 2:
            step = pts[-1] - pts[-2]
        else:
            axis, length = self._axis[chain[0]]
            step = axis * 2 * length
        ahead = pts[-1] + step                    # where the next dash should be
        x_look = float(np.clip(ahead[0], 0, W))
        return float(pts[0, 0]), x_look, [tuple(p) for p in pts] + [(x_look, float(ahead[1]))]

    def _grow_chain(self, start, dashes, direction=(0.0, -1.0)):
        """Follow the dashes from `start`, always continuing in roughly the same direction.

        The direction starts as "up" (away from the car) by default and turns gradually, so the
        chain can follow a sharp curve that goes sideways, like a U-turn.
        """
        chain = [start]
        direction = np.array(direction, float)     # image coordinates
        prev_gap = None
        while len(chain) < 12:
            cx, cy, size = chain[-1]
            best, best_cost, best_v = None, None, None
            # dashes get closer together with distance: a gap much bigger than the previous one is not the next dash
            max_gap = self.cfg.max_link_gap if prev_gap is None else min(self.cfg.max_link_gap, max(3 * prev_gap, 25))
            for d in dashes:
                if d in chain:
                    continue
                v = np.array([d[0] - cx, d[1] - cy])
                dist = float(np.hypot(*v))
                if dist < 3 or dist > max_gap:
                    continue
                cos = float(v @ direction) / dist
                ux, uy = v / dist
                tangent = self._alignment(chain[-1], ux, uy)
                incoming = self._alignment(d, ux, uy)
                # A visible tangent supports a sharper bend even after a missing dash.
                supported = tangent is not None and tangent > 0.9
                if cos < (0.15 if supported else 0.5) or d[2] > size * 1.6 + 2:
                    continue  # unsupported direction change or implausible size increase
                if self._crosses_wall((cx, cy), d):
                    continue  # behind a solid line: another part of the track
                if tangent is not None and tangent < 0.42:
                    continue
                if tangent is not None and incoming is not None:
                    # Two collinear fragments with almost no exposed road between them.
                    extent = (self._axis[chain[-1]][1] + self._axis[d][1]) / 2
                    if min(tangent, incoming) > 0.96 and dist < 1.15 * extent:
                        continue
                mismatch = sum(1 - a for a in (tangent, incoming) if a is not None)
                cost = dist * (1.5 - cos + 1.6 * mismatch)
                if best_cost is None or cost < best_cost:
                    best, best_cost, best_v = d, cost, v / dist
            if best is None:
                break
            prev_gap = float(np.hypot(best[0] - cx, best[1] - cy))
            direction = 0.6 * direction + 0.4 * best_v
            direction /= np.linalg.norm(direction)
            chain.append(best)
        return chain

    @staticmethod
    def _goes_up(chain) -> bool:
        """True if every dash in the chain is higher in the image than the one before it."""
        return all(b[1] < a[1] - 2 for a, b in zip(chain, chain[1:]))

    @staticmethod
    def _follow_chain(chain, ref_y, look_y):
        """Middle-line x at the reference and lookahead rows, for a chain that bends sideways."""
        pts = np.array([(c[0], c[1]) for c in chain])
        lead = 1
        while lead < len(pts) and pts[lead, 1] < pts[lead - 1, 1] - 2:
            lead += 1
        if lead >= 2 and pts[0, 1] - pts[lead - 1, 1] > 15:
            slope, icpt = np.polyfit(pts[:lead, 1], pts[:lead, 0], 1)
            span = pts[0, 1] - pts[lead - 1, 1]
            reach = 0.65 * span
            x_ref = np.clip(slope * ref_y + icpt, pts[0, 0] - reach, pts[0, 0] + reach)
        else:
            x_ref = pts[0, 0]
        x_look = pts[-1, 0]                       # default: the farthest dash
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if (y1 - look_y) * (y2 - look_y) <= 0 and y1 != y2:
                x_look = x1 + (x2 - x1) * (look_y - y1) / (y2 - y1)
                break
        path = [(x_ref, ref_y)] + [tuple(p) for p in pts]
        return float(x_ref), float(x_look), path

    @staticmethod
    def _split_boundaries(solids, chain, W):
        """Pick the main solid line on each side of the middle line."""
        if not solids:
            return [], []
        if chain:
            xs = np.array([c[0] for c in chain])
            ys = np.array([c[1] for c in chain])
            fit = np.polyfit(ys, xs, 1) if np.ptp(ys) > 2 else np.array([0.0, xs.mean()])
        else:
            fit = np.array([0.0, W / 2])
        left, right = [], []
        for pts in solids:
            mid_x = np.polyval(fit, pts[:, 1])
            side = np.median(pts[:, 0] - mid_x)
            (left if side < 0 else right).append(pts)
        # prefer the line that comes closest to the car (lowest in the image) and is long
        pick = lambda group: max(group, key=lambda p: p[:, 1].max() + 0.5 * len(p)).tolist() if group else []
        return pick(left), pick(right)

    @staticmethod
    def _fit_middle(chain, left, right):
        if len(chain) >= 3:
            ys = np.array([c[1] for c in chain])
            xs = np.array([c[0] for c in chain])
            if np.ptp(ys) <= 2:
                return np.array([0., 0., xs.mean()]), "dashes"
            deg = 2 if np.ptp(ys) > 40 and len(np.unique(ys)) >= 3 else 1
            fit = np.polyfit(ys, xs, deg)
            return (fit if deg == 2 else np.array([0.0, *fit])), "dashes"
        if len(chain) == 2:
            (x1, y1, _), (x2, y2, _) = chain
            if abs(y2 - y1) < 15:   # too close together to give a reliable direction
                return np.array([0.0, 0.0, (x1 + x2) / 2]), "dashes"
            slope = (x2 - x1) / (y2 - y1)
            return np.array([0.0, slope, x1 - slope * y1]), "dashes"
        if left and right:
            l, r = np.array(left, float), np.array(right, float)
            y_lo, y_hi = max(l[:, 1].min(), r[:, 1].min()), min(l[:, 1].max(), r[:, 1].max())
            if y_hi - y_lo > 10:
                ys = np.linspace(y_lo, y_hi, 10)
                lx = np.interp(ys, *np.array(sorted(zip(l[:, 1], l[:, 0]))).T)
                rx = np.interp(ys, *np.array(sorted(zip(r[:, 1], r[:, 0]))).T)
                fit = np.polyfit(ys, (lx + rx) / 2, 1)
                return np.array([0.0, *fit]), "boundaries"
        if len(chain) == 1:
            return np.array([0.0, 0.0, chain[0][0]]), "dashes"
        return None, "none"

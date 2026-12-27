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

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.ground import floor_map


@dataclass
class DetectorConfig:
    """Every setting of the lane detection. The real car's values are in config/profiles.json ("real" -> "detector")."""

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
    # LINES BEAT COLOR (#65): the surface color says "off the track" but a chain of at least 3 dashes is in view and
    # the surface is still the track's hue (Lab a within off_track_distance * 0.6) -> on the track; the learned
    # color follows. Run 2026-12-27 12:02 / 12:05 (classroom mat beside a wooden wall): the camera's white balance
    # moved the pink by 26-29 (limit 25) and 30-55 % of the frames gave "no line" with the dashes in plain view.
    # False = off (the simulator); on in the real profile
    lines_beat_color: bool = False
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
    sideways: bool = True            # handle dashes that run across the picture
    near_dash_ratio: float = 0.9     # a blob in the lower part may be a dash up to this length x its row
    piece_gap: float = 4.0           # sideways pieces this close, end to end, are one line [px]
    way_frames: int = 12             # a flat line keeps the last known direction this many frames
    steep_ratio: float = 2.0         # |dx| > this x |dy|: the middle line runs across the picture
    # CORRIDOR (#32): the solid lines are the limits of the track. The middle line the car follows must be
    # reachable from the car WITHOUT crossing a solid line: dashes beyond a solid line belong to another part
    # of the track (the car "cut" toward the far part of a U-turn: real run 2026-12-22 01:29, frames 3100, 4075)
    corridor: bool = True
    # RED MARKERS (#36): the start sign on the mat is a red disc with a black ring and arrow; its black parts
    # looked like line pieces and the car drove at it (run 2026-12-22 21:23, 19.5-23.5 s). Red = saturated
    # (S >= red_saturation, V >= red_value) with a red hue; the mat pink has S ~115-130. The lines next to a red
    # area (red_margin x width around it) are not track lines.
    ignore_red: bool = True
    red_saturation: int = 180
    red_value: int = 110
    red_min_area: float = 0.0008     # x ROI area (~40 px at 424 wide): smaller red specks are ignored; the sign 4 m
                                     # away is ~85 px
    red_margin: float = 0.06
    wall_width: int = 3              # [px] thickness of a solid line when checking whether a link crosses it
    # (#36) the corridor is not a veto for ever: when the car is already OUTSIDE the track, the track IS behind a
    # solid line (run 2026-12-22 21:37:58, 36-38 s: lines in view, nothing taken, full lock for 2.7 s). After
    # corridor_recover_frames frames in a row with dashes in view but no chain inside the corridor, the chain may
    # cross solid lines again (a momentary far segment, like run 01:29 frame 4532, is shorter than that).
    corridor_recover_frames: int = 8
    # (#43) two solid lines with no dashes between them are not a lane on the real mat: run 22:29, 10.0-11.3 s the
    # car was on the infield between two parts of the track and the middle of the two solids was drawn as the
    # line with confidence 0.70. Off in the real profile; the simulator's tracks still use it.
    middle_from_boundaries: bool = True
    on_road_check: bool = True       # (#38) dashes need mat above AND below them (see _on_road)
    on_road_fraction: float = 0.4
    on_road_reach: int = 45          # [px] only that close below the mat edge (objects stand at the end of the mat);
                                     # (no found edge: no check - the simulator tracks)
    corridor_start: bool = False     # also the first link, from the car to the first dash. Off (#36): on the runs
                                     # 21:23 and 21:37:58 it cut the frames with a line from 98.6 to 83.0 % and 86.6 to
                                     # 73.3 % (the car near or over a solid line); it only helped in run 01:29 frame 4532
    # REAL SIZES (third turn of results/real_20261222_212314): the size of a line ON THE FLOOR says what it is
    # (src/ground.py). Needs the real car's lens, so it is on only in the real car's profile.
    metric: bool = False
    metric_range: float = 0.45       # only for lines closer than this: farther, a pixel is too many cm [m]
    dash_max: float = 0.055          # a line seen from end to end and not longer than this is a dash [m]
    dash_min: float = 0.010          # shorter: a stain, a stroke of the writing in the corner [m]
    dash_bend: float = 0.010         # wider than this across its direction: writing, not a dash [m]
    weak_contrast: int = 18          # a thin far line fades: keep its weak pixels when they touch strong ones
    dash_step: tuple = (0.018, 0.090)  # from the middle of one dash to the middle of the next [m]
    dash_turn: float = 45.0          # the next dash lies ahead of this one, within this angle [deg]
    piece_gap_floor: float = 0.007   # pieces of one line are closer than this (gaps between dashes: 1 cm and more) [m]
    wall_min_length: float = 0.3     # a solid line is a wall if it reaches the picture's edge or is this long (x width):
                                     # a middle-line dash seen sideways can look like a short solid piece (run 01:29, 3110)


@dataclass
class LaneResult:
    """What was seen in one frame: the middle line, both solid lines, where to steer, and how sure it is."""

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
    path: list = field(default_factory=list)   # metric mode: the middle line on the floor, near to far:
                                     # (right, ahead) of the camera in meters (src/ground.py)
    reference_y: int = 0
    lookahead_y: int = 0
    # CORRIDOR (#32): how far the car can go straight before it reaches a solid line (0 = at the car,
    # 1 = no solid line in the picture straight ahead), and to which side the corridor opens (+1 right, -1 left)
    wall_free: float = 1.0
    open_side: float = 0.0
    wall_point: tuple = None         # where the straight-ahead ray meets the solid line (frame pixels, for the HUD)


class LaneDetector:
    """Finds the dashed middle line and the solid lines in one frame."""

    def __init__(self, cfg: DetectorConfig = None):
        """Start with nothing learned."""
        self.cfg = cfg or DetectorConfig()
        self.reset()

    def reset(self):
        """Forget everything learned (call it when the car is put on a new track)."""
        self._heading, self._heading_age = None, 0   # metric: where the line near the car was going (floor)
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
        self._walled_out = 0      # frames in a row with dashes in view but none reachable inside the corridor

    # ------------------------------------------------------------------ public
    def detect(self, frame: np.ndarray) -> LaneResult:
        """One frame in, one LaneResult out: road color -> thin lines -> dashes or solid lines -> middle line."""
        cfg = self.cfg
        h0, w0 = frame.shape[:2]
        scale = cfg.work_width / w0
        W, H = cfg.work_width, int(round(h0 * scale))
        small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        top = int(H * cfg.roi_top)
        self._height = H
        roi = small[top:]
        self._roi_height = roi.shape[0]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        road = self._measure_road_color(lab, W)
        distance = self._color_distance(lab, road)
        distance = self._add_chroma_drop(distance, lab, road)

        result = LaneResult()
        result.frame_w, result.frame_h = w0, h0
        off = self._off_track()
        if off and not self._same_hue():
            return self._off_result()
        result.track_type = self._stable_track_type(self._classify_track(road))
        mask = self._line_mask(distance)
        self._mat_top = self._surface_top(distance, mask)
        if self._mat_top is not None:
            rows = np.arange(mask.shape[0])[:, None]
            mask[rows < self._mat_top[None, :] + cfg.mat_edge_margin] = 0   # above the mat: not our lines

        if cfg.ignore_red:
            mask = self._drop_red_markers(roi, mask)
        dashes, solids = self._blobs(mask, distance)
        dashes = self._drop_solid_pieces(dashes, solids)
        dashes = self._drop_line_pieces(dashes, solids)
        self._walls = self._wall_mask(solids, mask.shape)
        self._measure_corridor(result, mask.shape, scale, top)
        ref_y = int(H * cfg.reference_row) - top
        look_y = int(H * cfg.lookahead_row) - top
        chain = self._chain(dashes, ref_y)
        if self._walls is not None and dashes and not chain and not cfg.metric:   # (metric: not driven with it yet)
            self._walled_out += 1
            if self._walled_out >= cfg.corridor_recover_frames:
                self._walls = None                # recover: the car is probably outside the corridor
                chain = self._chain(dashes, ref_y)
        else:
            self._walled_out = 0
        if off:
            if len(chain) < 3:
                nothing = self._off_result()
                # still the track's hue: the solid lines ahead are real, keep them for the corridor guard
                nothing.wall_free, nothing.open_side = result.wall_free, result.open_side
                nothing.wall_point = result.wall_point
                nothing.frame_w, nothing.frame_h = w0, h0
                return nothing
            self._off_streak = 0                  # lines beat color: still on the track
            self._track_color = 0.9 * self._track_color + 0.1 * self._raw_road

        left, right = self._split_boundaries(solids, chain, W)
        fit, source = self._fit_middle(chain, left, right, cfg.middle_from_boundaries)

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
            curve = self._clip_to_corridor(list(zip(np.polyval(fit, ys), ys))[::-1])
            result.middle_curve = to_frame(curve)
            x_ref, x_look = np.polyval(fit, ref_y), np.polyval(fit, look_y)
            if curve and curve[-1][1] > look_y + 1:
                x_look = curve[-1][0]             # the line ends at a solid line before the lookahead row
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
        if cfg.metric and source == "dashes" and len(self.floor_path) >= 2:
            result.path = [(float(a), float(b)) for a, b in self.floor_path]
        result.road_uniformity = self._road_uniformity(distance, mask, x_ref)
        result.confidence = self._confidence(len(chain), bool(left), bool(right), source,
                                             result.road_uniformity)
        if across and len(chain) == 1 and result.road_uniformity >= 0.6:
            result.confidence = max(result.confidence, 0.45)      # one long dash also shows the direction
        self._prev_x = x_ref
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

    def _off_result(self) -> LaneResult:
        """The floor next to the track: whatever lines are there, they are not our middle line."""
        result = LaneResult()
        result.on_track = False
        result.track_type = self._track_type or "unknown"
        self._prev_x = None
        return result

    def _same_hue(self) -> bool:
        """Lines beat color: is the surface still the track's hue (pink stays pink, the floor is grey)?"""
        if not self.cfg.lines_beat_color or self._raw_road is None or self._track_color is None:
            return False
        return abs(float(self._raw_road[1]) - float(self._track_color[1])) < 0.6 * self.cfg.off_track_distance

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
        """How much to trust the reading (0..1): more dashes and visible solid lines raise it, a mixed surface lowers
        it."""
        if source == "dashes":
            base = {0: 0.0, 1: 0.2, 2: 0.45}.get(n_dashes, 0.65)
        else:
            base = 0.35
        conf = base + 0.175 * has_left + 0.175 * has_right
        if uniformity < 0.6:
            conf *= 0.3
        return float(min(1.0, conf))

    def _line_mask(self, distance: np.ndarray) -> np.ndarray:
        """Black / white picture of the thin things that differ from the road's color."""
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.cfg.line_kernel, self.cfg.line_kernel))
        lines = cv2.morphologyEx(distance, cv2.MORPH_TOPHAT, k)   # thin features that differ from the road
        _, mask = cv2.threshold(lines, self.cfg.min_contrast, 255, cv2.THRESH_BINARY)
        if self.cfg.metric:
            n, labels = cv2.connectedComponents((lines > self.cfg.weak_contrast).astype(np.uint8), connectivity=8)
            strong = np.zeros(n, bool)
            strong[np.unique(labels[mask > 0])] = True
            strong[0] = False
            return strong[labels].astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    def _blobs(self, mask: np.ndarray, distance: np.ndarray):
        """Split line pixels into dashes [(x, y, size)] and solid lines [array of points]."""
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dashes, solids = [], []
        self._axis = {}
        self._solid_pixels = []                   # (x, y, piece mask) of every solid line, for the corridor walls
        if self.cfg.sideways:
            n, labels, stats, centroids = self._join_pieces(n, labels, stats, centroids)
        kinds = self._real_kinds(n, labels, stats, mask.shape) if self.cfg.metric else {}
        min_y = self.cfg.horizon_band * mask.shape[0]
        H, W = mask.shape
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 6:
                continue
            length = max(w, h)
            kind = kinds.get(i)                   # "dash", "solid", "none" (writing) or None = decide by the picture
            if kind == "none":
                continue
            near_dash = kind == "dash" or (kind is None and self._is_near_dash(x, w, h, centroids[i][1], H, W))
            long_thin = length >= self.cfg.solid_min_length and area < 0.5 * w * h + 4 * length
            if not near_dash and (kind == "solid" or long_thin):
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
                edge_row = self._edge_row(top_edge)
                if (self.cfg.on_road_check and edge_row is not None and cy - edge_row < self.cfg.on_road_reach
                        and not self._on_road(distance, mask, x, y, w, h)):
                    continue
                dash = (float(cx), float(cy), float(np.sqrt(area)))
                dashes.append(dash)
                if self.cfg.sideways:
                    ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
                    self._axis[dash] = self._main_axis(xs, ys)
        return dashes, solids

    def _real_kinds(self, n, labels, stats, shape):
        """What each blob is, by its size on the floor: {blob: "dash" / "solid" / "none"}. Blobs that are far away
        or cut by the picture's edge while still short are left out (their real size is not known)."""
        cfg = self.cfg
        H, W = shape
        right, ahead = floor_map(W, self._height)
        right, ahead = right[-H:], ahead[-H:]                       # the detector works on the lower part
        blobs = {}
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 6:
                continue
            ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
            p = np.column_stack([right[ys + y, xs + x], ahead[ys + y, xs + x]])
            p = p[np.isfinite(p[:, 0])]
            if len(p) < 6 or np.hypot(*np.median(p, axis=0)) > cfg.metric_range:
                continue
            q = p - p.mean(axis=0)
            _, vectors = np.linalg.eigh(q.T @ q)
            along, across = q @ vectors[:, 1], q @ vectors[:, 0]
            touches = x <= 1 or x + w >= W - 1 or y + h >= H - 1
            blobs[i] = (p, touches, p[np.argmin(along)], p[np.argmax(along)])
        # pieces of one line: end to end almost without a gap
        group = {i: i for i in blobs}

        def root(i):
            while group[i] != i:
                i = group[i]
            return i

        keys = list(blobs)
        for a, i in enumerate(keys):
            for j in keys[a + 1:]:
                if root(i) == root(j):
                    continue
                gap = min(float(np.hypot(*(blobs[j][0] - end).T).min()) for end in blobs[i][2:4])
                gap = min(gap, min(float(np.hypot(*(blobs[i][0] - end).T).min()) for end in blobs[j][2:4]))
                far = min(np.hypot(*np.median(blobs[k][0], axis=0)) for k in (i, j))
                if gap < cfg.piece_gap_floor + 0.03 * max(0.0, far - 0.20):
                    group[root(j)] = root(i)
        members = {}
        for i in keys:
            members.setdefault(root(i), []).append(i)
        kinds = {}
        for blobs_of_line in members.values():
            pts = np.vstack([blobs[i][0] for i in blobs_of_line])
            q = pts - pts.mean(axis=0)
            _, vectors = np.linalg.eigh(q.T @ q)
            length, bend = float(np.ptp(q @ vectors[:, 1])), float(np.ptp(q @ vectors[:, 0]))
            cut = any(blobs[i][1] for i in blobs_of_line)
            if cut and length <= cfg.dash_max:
                # it goes on outside the picture. A solid line does that at both ends; a dash has a free end.
                spread = q @ vectors[:, 1]
                ends = [pts[np.argmin(spread)], pts[np.argmax(spread)]]
                cut = not any(self._inside(end, right, ahead) for end in ends)
            if length > cfg.dash_max:
                kind = "solid"
            elif cut:
                kind = None
            elif np.hypot(*np.median(pts, axis=0)) > 0.25:
                kind = None                                          # too far to tell writing from a dash
            elif bend > cfg.dash_bend or length < cfg.dash_min:
                kind = "none"
            else:
                kind = "dash"
            for i in blobs_of_line:
                if kind is not None:
                    kinds[i] = kind
        return kinds

    @staticmethod
    def _inside(point, right, ahead) -> bool:
        """True if this floor point is seen well inside the picture (not at its left, right or lower edge)."""
        d = (right - point[0]) ** 2 + (ahead - point[1]) ** 2
        row, col = np.unravel_index(np.nanargmin(d), d.shape)
        return 4 < col < d.shape[1] - 5 and row < d.shape[0] - 5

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

    def _chain(self, dashes, ref_y):
        """Link dashes from the bottom of the image upwards into one middle line.

        Several starting dashes are tried (the ones closest to where the line was
        in the previous frame, preferring dashes near the car); the longest chain wins.
        """
        if not dashes:
            return []
        W = self.cfg.work_width
        if self.cfg.metric:
            return self._floor_chain(dashes)
        expected_x = self._prev_x if self._prev_x is not None else W / 2
        max_jump = W * (0.45 if self._prev_x is None else 0.3)
        car = (W / 2.0, float(self._walls.shape[0] - 1) if self._walls is not None else float(ref_y))   # the camera
        lower = [d for d in dashes if d[1] > ref_y * 0.35 and abs(d[0] - expected_x) <= max_jump
                 and not (self.cfg.corridor_start and self._crosses_wall(car, d))]
        starts = sorted(lower, key=lambda d: abs(d[0] - expected_x) - 0.6 * d[1])[:4]
        best_chain = []
        for start in starts:
            if self._sideways_axis(start) is not None:
                continue                          # this dash lies across the picture: the next one is beside it
            chain = self._grow_chain(start, dashes)
            if len(chain) > len(best_chain):
                best_chain = chain
        if not self.cfg.sideways or len(best_chain) >= 3:
            return best_chain                     # a clear line going away from the car
        # dashes that lie across the picture: follow them along their own direction, from the nearest ones
        size = lambda chain: sum(d[2] for d in chain)
        for start in sorted((d for d in dashes if d[1] > ref_y * 0.35 and abs(d[0] - expected_x) <= 0.45 * W
                             and not (self.cfg.corridor_start and self._crosses_wall(car, d))), key=lambda d: -d[2])[:3]:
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
                if size(chain) > size(best_chain):
                    best_chain = chain
        return best_chain

    def _drop_red_markers(self, roi, mask):
        """Remove line pixels on and around red markers (signs on the mat are not track lines)."""
        cfg = self.cfg
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        red = ((sat >= cfg.red_saturation) & (val >= cfg.red_value) & ((h >= 170) | (h <= 8))).astype(np.uint8)
        if red.sum() < cfg.red_min_area * red.size:
            return mask
        red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # no single noisy pixels
        n, labels, stats, _ = cv2.connectedComponentsWithStats(red)
        keep = np.zeros_like(red)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= cfg.red_min_area * red.size:
                keep[labels == i] = 1
        if not keep.any():
            return mask
        k = max(3, int(cfg.red_margin * roi.shape[1]) | 1)
        near = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        out = mask.copy()
        out[near > 0] = 0
        return out

    def _floor_chain(self, dashes):
        """The middle line, followed on the floor from dash to dash: the next dash is one step ahead, in the
        direction this dash points to, and not behind a solid line. (In the picture a step can be 5 or 200 px.)"""
        cfg = self.cfg
        W = cfg.work_width
        right, ahead = floor_map(W, self._height)
        top = self._height - self._roi_height
        places, self._tips = {}, {}
        self.floor_path = []
        for d in dashes:
            c, r = int(np.clip(round(d[0]), 0, W - 1)), int(np.clip(round(d[1]) + top, 0, self._height - 1))
            here = np.array([right[r, c], ahead[r, c]])
            if not np.isfinite(here[0]) or np.hypot(*here) > cfg.metric_range:
                continue
            axis, length = self._axis.get(d, (None, 0.0))
            way = None
            if axis is not None and length >= 6:                     # the dash's own direction on the floor
                k = min(length / 3, 12)
                a, b = [(np.clip(round(d[0] + s * k * axis[0]), 0, W - 1), np.clip(round(d[1] + s * k * axis[1]) + top, 0, self._height - 1)) for s in (-1, 1)]
                v = np.array([right[int(b[1]), int(b[0])] - right[int(a[1]), int(a[0])],
                              ahead[int(b[1]), int(b[0])] - ahead[int(a[1]), int(a[0])]])
                size = float(np.hypot(*v))
                if np.isfinite(size) and size > 0.008:
                    way = v / size
            half = length / 2
            tips = None
            if way is not None:                                      # both ends of the dash, on the floor
                tips = []
                for s in (-1, 1):
                    c2 = int(np.clip(round(d[0] + s * half * axis[0]), 0, W - 1))
                    r2 = int(np.clip(round(d[1] + s * half * axis[1]) + top, 0, self._height - 1))
                    tips.append(np.array([right[r2, c2], ahead[r2, c2]]))
                if not np.isfinite(np.array(tips)).all():
                    tips = None
            places[d] = (here, way)
            self._tips[d] = tips
        car = (W / 2.0, float(self._roi_height - 1))
        limit = np.cos(np.radians(cfg.dash_turn))
        best, best_score = [], -1e9
        for start in sorted(places, key=lambda d: np.hypot(*places[d][0]))[:4]:
            if self._crosses_wall(car, start):
                continue
            here, way = places[start]
            if way is None:
                ways = [None]
            elif self._heading is not None and abs(float(way @ self._heading)) > 0.3:
                ways = [way if way @ self._heading > 0 else -way]    # the line goes on the way it went before
            elif abs(way[1]) > 0.35:
                ways = [way if way[1] > 0 else -way]                 # away from the car
            elif self._way:
                ways = [way if way[0] * self._way > 0 else -way]     # across: the way we were driving
            else:
                ways = [way, -way]
            for way in ways:
                chain, direction = [start], way
                while len(chain) < 10:
                    p, _ = places[chain[-1]]
                    options = []
                    for d, (q, own) in places.items():
                        if d in chain:
                            continue
                        step = q - p
                        dist = float(np.hypot(*step))
                        if not cfg.dash_step[0] <= dist <= cfg.dash_step[1]:
                            continue
                        ahead_of = np.array([0.0, 1.0]) if direction is None else direction
                        cos = float(step @ ahead_of) / dist
                        if cos < (0.5 if direction is None else limit):
                            continue
                        if own is not None and abs(float(own @ step)) / dist < 0.6:
                            continue                                 # that dash points elsewhere
                        if self._crosses_wall(chain[-1], d):
                            continue
                        options.append((dist * (2 - cos), d, step / dist, own))
                    if not options:
                        break
                    _, d, step, own = min(options, key=lambda o: o[0])
                    direction = step if own is None else (own if own @ step > 0 else -own)
                    chain.append(d)
                expected = self._prev_x if self._prev_x is not None else W / 2
                score = min(len(chain), 5) - 8 * np.hypot(*here) - 1.5 * abs(start[0] - expected) / W
                if score > best_score:
                    best, best_score, first_way = chain, score, way
        # the path: through the ends of every dash (that keeps its direction), from near to far
        for k, d in enumerate(best):
            here = places[d][0]
            tips = self._tips[d]
            if tips is None:
                self.floor_path.append(here)
                continue
            to = (places[best[k + 1]][0] - here if k + 1 < len(best) else here - places[best[k - 1]][0] if k else
                  first_way if first_way is not None else np.array([0.0, 1.0]))
            a, b = tips if (tips[1] - tips[0]) @ to > 0 else tips[::-1]
            self.floor_path += [a, b]
        self._heading_age += 1
        if len(self.floor_path) >= 2:
            step = self.floor_path[1] - self.floor_path[0]
            if np.hypot(*step) > 0.004:
                self._heading, self._heading_age = step / np.hypot(*step), 0
        if self._heading_age > 2 * cfg.way_frames:
            self._heading = None
        return best
    def _edge_row(self, top_edge):
        """The mat edge for the on-road check: this column's, or - where a box hides it (the column then reads
        as surface up to the top, its dark letters count as line pixels) - the median of the visible edge."""
        if self._mat_top is None:
            return None
        if top_edge is not None and top_edge > 2:
            return top_edge
        seen = self._mat_top[self._mat_top > 2]
        return float(np.median(seen)) if seen.size else None   # no edge anywhere: the simulator's tracks

    def _on_road(self, distance, mask, x, y, w, h) -> bool:
        """(#38) a middle-line dash lies ON the mat: there is mat right above it and right below it. The dark foot
        of a box standing on the mat, the letters on the box and the arrow inside a sign have the box / sign
        around them instead (run 2026-12-22 22:19, 8.3-11.2 s: the car turned to a box at the end of the mat)."""
        H, W = distance.shape
        reach = h + 4
        x0, x1 = max(0, x), min(W, x + w)
        fractions = []
        for r0, r1 in ((y - reach, y - 1), (y + h + 1, y + h + reach)):
            r0, r1 = max(0, r0), min(H, r1)
            free = mask[r0:r1, x0:x1] == 0 if r1 - r0 >= 2 else np.zeros((0,), bool)
            if free.sum() < 3:
                fractions.append(None)            # at the picture's edge, or only other lines: nothing to say
                continue
            fractions.append(float((distance[r0:r1, x0:x1][free] < self.cfg.surface_distance).mean()))
        above, below = fractions
        f = self.cfg.on_road_fraction
        if above is not None and above < f / 2:
            return False                          # clearly no mat above: the foot of an object, letters on a box
        if above is not None and below is not None and above < f <= below:
            return False                          # mat below, much less above: the foot of an object
        return True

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

    def _ray_free(self, angle_deg, shape):
        """How far (0..1 of the picture height) a ray from the car goes before it meets a wall."""
        H, W = shape
        a = np.radians(angle_deg)
        dx, dy = np.sin(a), -np.cos(a)
        n = int(H / max(abs(dy), 0.3))
        t = np.arange(2, n)
        xs = np.round(W / 2 + dx * t).astype(int)
        ys = np.round(H - 1 + dy * t).astype(int)
        inside = (xs >= 0) & (xs < W) & (ys >= 0)
        xs, ys = xs[inside], ys[inside]
        hit = np.nonzero(self._walls[ys, xs])[0]
        if not len(hit):
            return 1.0, None
        k = hit[0]
        return float((H - 1 - ys[k]) / H), (xs[k], ys[k])

    def _measure_corridor(self, result, shape, scale, top):
        """Straight ahead: how far to the next solid line, and to which side the corridor is more open."""
        if self._walls is None:
            return
        free, point = self._ray_free(0, shape)
        result.wall_free = free
        if point is not None:
            result.wall_point = (float(point[0] / scale), float((point[1] + top) / scale))
        right = sum(self._ray_free(a, shape)[0] for a in (20, 40, 60))
        left = sum(self._ray_free(-a, shape)[0] for a in (20, 40, 60))
        result.open_side = float(np.clip((right - left) / 1.5, -1, 1))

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
                if cos < 0.5 or d[2] > size * 1.6 + 2:
                    continue  # turns more than 60 degrees, or bigger than the previous dash (should shrink)
                if self._crosses_wall((cx, cy), d):
                    continue  # behind a solid line: another part of the track
                cost = dist * (1.5 - cos)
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
            x_ref = slope * ref_y + icpt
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
            fit = np.polyfit(ys, xs, 1) if len(chain) >= 2 and np.ptp(ys) > 3 else np.array([0.0, xs[0]])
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
    def _fit_middle(chain, left, right, use_boundaries=True):
        """The curve through the dashes; with fewer than 3 dashes the solid lines may help."""
        if len(chain) >= 3:
            ys = np.array([c[1] for c in chain])
            xs = np.array([c[0] for c in chain])
            if ys.max() - ys.min() < 3:             # flat: no x = f(y) at all (the chain itself is followed)
                return np.array([0.0, 0.0, xs[0]]), "dashes"
            deg = 2 if ys.max() - ys.min() > 40 and len(np.unique(np.round(ys))) > 3 else 1
            fit = np.polyfit(ys, xs, deg)
            return (fit if deg == 2 else np.array([0.0, *fit])), "dashes"
        if len(chain) == 2:
            (x1, y1, _), (x2, y2, _) = chain
            if abs(y2 - y1) < 15:   # too close together to give a reliable direction
                return np.array([0.0, 0.0, (x1 + x2) / 2]), "dashes"
            slope = (x2 - x1) / (y2 - y1)
            return np.array([0.0, slope, x1 - slope * y1]), "dashes"
        if left and right and use_boundaries:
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

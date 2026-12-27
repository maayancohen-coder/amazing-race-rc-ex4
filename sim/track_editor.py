"""Track editor: draw your own track with the mouse.

Run (from the repository root):
    python -m sim.track_editor                 # new track
    python -m sim.track_editor --edit oval     # edit an existing track (saved under a new name by default)

Mouse:
    left click on empty space   add a point at the end of the track
    left click + drag a point   move it
    right click on a point      delete it
Keys:
    O   switch between POINTS mode and OBSTACLES mode
        (in obstacles mode: left click on the track adds an obstacle, right click removes one)
    Z   undo the last point          C   clear everything
    S   save (type a name, ENTER to confirm)
    H   show / hide help             Q / ESC   quit without saving

The points are the middle (dashed) line of the track, in driving order.
The track closes by itself from the last point back to the first one.
The car starts at the first point, driving toward the second one.
Full guide: docs/how-to-add-a-track.md
"""

import argparse
import math

import cv2
import numpy as np

from sim.track import TRACKS_DIR, Track
from sim.ui_keys import BACKSPACE, ENTER, ESC, is_key

WINDOW = "Track editor"
PPM = 220                     # canvas pixels per meter
AREA = (4.0, 2.8)             # drawable area [m]
MARGIN = 40                   # px around the area
PANEL_H = 120                 # px for messages below the area
HIT_RADIUS = 10               # px: how close a click must be to grab a point

COLOR_GRID = (225, 225, 225)
COLOR_OK = (40, 160, 40)
COLOR_BAD = (40, 40, 220)
COLOR_POINT = (200, 90, 0)


def to_px(x, y):
    """Meters on the floor to pixels in the editor."""
    return int(MARGIN + x * PPM), int(MARGIN + (AREA[1] - y) * PPM)


def to_m(u, v):
    """Pixels in the editor to meters on the floor."""
    return (u - MARGIN) / PPM, AREA[1] - (v - MARGIN) / PPM


class TrackEditor:
    """Draw a track with the mouse: click points, place obstacles, check and save."""

    def __init__(self, name: str = "my_track", points=None, obstacles=None, width: float = 0.30):
        """Start empty, or from the points and obstacles of an existing track."""
        self.name = name
        self.width = width
        self.points = [list(p) for p in (points or [])]
        self.obstacles = list(obstacles or [])
        self.mode = "points"
        self.dragging = None
        self.show_help = True
        self.typing_name = False
        self.message = ""
        self.saved = None

    # ------------------------------------------------------------------ mouse
    def _nearest_point(self, u, v):
        """The index of the point under the mouse, or None."""
        best, best_d = None, HIT_RADIUS
        for i, (x, y) in enumerate(self.points):
            d = math.dist((u, v), to_px(x, y))
            if d <= best_d:
                best, best_d = i, d
        return best

    def on_mouse(self, event, u, v, flags, _):
        """Add, move or delete a point or an obstacle, depending on the mode."""
        if self.typing_name:
            return
        x, y = to_m(u, v)
        inside = 0 <= x <= AREA[0] and 0 <= y <= AREA[1]
        if self.mode == "points":
            if event == cv2.EVENT_LBUTTONDOWN:
                hit = self._nearest_point(u, v)
                if hit is not None:
                    self.dragging = hit
                elif inside:
                    self.points.append([round(x, 3), round(y, 3)])
            elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None and inside:
                self.points[self.dragging] = [round(x, 3), round(y, 3)]
            elif event == cv2.EVENT_LBUTTONUP:
                self.dragging = None
            elif event == cv2.EVENT_RBUTTONDOWN:
                hit = self._nearest_point(u, v)
                if hit is not None:
                    self.points.pop(hit)
        else:
            track = self._track()
            if track is None:
                self.message = "Draw a valid track before adding obstacles"
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                pos = track.locate(x, y)
                limit = self.width / 2 - 0.03
                if abs(pos.offset) > self.width / 2:
                    self.message = "Obstacles must be placed on the track"
                    return
                self.obstacles.append({"at": round(pos.index / len(track.centerline), 4),
                                       "offset": round(float(np.clip(pos.offset, -limit, limit)), 3),
                                       "size": 0.04})
            elif event == cv2.EVENT_RBUTTONDOWN and track.obstacles:
                d = [math.dist((x, y), (o.x, o.y)) for o in track.obstacles]
                if min(d) < 0.1:
                    self.obstacles.pop(int(np.argmin(d)))

    # ---------------------------------------------------------------- drawing
    def _track(self):
        """The track of the points drawn until now, or None if it is not possible yet."""
        if len(self.points) < Track.MIN_POINTS:
            return None
        try:
            return Track(self.name, self.width, self.points, self.obstacles)
        except Exception:
            return None

    def draw(self) -> np.ndarray:
        """The editor's picture: grid, track, points, obstacles and messages."""
        w = int(AREA[0] * PPM + 2 * MARGIN)
        h = int(AREA[1] * PPM + 2 * MARGIN + PANEL_H)
        img = np.full((h, w, 3), 255, np.uint8)

        # grid every 0.5 m, labels every 1 m
        for gx in np.arange(0, AREA[0] + 1e-6, 0.5):
            cv2.line(img, to_px(gx, 0), to_px(gx, AREA[1]), COLOR_GRID, 1)
            if gx % 1 == 0:
                cv2.putText(img, f"{gx:.0f} m", (to_px(gx, 0)[0] - 10, to_px(0, 0)[1] + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        for gy in np.arange(0, AREA[1] + 1e-6, 0.5):
            cv2.line(img, to_px(0, gy), to_px(AREA[0], gy), COLOR_GRID, 1)

        problems = Track.validate_points(self.points, self.width)
        ok = not problems
        track = self._track()
        if track is not None:
            color = COLOR_OK if ok else COLOR_BAD
            left, right = track.boundaries
            for line in (left, right):
                cv2.polylines(img, [np.array([to_px(*p) for p in line], np.int32)], True, color, 2, cv2.LINE_AA)
            mid = np.array([to_px(*p) for p in track.centerline], np.int32)
            for i in range(0, len(mid) - 1, 8):   # dashed middle line
                cv2.line(img, tuple(mid[i]), tuple(mid[min(i + 4, len(mid) - 1)]), (120, 120, 120), 1)
            if any("tight" in p for p in problems):
                cv2.circle(img, to_px(*track.tightest_point()), 18, COLOR_BAD, 2)
            for ob in track.obstacles:
                half = ob.size / 2
                cv2.rectangle(img, to_px(ob.x - half, ob.y + half), to_px(ob.x + half, ob.y - half), (0, 120, 255), -1)
            # start line and driving direction
            sx, sy = track.centerline[0]
            hd = track.heading[0]
            cv2.arrowedLine(img, to_px(sx, sy), to_px(sx + 0.25 * math.cos(hd), sy + 0.25 * math.sin(hd)),
                            (0, 0, 0), 2, tipLength=0.3)
            cv2.putText(img, "START", (to_px(sx, sy)[0] - 20, to_px(sx, sy)[1] + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        # control points
        pts = [to_px(x, y) for x, y in self.points]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], track is not None, (200, 200, 200), 1)
        for i, p in enumerate(pts):
            cv2.circle(img, p, 6, COLOR_POINT, -1)
            cv2.putText(img, str(i + 1), (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_POINT, 1)

        # status panel
        y0 = int(AREA[1] * PPM + 2 * MARGIN)
        cv2.rectangle(img, (0, y0), (w, h), (245, 245, 245), -1)
        mode = "POINTS (click to add, drag to move, right-click to delete)" if self.mode == "points" \
            else "OBSTACLES (click on the track to add, right-click to remove)"
        lines = [(f"Track: {self.name}   |   Mode: {mode}   |   O = switch mode, S = save, H = help, Q = quit",
                  (60, 60, 60))]
        if track is not None:
            lines.append((f"Length {track.length:.1f} m   tightest curve {track.min_radius() * 100:.0f} cm   "
                          f"points {len(self.points)}   obstacles {len(self.obstacles)}", (60, 60, 60)))
        if ok:
            lines.append(("Track is valid - press S to save", COLOR_OK))
        else:
            lines += [(p, COLOR_BAD) for p in problems]
        if self.message:
            lines.append((self.message, (0, 100, 200)))
        if self.typing_name:
            lines = [(f"Save as: {self.name}_   (type a name, ENTER to save, ESC to cancel)", (0, 0, 0))]
        for i, (text, color) in enumerate(lines[:5]):
            cv2.putText(img, text, (12, y0 + 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        if self.show_help and not self.points:
            help_lines = ["Click to place points along the MIDDLE line of your track, in driving order.",
                          "The track closes by itself. The car starts at point 1, toward point 2.",
                          "Keep curves gentle (radius >= 20 cm) and parts of the track >= 45 cm apart.",
                          "Grid squares are 50 x 50 cm. Track width is 30 cm."]
            for i, text in enumerate(help_lines):
                cv2.putText(img, text, (MARGIN + 20, MARGIN + 40 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (90, 90, 90), 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------------- keys
    def on_key(self, code: int) -> bool:
        """Handle a key. Returns False when the editor should close."""
        if code < 0:
            return True
        if self.typing_name:
            if code in ENTER:
                return self._save()
            if code == ESC:
                self.typing_name = False
            elif code in BACKSPACE:
                self.name = self.name[:-1]
            elif 32 <= code < 127 and (chr(code).isalnum() or chr(code) in "_-"):
                self.name += chr(code).lower()
            return True
        if is_key(code, "q") or code == ESC:
            return False
        if is_key(code, "o"):
            self.mode = "obstacles" if self.mode == "points" else "points"
        elif is_key(code, "z") and self.points:
            self.points.pop()
        elif is_key(code, "c"):
            self.points, self.obstacles = [], []
        elif is_key(code, "h"):
            self.show_help = not self.show_help
        elif is_key(code, "s"):
            problems = Track.validate_points(self.points, self.width)
            if problems:
                self.message = "Cannot save: " + problems[0]
            else:
                self.typing_name = True
        return True

    def _save(self) -> bool:
        """Check the track and write its JSON file; a problem is shown instead of saving."""
        if not self.name:
            self.message = "Name cannot be empty"
            self.typing_name = False
            return True
        track = Track(self.name, self.width, self.points)
        path = track.save(points=self.points, obstacles=self.obstacles)
        self.saved = self.name
        print(f"Saved {path}")
        return False

    def run(self):
        """Open the editor window. Returns the saved track name, or None."""
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            cv2.imshow(WINDOW, self.draw())
            if not self.on_key(cv2.waitKeyEx(30)):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyWindow(WINDOW)
        return self.saved


def next_free_name(base: str = "my_track") -> str:
    """my_track_1, my_track_2, ...: the first name that is not used yet."""
    existing = set(Track.available())
    i = 1
    while f"{base}_{i}" in existing:
        i += 1
    return f"{base}_{i}"


def main():
    """Open the editor. `--edit TRACK` starts from an existing track."""
    parser = argparse.ArgumentParser(description="Draw a track for the simulator")
    parser.add_argument("--edit", metavar="TRACK", help="start from an existing track")
    parser.add_argument("--name", help="name to save under (default: my_track_N)")
    args = parser.parse_args()
    if args.edit:
        track = Track.load(args.edit)
        editor = TrackEditor(args.name or next_free_name(args.edit), track.points,
                             [dict(o) for o in _raw_obstacles(args.edit)], track.width)
    else:
        editor = TrackEditor(args.name or next_free_name())
    saved = editor.run()
    if saved:
        print(f"Track '{saved}' saved in {TRACKS_DIR}. Run it with:  python -m sim.run_sim --track {saved}")


def _raw_obstacles(name: str):
    """The obstacles of a track as they are written in its JSON file."""
    import json
    return json.loads((TRACKS_DIR / f"{name}.json").read_text(encoding="utf-8")).get("obstacles", [])


if __name__ == "__main__":
    main()

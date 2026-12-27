"""Start screen: choose a track, its style and obstacles before the simulator starts.

Opened automatically by `python -m sim.run_sim` and `python -m src.drive_sim`
when no --track is given. Can also create a new track with the track editor.

Mouse: click a track to select it, click again (or press ENTER) to start.
Keys:  arrows = move between tracks   S = change style   O = obstacles on/off
       N = new track (editor)          E = edit the selected track
       ENTER = start                   Q / ESC = quit
"""

import cv2
import numpy as np

from sim.config import RenderConfig
from sim.track import STYLES, Track
from sim.track_editor import TrackEditor, _raw_obstacles, next_free_name
from sim.ui_keys import ENTER, ESC, is_arrow, is_key

WINDOW = "Amazing Race - choose a track"
TILE_W, TILE_H = 260, 190
COLS = 4
PAD = 16
HEADER_H = 70
FOOTER_H = 90
NEW_TRACK = "+ new track"


class TrackMenu:
    """The start menu: a tile with a preview for every track, and one tile to draw a new track."""

    def __init__(self, style: str = "white", obstacles: bool = False):
        """Open on `class_mat` (the real mat) when its colors are chosen, else on the first track."""
        self.style = style
        self.obstacles = obstacles
        self.selected = 0
        if "class_mat" in Track.available() and style == "class_mat":
            self.selected = Track.available().index("class_mat")
        self._thumbs = {}
        self._refresh()

    def _refresh(self):
        """Read the list of tracks again (after a new one was drawn)."""
        self.tracks = Track.available()
        self.items = self.tracks + [NEW_TRACK]
        self.selected = min(self.selected, len(self.items) - 1)

    def _thumbnail(self, name: str) -> np.ndarray:
        """The small picture of a track; made once and kept."""
        key = (name, self.style, self.obstacles)
        if key not in self._thumbs:
            track = Track.load(name)
            if not self.obstacles:
                track.obstacles = []
            tex, _ = track.render(self.style, RenderConfig(pixels_per_meter=160 if name == "class_mat" else 80))
            h, w = tex.shape[:2]
            scale = min((TILE_W - 20) / w, (TILE_H - 50) / h)
            self._thumbs[key] = cv2.resize(tex, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return self._thumbs[key]

    def _tile_rect(self, i: int):
        """(x0, y0, x1, y1) of tile number i [px]."""
        r, c = divmod(i, COLS)
        x = PAD + c * (TILE_W + PAD)
        y = HEADER_H + PAD + r * (TILE_H + PAD)
        return x, y, x + TILE_W, y + TILE_H

    def draw(self) -> np.ndarray:
        """The whole menu as a picture."""
        rows = (len(self.items) + COLS - 1) // COLS
        w = PAD + COLS * (TILE_W + PAD)
        h = HEADER_H + PAD + rows * (TILE_H + PAD) + FOOTER_H
        img = np.full((h, w, 3), 245, np.uint8)
        cv2.putText(img, "The Amazing Race - choose a track", (PAD, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (40, 40, 40), 2, cv2.LINE_AA)

        for i, name in enumerate(self.items):
            x0, y0, x1, y1 = self._tile_rect(i)
            selected = i == self.selected
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 140, 255) if selected else (200, 200, 200), 4 if selected else 1)
            if name == NEW_TRACK:
                cv2.putText(img, "+", (x0 + TILE_W // 2 - 22, y0 + TILE_H // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX,
                            2.2, (150, 150, 150), 3, cv2.LINE_AA)
                label = "new track (N)"
            else:
                thumb = self._thumbnail(name)
                th, tw = thumb.shape[:2]
                tx, ty = x0 + (TILE_W - tw) // 2, y0 + 10
                img[ty:ty + th, tx:tx + tw] = thumb
                label = f"{name}  ({Track.load(name).length:.1f} m)"
            cv2.putText(img, label, (x0 + 10, y1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)

        fy = h - FOOTER_H + 10
        cv2.line(img, (0, fy - 10), (w, fy - 10), (210, 210, 210), 1)
        settings = f"Style: {self.style}  (S to change)      Obstacles: {'ON' if self.obstacles else 'OFF'}  (O)"
        cv2.putText(img, settings, (PAD, fy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
        keys = "Arrows / click = select    ENTER / double click = start    N = new track    E = edit    Q = quit"
        cv2.putText(img, keys, (PAD, fy + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 110), 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------------ input
    def _on_mouse(self, event, u, v, flags, _):
        """A click selects a tile, a double click starts it."""
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK):
            return
        for i in range(len(self.items)):
            x0, y0, x1, y1 = self._tile_rect(i)
            if x0 <= u <= x1 and y0 <= v <= y1:
                self.selected = i
                if event == cv2.EVENT_LBUTTONDBLCLK:
                    self._start = True

    def _open_editor(self, edit: str = None):
        """Open the track editor, empty or with a copy of the track `edit`, then come back to the menu."""
        cv2.destroyWindow(WINDOW)
        if edit:
            track = Track.load(edit)
            editor = TrackEditor(next_free_name(edit), track.points, _raw_obstacles(edit), track.width)
        else:
            editor = TrackEditor(next_free_name())
        saved = editor.run()
        self._refresh()
        if saved in self.items:
            self.selected = self.items.index(saved)
        self._open_window()

    def _open_window(self):
        """Open the menu's window and listen to the mouse."""
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def run(self):
        """Show the menu. Returns (track, style, obstacles), or None if the user quit."""
        self._open_window()
        self._start = False
        styles = sorted(STYLES)
        while True:
            cv2.imshow(WINDOW, self.draw())
            key = cv2.waitKeyEx(30)
            if self._start or key in ENTER:
                self._start = False
                if self.items[self.selected] == NEW_TRACK:
                    self._open_editor()
                    continue
                cv2.destroyWindow(WINDOW)
                return self.items[self.selected], self.style, self.obstacles
            if key == ESC or is_key(key, "q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return None
            if is_arrow(key, "right"):
                self.selected = (self.selected + 1) % len(self.items)
            elif is_arrow(key, "left"):
                self.selected = (self.selected - 1) % len(self.items)
            elif is_arrow(key, "down"):
                self.selected = min(self.selected + COLS, len(self.items) - 1)
            elif is_arrow(key, "up"):
                self.selected = max(self.selected - COLS, 0)
            elif is_key(key, "s"):
                self.style = styles[(styles.index(self.style) + 1) % len(styles)]
            elif is_key(key, "o"):
                self.obstacles = not self.obstacles
            elif is_key(key, "n"):
                self._open_editor()
            elif is_key(key, "e") and self.items[self.selected] != NEW_TRACK:
                self._open_editor(edit=self.items[self.selected])


def choose_track(style: str = "white", obstacles: bool = False):
    """Show the menu and return what the user chose."""
    return TrackMenu(style, obstacles).run()


if __name__ == "__main__":
    print(choose_track())

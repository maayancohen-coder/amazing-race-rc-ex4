"""The room around the mat, for the realistic simulator: desks, walls and people's shoes as upright panels.

The camera is 3.5 cm above the floor, so near things (a desk 25 cm from the mat) move a lot against far ones, and
their dark lower edges are exactly what can be mistaken for a line of the track. A fixed background picture cannot
show that. Every panel is a vertical rectangle: two floor points, a bottom and a top height, and a texture.

Nothing here is copied from the videos (they show people): it is drawn, with the measured colors.
"""

import math

import cv2
import numpy as np

BINS = 2880                      # directions around the car (0.125 degrees each)


def _wood(rng, w=512, h=128):
    """A wooden board as a texture, with grain."""
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1.2)
    grain = grain / (np.abs(grain).max() + 1e-6)
    img = np.array([112, 132, 145], np.float32) + grain[..., None] * 16
    for _ in range(5):
        x, y = int(rng.integers(20, w - 20)), int(rng.integers(10, h - 10))
        cv2.ellipse(img, (x, y), (7, 3), 0, 0, 360, (92, 110, 124), -1)
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)


def _wall(rng, things=(), w=512, h=128):
    """White wall with a dark skirting board (bottom) and things on it: (x0, x1, y0, y1, color), fractions."""
    img = np.zeros((h, w, 3), np.float32)
    img[:] = np.linspace(205, 168, h)[:, None, None] * np.array([0.98, 1.0, 0.98])
    for x0, x1, y0, y1, color in things:
        cv2.rectangle(img, (int(x0 * w), int((1 - y1) * h)), (int(x1 * w), int((1 - y0) * h)), color, -1)
    img[int(h * 0.965):] = (92, 98, 100)
    return img.astype(np.uint8)


def _plain(color, w=16, h=16):
    """A texture of one color."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = color
    return img


class Room:
    """panels: (x0, y0, x1, y1, bottom, top, texture), meters, in the track's coordinates."""

    def __init__(self, mat, seed: int = 7):
        """Build the walls and boxes around the mat (x0, y0, x1, y1) [m]."""
        rng = np.random.default_rng(seed)
        x0, y0, x1, y1 = mat
        wood = _wood(rng)
        side = cv2.convertScaleAbs(wood, alpha=0.93)
        screen, board = (48, 44, 40), (222, 224, 218)
        back = _wall(rng, [(.08, .16, .0, .62, (120, 116, 110)), (.22, .30, .0, .55, (96, 120, 128)),
                           (.38, .52, .35, .62, screen), (.55, .85, .33, .75, board)])
        plain = _wall(rng, [(.42, .47, .20, .26, (225, 226, 224))])
        shoe, leg, wheel = _plain((36, 34, 36)), _plain((58, 50, 46)), _plain((30, 30, 32))
        p = []
        # the long desk at the left of the mat: its front panel does not reach the floor (a dark gap under it)
        p.append((x0 - .25, y0 - .35, x0 - .25, y1 + .28, .15, .74, wood))
        p.append((x0 - .25, y0 - .35, x0 - .85, y0 - .35, .0, .74, side))
        # the end of the desk stands across the far end of the mat
        p.append((x0 - .25, y1 + .28, x0 + .30, y1 + .28, .0, .74, side))
        # behind the gap: far wall, chair wheels, shoes
        p.append((x0 - 2.6, y0 - 3.5, x0 - 2.6, y1 + .9, .0, 2.6, plain))
        for y in (y0 + .15, y0 + .55, y1 - .05):
            p.append((x0 - .95, y, x0 - .95, y + .22, .0, .05, wheel))
            p.append((x0 - 1.0, y + .06, x0 - 1.0, y + .12, .0, .45, leg))
        # white wall behind the far end
        p.append((x0 - 2.6, y1 + .75, x1 + 2.2, y1 + .75, .0, 2.6, plain))
        # right side: two chairs, a person sitting (legs and shoes), the wall behind
        p.append((x1 + 2.2, y1 + .75, x1 + 2.2, y0 - 3.5, .0, 2.6, plain))
        for y in (y0 + .20, y0 + .75):
            p.append((x1 + .75, y, x1 + .75, y + .30, .0, .055, wheel))
            p.append((x1 + .80, y + .12, x1 + .80, y + .17, .0, .40, wheel))
            p.append((x1 + .95, y - .05, x1 + .95, y + .38, .40, .50, wheel))
        for y in (y0 + .52, y0 + .68):
            p.append((x1 + .45, y, x1 + .45, y + .09, .0, .10, shoe))
            p.append((x1 + .50, y, x1 + .50, y + .10, .10, .60, leg))
        # near end: open room, the wall with the screen and the white board 3.5 m away
        p.append((x1 + 2.2, y0 - 3.5, x0 - 2.6, y0 - 3.5, .0, 2.6, back))
        for x in (x0 + .1, x0 + .3):
            p.append((x, y0 - 1.1, x + .1, y0 - 1.1, .0, .11, shoe))
            p.append((x + .02, y0 - 1.13, x + .1, y0 - 1.13, .11, .75, leg))
        self.panels = p
        angles = np.arange(BINS + 1) * 2 * math.pi / BINS
        self._dirs = np.cos(angles), np.sin(angles)

    def render(self, picture, x, y, heading, camera_height, azimuth_bins, tan_elevation):
        """Draw the panels into `picture` (uint8). azimuth_bins: direction of every pixel from the car's heading,
        in bins (float32); tan_elevation: tangent of its height angle."""
        dx, dy = self._dirs
        index = np.mod(np.rint(azimuth_bins + heading / (2 * math.pi) * BINS).astype(np.int32), BINS)
        seen = np.zeros(BINS + 1, bool)
        seen[index[0]] = seen[index[-1]] = seen[index[len(index) // 2]] = True      # directions in the picture
        hits = []
        for x0, y0, x1, y1, bottom, top, tex in self.panels:
            ex, ey, px, py = x1 - x0, y1 - y0, x0 - x, y0 - y
            det = ex * dy - ey * dx
            with np.errstate(divide="ignore", invalid="ignore"):
                dist = (ex * py - ey * px) / det             # along the ray
                along = (dx * py - dy * px) / det            # 0..1 on the panel
            ok = (dist > 0.02) & (along >= 0) & (along <= 1)
            if (ok & seen).any():
                hits.append((float(dist[ok].min()), np.where(ok, dist, 0).astype(np.float32),
                             along.astype(np.float32), bottom, top, tex))
        # near panels first: what is behind them is not drawn at all
        depth = np.full(index.shape, np.inf, np.float32)
        flat = index.ravel()
        for _, dist, along, bottom, top, tex in sorted(hits, key=lambda h: h[0]):
            d = dist[index]
            height = d * tan_elevation + camera_height
            hit = np.flatnonzero((d > 0) & (d < depth) & (height >= bottom) & (height <= top))
            if not hit.size:
                continue
            depth.ravel()[hit] = d.ravel()[hit]
            th, tw = tex.shape[:2]
            u = np.clip(along[flat[hit]] * (tw - 1), 0, tw - 1).astype(np.int32)
            v = np.clip((top - height.ravel()[hit]) / (top - bottom) * (th - 1), 0, th - 1).astype(np.int32)
            picture.reshape(-1, 3)[hit] = tex[v, u]
        return picture

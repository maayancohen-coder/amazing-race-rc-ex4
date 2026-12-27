"""How fast the car really drives, measured from two pictures in a row (visual odometry on the floor).

The motor curve in sim/real_car.py was measured on one evening; with a fresh battery the car drove twice as fast at
the same throttle. So the driver does not trust it: corners of the mat's lines are followed from picture to picture,
moved to floor coordinates (src/ground.py), and the motion of the rear axle that explains most of them is found.
"""

import math

import cv2
import numpy as np

from src.ground import floor_map, to_car

WIDTH, HEIGHT = 640, 360
TOP, BOTTOM = 215, 350                        # rows used: the floor, without the car's own edge
FARTHEST = 0.45                               # farther points move less than a pixel [m]


class SpeedMeter:
    """How fast the car drives [m/s], from the floor's motion between two pictures. The car has no speed sensor."""

    def __init__(self):
        """Compute once where every pixel lies on the floor."""
        right, ahead = floor_map(WIDTH, HEIGHT)
        car = to_car(np.column_stack([right.ravel(), ahead.ravel()])).reshape(HEIGHT, WIDTH, 2)
        far = np.hypot(right, ahead)
        self._floor = car.astype(np.float32)
        self._mask = ((far < FARTHEST) & np.isfinite(far)).astype(np.uint8) * 255
        self._mask[:TOP] = self._mask[BOTTOM:] = 0
        self._mask[:, :6] = self._mask[:, -6:] = 0
        self.reset()

    def reset(self):
        """Forget the last picture."""
        self._prev = None

    def update(self, image, dt: float):
        """(speed [m/s], turned right [rad/s]) between the previous picture and this one, or None (not sure)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.shape != (HEIGHT, WIDTH):
            gray = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        prev, self._prev = self._prev, gray
        if prev is None or not 0.005 < dt < 0.2:
            return None
        points = cv2.goodFeaturesToTrack(prev, 60, 0.04, 6, mask=self._mask)
        if points is None or len(points) < 6:
            return None
        lk = dict(winSize=(21, 21), maxLevel=3)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, new, None, **lk)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 0.8)
        a, b = self._to_floor(points.reshape(-1, 2)), self._to_floor(new.reshape(-1, 2))
        good &= np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if good.sum() < 6:
            return None
        motion = self._fit(a[good], b[good])
        return None if motion is None else (motion[0] / dt, motion[1] / dt)

    def _to_floor(self, pixels):
        """Pixels -> places on the floor [m], from the car."""
        x, y = pixels[:, 0].reshape(-1, 1) - 0.5, pixels[:, 1].reshape(-1, 1) - 0.5
        return cv2.remap(self._floor, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan, np.nan, 0, 0)).reshape(-1, 2)

    @staticmethod
    def _fit(a, b):
        """(distance, turn right) of the rear axle that moves the points a to b; it cannot move sideways."""
        def error(distance, turn):                                    # in units of about one pixel
            half = turn / 2
            x, y = a[:, 0] - distance * np.sin(half), a[:, 1] - distance * np.cos(half)
            c, s = np.cos(turn), np.sin(turn)
            return np.hypot(x * c - y * s - b[:, 0], x * s + y * c - b[:, 1]) / pixel

        pixel = np.maximum((a ** 2).sum(axis=1), 0.004) / (271.4 * 0.035)
        # every single point gives one guess; keep the one most points agree with
        turn = (a[:, 0] - b[:, 0]) / a[:, 1]
        distance = a[:, 1] - b[:, 1] + a[:, 0] * turn
        e = error(distance[:, None], turn[:, None])
        best = int(np.argmin(np.minimum(e, 3.0).sum(axis=1)))
        z = np.array([distance[best], turn[best]])
        for _ in range(4):
            fit = error(*z) < 2.5
            if fit.sum() < max(5, 0.4 * len(a)):
                return None
            p, q, w = a[fit], b[fit], 1 / pixel[fit]
            left = np.concatenate([np.column_stack([np.zeros(len(p)), -p[:, 1]]) * w[:, None],
                                   np.column_stack([-np.ones(len(p)), p[:, 0]]) * w[:, None]])
            right = np.concatenate([(q[:, 0] - p[:, 0]) * w, (q[:, 1] - p[:, 1]) * w])
            z = np.linalg.lstsq(left, right, rcond=None)[0]
        return (float(z[0]), float(z[1])) if abs(z[1]) < 0.6 else None

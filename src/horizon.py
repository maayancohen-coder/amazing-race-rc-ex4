"""Look-ahead horizon (Issue #4): how far ahead the car can see, in meters and in seconds.

The camera is a wide-angle (fisheye) lens mounted low on the car. Knowing its height, tilt and
field of view, every row of the picture corresponds to a distance on the floor: the lower the row,
the closer the floor. The far sensor gives the farthest point of the middle line that is visible;
turned into meters, it is the distance the car can "see" the track.

    horizon [s] = visible distance [m] / speed [m/s]

The car must never drive faster than it can see: if the visible track ends 0.5 m ahead (a sharp
curve, the line leaves the picture), and it needs at least 0.8 s to react, it may drive at most
0.5 / 0.8 = 0.6 m/s.

Default camera values are the simulator's (sim/config.py). For the real car they can be estimated
from one picture: the row where the floor meets the horizon gives the tilt.
"""

import math
from dataclasses import dataclass


@dataclass
class CameraGeometry:
    """The camera's height, tilt and view angle; turns a picture row into a distance."""

    height: float = 0.035        # camera height above the floor [m]
    pitch_down: float = -3.0     # tilt below the horizon [deg]; negative = tilted up
    hfov: float = 120.0          # horizontal field of view [deg] (equidistant fisheye)
    forward_offset: float = 0.03 # camera ahead of the rear axle [m]
    max_distance: float = 3.0    # never report more than this [m]

    def ground_distance(self, x: float, y: float, width: int, height: int) -> float:
        """Distance on the floor [m] from the car to the point seen at pixel (x, y). inf above the horizon."""
        f = (width / 2) / math.radians(self.hfov / 2)
        u, v = x - width / 2, y - height / 2
        r = math.hypot(u, v)
        theta = r / f
        phi = math.atan2(v, u)
        xc, yc, zc = math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)
        p = math.radians(self.pitch_down)
        fwd = -yc * math.sin(p) + zc * math.cos(p)
        left = -xc
        up = -yc * math.cos(p) - zc * math.sin(p)
        if up >= -1e-6:
            return math.inf
        t = self.height / -up
        d = math.hypot(self.forward_offset + t * fwd, t * left)
        return min(d, self.max_distance)


def visible_distance(lane, camera: CameraGeometry) -> float:
    """How far ahead the middle line is visible [m] (0 if it is not seen)."""
    if not lane.found or not lane.frame_w:
        return 0.0
    fx = lane.frame_w / 2 + lane.far * lane.frame_w / 2
    return camera.ground_distance(fx, lane.far_y, lane.frame_w, lane.frame_h)

"""The floor in front of the REAL car: where on the mat a pixel is, and how to steer along a path on the mat.

The camera looks along the floor from 3.5 cm height, so in the picture a dash lying across looks as long as a solid
line, and a far solid line looks as short as a dash. On the floor there is no confusion: the dashes of the class mat
are 1.3 - 4.5 cm long with gaps of 1 - 3 cm, the solid lines are much longer.

All numbers of the car (lens, steering, motor) are the measured ones in sim/real_car.py - one place for both the
simulator and the driver.
"""

import math
from functools import lru_cache

import numpy as np

from sim.real_car import (C, CAMERA_HEIGHT, K, LENS, P, T0, SERVO_TAU, TAU_DOWN, TAU_UP, curvature, steady_speed)
from src.car_link import CarLinkConfig, to_bytes

SCALE_MIN, SCALE_MAX = 0.5, 3.5               # real speed / speed of the motor curve: never believed outside this
SCALE_TAU = 0.5                               # how fast that ratio is learned [s]
BATTERY_TAU = 2.5                             # the same ratio, slow and steady: the battery, not a seam or a bad picture
MAX_FLOOR = 0.80                              # farther points are too uncertain [m]


@lru_cache(maxsize=8)
def floor_map(width: int, height: int):
    """(right, ahead) of every pixel, in meters from the camera, along the CAMERA's direction; nan above the
    horizon and beyond MAX_FLOOR."""
    scale = width / 640.0
    focal = LENS["focal"] * scale
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    x = (u - width / 2 - LENS["center_x"] * scale) / focal
    y = (v - height / 2 - LENS["center_y"] * scale) / focal
    r = np.hypot(x, y) + 1e-9
    theta = r.copy()
    for _ in range(20):
        theta = r / (1 + LENS["k1"] * theta ** 2 + LENS["k2"] * theta ** 4)
    side, down, front = np.sin(theta) * x / r, np.sin(theta) * y / r, np.cos(theta)
    p = math.radians(-LENS["pitch_down"])                            # > 0: the camera looks a little up
    down, front = math.cos(p) * down - math.sin(p) * front, math.sin(p) * down + math.cos(p) * front
    with np.errstate(divide="ignore", invalid="ignore"):
        right, ahead = CAMERA_HEIGHT * side / down, CAMERA_HEIGHT * front / down
    bad = (down <= 1e-3) | (np.hypot(right, ahead) > MAX_FLOOR)
    right[bad] = ahead[bad] = np.nan
    return right.astype(np.float32), ahead.astype(np.float32)


def to_car(points):
    """Camera floor points (right, ahead) -> the car's own axes: from the rear axle, along the driving direction."""
    p = np.asarray(points, float).reshape(-1, 2)
    a = math.radians(LENS["yaw_left"])                               # the camera looks this much to the left
    right = p[:, 0] * math.cos(a) - p[:, 1] * math.sin(a)
    ahead = p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a) + LENS["forward_offset"]
    return np.column_stack([right, ahead])


def speed_percent(speed: float, curve: float, link: CarLinkConfig) -> float:
    """The Speed % that gives this speed [m/s] on this curve [1/m]. In a tight curve the scrubbing wheels need
    much more throttle: at a fixed Speed of 25 % the car almost stops there."""
    throttle = T0 + C * abs(curve) + (max(speed, 0.0) / K) ** (1 / P)
    low, high = link.throttle_deadband, link.throttle_forward_max
    return float(np.clip((throttle - low) / (high - low) * 100.0, 0.0, 100.0))


def percent_speed(percent: float, curve: float, link: CarLinkConfig) -> float:
    """The speed [m/s] of the motor curve at this Speed % on this curve [1/m]: the opposite of speed_percent."""
    return max(0.0, steady_speed(to_bytes(50.0, percent, link)[1] - link.throttle_stop, abs(curve)))


def meters_ahead(point, frame_w: int, frame_h: int):
    """How far from the camera a picture point lies on the floor [m], or None (above the horizon / too far)."""
    if point is None or not frame_w or not frame_h:
        return None
    _, ahead = floor_map(640, 360)
    value = ahead[int(np.clip(point[1] * 360 / frame_h, 0, 359)), int(np.clip(point[0] * 640 / frame_w, 0, 639))]
    return float(value) if np.isfinite(value) else None


class FloorSteering:
    """Pure pursuit on the floor, for a picture that is `delay` old.

    The picture shows where the line WAS. The car's own commands of the last moments and its measured motion say how
    it has moved since; the path is moved back by that. Then: which circle leads from the rear axle to the point of
    the path that is `reach` away, and which Wheel % gives that circle."""

    def __init__(self, reach: float, delay: float, link: CarLinkConfig = None):
        """`reach` = how far ahead the target point is [m], `delay` = age of the picture [s]."""
        self.reach, self.delay = reach, delay
        self.link = link or CarLinkConfig()
        self.scale = 1.0                      # real speed / speed of the motor curve, learned while driving (kept in reset():
                                              # it is the same battery)
        self.battery = 1.0                    # the same, slow (BATTERY_TAU): how strong the battery is today
        wheels = np.linspace(0, 100, 201)
        self._wheels = wheels
        self._curves = np.array([curvature(to_bytes(w, 20, self.link)[0]) for w in wheels])
        self.reset()

    def reset(self):
        """Forget the path and the motion, but not how strong the battery is."""
        self._moves = []                      # (dt, distance, turned right) of the last frames
        self._speed, self._curve = 0.0, 0.0
        self._path = None                     # the last path seen, moved along with the car
        self._blind = 0.0                     # distance driven since it was seen [m]
        self.bend = 0.0                       # curvature of the circle to the target [1/m], + = right
        self._model = 0.0                     # speed by the motor curve alone [m/s]
        self._past = []                       # (dt, _model) of the last frames

    def moved(self, wheel: float, speed: float, dt: float):
        """Call every frame with the command that was active during the last dt."""
        dt = min(dt, 0.5)
        steer, throttle = to_bytes(wheel, speed, self.link)
        self._curve += (curvature(steer) - self._curve) * (1 - math.exp(-dt / SERVO_TAU))
        goal = steady_speed(throttle - self.link.throttle_stop, self._curve)
        tau = TAU_UP if goal > self._model else TAU_DOWN
        self._model += (goal - self._model) * (1 - math.exp(-dt / tau))
        self._past.append((dt, self._model))
        while len(self._past) > 1 and sum(m[0] for m in self._past[1:]) >= self.delay:
            self._past.pop(0)
        self._speed = self._model * self.scale
        distance = self._speed * dt
        self._moves.append((dt, distance, distance * self._curve))
        if self._path is not None:
            self._path = self._move(self._path, distance, distance * self._curve)
            self._blind += distance
        while len(self._moves) > 1 and sum(m[0] for m in self._moves[1:]) >= self.delay:
            self._moves.pop(0)

    def measured(self, speed: float, dt: float):
        """The speed seen in the picture (src/speed_meter.py). The picture is `delay` old, so it is compared with what
        the motor curve said then. Battery, dust and seams change the ratio, so it is learned all the time."""
        model = self._past[0][1] if self._past else 0.0
        if model < 0.015 or not -0.05 < speed < 1.5:                  # standing or starting: says nothing
            return
        ratio = min(max(speed / model, SCALE_MIN), SCALE_MAX)
        self.scale += (ratio - self.scale) * (1 - math.exp(-min(dt, 0.2) / SCALE_TAU))
        if 0.02 <= dt <= 0.1:                                         # frames that came in a burst say nothing about speed
            self.battery += (min(ratio, 2.0) - self.battery) * (1 - math.exp(-dt / BATTERY_TAU))

    def curve_of(self, wheel: float) -> float:
        """The curvature [1/m] this Wheel % drives, + = right."""
        return float(np.interp(wheel, self._wheels, self._curves))

    def moved_since_picture(self) -> float:
        """Meters driven since the picture that is seen now was taken."""
        return float(sum(m[1] for m in self._moves))

    def path_now(self, path):
        """The path (camera points of an old picture) seen from where the car is now."""
        p = to_car(path)
        left = self.delay
        moves = []
        for dt, distance, turn in reversed(self._moves):
            k = min(1.0, left / dt) if dt > 0 else 0.0
            moves.append((distance * k, turn * k))
            left -= dt * k
            if left <= 1e-6:
                break
        for distance, turn in reversed(moves):
            p = self._move(p, distance, turn)
        return p

    @staticmethod
    def _move(p, distance, turn):
        """Points in the car's axes after it drove `distance` and turned right by `turn` [rad]."""
        half = turn / 2
        p = p - (distance * math.sin(half), distance * math.cos(half))
        c, s = math.cos(turn), math.sin(turn)
        return np.column_stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c])

    def wheel(self, path):
        """Wheel % to follow the path that is seen now, or None if it is not usable."""
        if len(path) < 2:
            return None
        self._path, self._blind = self.path_now(path), 0.0
        return self._steer(self._path)

    def wheel_from_memory(self, farthest: float):
        """The line is not seen (in a tight curve it leaves the picture): keep following it as it was last seen,
        for at most `farthest` meters. None = nothing to follow."""
        if self._path is None or self._blind > farthest:
            return None
        return self._steer(self._path)

    def _steer(self, p):
        """Wheel % to the point of path `p` that is `reach` away."""
        near = self._circle(p, self.reach)
        if near is None:
            return None
        self.bend, angle = near
        if abs(angle) > math.pi / 2:                                  # beside or behind: the hardest turn that way
            return 100.0 if angle > 0 else 0.0
        return float(np.interp(self.bend, self._curves, self._wheels))

    @staticmethod
    def _circle(p, reach):
        """(curvature, direction) of the circle from the rear axle to the point of path p that is `reach` away."""
        # longer than what is seen: go on in the last direction, bending as before
        for _ in range(12):
            a, b = p[-2], p[-1]
            step = b - a
            size = np.hypot(*step)
            if size < 1e-4 or np.hypot(*b) > reach + 0.05:
                break
            turn = 0.0
            if len(p) >= 3:
                old = p[-2] - p[-3]
                turn = math.atan2(old[0] * step[1] - old[1] * step[0], float(old @ step)) * 0.5
                turn = float(np.clip(turn, -0.35, 0.35))
            c, s = math.cos(turn), math.sin(turn)
            step = np.array([step[0] * c - step[1] * s, step[0] * s + step[1] * c]) / size * min(size, 0.04)
            p = np.vstack([p, b + step])
        t = np.concatenate([np.linspace(0, 1, 8, endpoint=False)[:, None] * (b - a) + a for a, b in zip(p, p[1:])])
        far = np.hypot(t[:, 0], t[:, 1])
        near = int(np.argmin(far))
        beyond = np.flatnonzero(far[near:] >= reach)
        target = t[near + beyond[0]] if len(beyond) else t[-1]
        d2 = float(target @ target)
        if d2 < 1e-5:
            return None
        angle = math.atan2(target[0], target[1])
        return 2 * float(target[0]) / d2, angle

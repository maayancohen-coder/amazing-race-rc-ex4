"""Simulator: track + car + FPV camera, with lap timing and lane-departure tracking.

Usage:
    sim = Simulator("oval", style="white")
    frame, state = sim.reset()
    while True:
        frame, state = sim.step(wheel=50, speed=40)
"""

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from sim.camera import FisheyeCamera
from sim.car import Car
from sim.config import SimConfig
from sim.track import STYLES, Track
from sim.violations import ViolationMonitor


@dataclass
class SimState:
    """Ground truth, as known by the simulator (the controller does not see it)."""
    time: float = 0.0
    frame: int = 0
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    speed_mps: float = 0.0
    wheel: float = 50.0
    speed: float = 0.0
    offset: float = 0.0              # lateral offset from the middle line, left positive [m]
    distance: float = 0.0            # distance along the track from the start line [m]
    lap: int = 0                     # completed laps
    lap_times: list = field(default_factory=list)
    lap_time: float = 0.0            # time in the current lap [s]
    lane_departure: bool = False     # the car is over a solid boundary right now
    departures: int = 0              # number of lane departures so far
    collision: bool = False          # the car is touching an obstacle right now
    collisions: int = 0
    new_violations: list = field(default_factory=list)   # violations that started in this step


class Simulator:
    def __init__(self, track: str = "oval", style: str = "white", obstacles: bool = False,
                 config: SimConfig = None):
        self.cfg = config or SimConfig()
        self.track = Track.load(track)
        if not obstacles:
            self.track.obstacles = []
        self.style = style
        self.texture, self.origin = self.track.render(style, self.cfg.render)
        self.floor_color = STYLES[style]["floor"]
        self.camera = FisheyeCamera(self.cfg.camera)
        self._minimap = None
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self):
        x, y, heading = self.track.start_pose()
        self.car = Car(self.cfg.car, x, y, heading)
        self.state = SimState(x=x, y=y, heading=heading)
        self.violations = ViolationMonitor()
        self._index = 0
        self._passed_half = False
        self._frames = deque()       # (time, frame) for the video delay
        return self._delayed(self.render()), self.state

    def _delayed(self, frame):
        """Return the frame the camera took `camera.delay` seconds ago (the newest one that old)."""
        delay = self.cfg.camera.delay
        if delay <= 0:
            return frame
        now = self.state.time
        self._frames.append((now, frame))
        while len(self._frames) > 1 and self._frames[1][0] <= now - delay + 1e-9:
            self._frames.popleft()
        return self._frames[0][1]

    def step(self, wheel: float, speed: float, dt: float = 1 / 30):
        wheel, speed = Car.clamp_commands(wheel, speed, self.cfg.car.max_reverse)
        car = self.car.step(wheel, speed, dt)
        st = self.state
        st.time += dt
        st.lap_time += dt
        st.frame += 1
        st.x, st.y, st.heading, st.speed_mps = car.x, car.y, car.heading, car.speed
        st.wheel, st.speed = wheel, speed

        pos = self.track.locate(car.x, car.y, hint=self._index)
        self._update_laps(pos.index)
        st.offset, st.distance = pos.offset, pos.distance

        half_track = self.track.width / 2 + self.cfg.render.line_width / 2
        outside = abs(pos.offset) + self.cfg.car.width / 2 > half_track
        if outside and not st.lane_departure:
            st.departures += 1
        st.lane_departure = outside

        hit = any(math.hypot(car.x - ob.x, car.y - ob.y) < ob.size / 2 + self.cfg.car.width / 2
                  for ob in self.track.obstacles)
        if hit and not st.collision:
            st.collisions += 1
        st.collision = hit

        direction_error = math.atan2(math.sin(car.heading - pos.heading), math.cos(car.heading - pos.heading))
        st.new_violations = self.violations.update(
            st.time, st.frame, dt, pos.offset, self.track.width / 2, self.cfg.car.width / 2,
            self.cfg.render.line_width / 2, hit, direction_error, car.speed)

        return self._delayed(self.render()), st

    def _update_laps(self, index: int):
        n = len(self.track.centerline)
        if n * 0.4 < index < n * 0.6:
            self._passed_half = True
        crossed_start = self._index > n * 0.9 and index < n * 0.1
        if crossed_start and self._passed_half:
            self.state.lap += 1
            self.state.lap_times.append(self.state.lap_time)
            self.state.lap_time = 0.0
            self._passed_half = False
        self._index = index

    # ---------------------------------------------------------------- rendering
    def render(self, noise: bool = True):
        st = self.state
        frame = self.camera.render(self.texture, self.origin, self.floor_color,
                                   st.x, st.y, st.heading, noise_std=0.0)
        if self.track.obstacles:
            c, s = math.cos(st.heading), math.sin(st.heading)
            boxes = []
            for ob in self.track.obstacles:
                dx, dy = ob.x - st.x, ob.y - st.y
                boxes.append((dx * c + dy * s, -dx * s + dy * c, ob.size, ob.color))
            self.camera.draw_boxes(frame, boxes)
        if noise:
            frame = self.camera.add_noise(frame)
        return frame

    def render_topdown(self, size: int = 300):
        """Small map of the whole track with the car's position (for debugging and telemetry)."""
        if self._minimap is None:
            h, w = self.texture.shape[:2]
            scale = size / max(h, w)
            self._minimap = (cv2.resize(self.texture, (int(w * scale), int(h * scale)),
                                        interpolation=cv2.INTER_AREA), scale)
        img, scale = self._minimap
        img = img.copy()
        x0, y1, ppm = self.origin
        st = self.state
        cx, cy = (st.x - x0) * ppm * scale, (y1 - st.y) * ppm * scale
        tip = (cx + 12 * math.cos(st.heading), cy - 12 * math.sin(st.heading))
        color = (0, 0, 255) if st.lane_departure else (0, 200, 0)
        cv2.circle(img, (int(cx), int(cy)), 5, color, -1)
        cv2.line(img, (int(cx), int(cy)), (int(tip[0]), int(tip[1])), color, 2)
        return img

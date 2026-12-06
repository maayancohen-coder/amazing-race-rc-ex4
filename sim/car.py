"""Car dynamics: a kinematic bicycle model driven by Wheel and Speed commands.

Wheel: 0% = full left, 50% = straight, 100% = full right.
Speed: 0% = stop, 100% = max speed. No reverse.
The pose (x, y) is the middle of the rear axle; heading is measured
counter-clockwise from the world x axis.
"""

import math
from dataclasses import dataclass

from sim.config import CarConfig


@dataclass
class CarState:
    x: float
    y: float
    heading: float
    speed: float = 0.0   # [m/s]
    steer: float = 0.0   # front wheel angle, positive = left [rad]


class Car:
    def __init__(self, cfg: CarConfig, x: float, y: float, heading: float):
        self.cfg = cfg
        self.state = CarState(x, y, heading)

    @staticmethod
    def clamp_commands(wheel: float, speed: float):
        return min(max(wheel, 0.0), 100.0), min(max(speed, 0.0), 100.0)

    def step(self, wheel: float, speed: float, dt: float) -> CarState:
        wheel, speed = self.clamp_commands(wheel, speed)
        cfg, st = self.cfg, self.state

        # Wheel > 50% steers right, which is a negative (clockwise) angle
        st.steer = -(wheel - 50.0) / 50.0 * math.radians(cfg.max_steer)

        target_speed = speed / 100.0 * cfg.max_speed
        alpha = min(1.0, dt / cfg.speed_time_constant)
        st.speed += alpha * (target_speed - st.speed)

        st.x += st.speed * math.cos(st.heading) * dt
        st.y += st.speed * math.sin(st.heading) * dt
        st.heading += st.speed / cfg.wheelbase * math.tan(st.steer) * dt
        st.heading = math.atan2(math.sin(st.heading), math.cos(st.heading))
        return st

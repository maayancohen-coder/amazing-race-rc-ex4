"""Car dynamics: a kinematic bicycle model driven by Wheel and Speed commands.
(The real car's measured motion is in sim/real_car.py; Car uses it when cfg.measured is on.)

Wheel: 0% = full left, 50% = straight, 100% = full right.
Speed: 0% = stop, 100% = max forward speed, negative values = reverse
(limited to -max_reverse %).
The pose (x, y) is the middle of the rear axle; heading is measured
counter-clockwise from the world x axis.
"""

import math
from dataclasses import dataclass

from sim.config import CarConfig


@dataclass
class CarState:
    """Where the car is and how fast it moves."""

    x: float
    y: float
    heading: float
    speed: float = 0.0   # [m/s]
    steer: float = 0.0   # front wheel angle, positive = left [rad]
    sliding: bool = False  # turning harder than the tires can hold (too fast for the curve)


class Car:
    """The simulated car: Wheel % and Speed % in, a new position out. Ideal, or with the measured motion of the real
    car."""

    def __init__(self, cfg: CarConfig, x: float, y: float, heading: float, rng=None):
        """Put the car at (x, y) [m], pointing to `heading` [rad]. `rng` makes the small differences between runs."""
        self.cfg = cfg
        self.state = CarState(x, y, heading)
        self.real = None
        if cfg.measured:
            from sim.real_car import RealCarMotion
            self.real = RealCarMotion(rng, vary=cfg.vary)

    @staticmethod
    def clamp_commands(wheel: float, speed: float, max_reverse: float = CarConfig.max_reverse):
        """Keep Wheel in 0..100 % and Speed in -max_reverse..100 %."""
        return min(max(wheel, 0.0), 100.0), min(max(speed, -max_reverse), 100.0)

    def step(self, wheel: float, speed: float, dt: float, on_step=None) -> CarState:
        """on_step(h, state) is called after every small step of the real car's motion."""
        cfg, st = self.cfg, self.state
        wheel, speed = self.clamp_commands(wheel, speed, cfg.max_reverse)
        if self.real is not None:
            self.real.command(wheel, speed)
            self.real.move(st, dt, on_step)
            st.steer = -math.atan(self.real.curve * cfg.wheelbase)
            st.sliding = False
            return st

        # Wheel > 50% steers right, which is a negative (clockwise) angle
        side = cfg.steer_right if wheel > 50.0 else cfg.steer_left
        st.steer = -(wheel - 50.0) / 50.0 * math.radians(cfg.max_steer) * side

        target_speed = speed / 100.0 * cfg.max_speed
        alpha = min(1.0, dt / cfg.speed_time_constant)
        st.speed += alpha * (target_speed - st.speed)

        st.x += st.speed * math.cos(st.heading) * dt
        st.y += st.speed * math.sin(st.heading) * dt
        yaw_rate = st.speed / cfg.wheelbase * math.tan(st.steer)
        # tire grip: the car cannot turn sharper than grip / speed allows - too fast in a curve
        # and it slides wide (understeer), like a real car
        max_yaw = cfg.grip / max(abs(st.speed), 1e-3)
        st.sliding = abs(yaw_rate) > max_yaw
        if st.sliding:
            yaw_rate = math.copysign(max_yaw, yaw_rate)
        st.heading += yaw_rate * dt
        st.heading = math.atan2(math.sin(st.heading), math.cos(st.heading))
        return st

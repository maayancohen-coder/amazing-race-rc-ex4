"""Simulator configuration: camera, car and rendering parameters.

All lengths are in meters, all angles in degrees (converted internally).
Values are initial estimates from the course FPV videos and will be
calibrated against the real car (see docs/simulation-review.md, section 6).
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CameraConfig:
    width: int = 640                 # output image width [px]
    height: int = 360                # output image height [px]
    horizontal_fov: float = 120.0    # horizontal field of view [deg]
    height_above_ground: float = 0.035  # camera height [m]
    pitch_down: float = -3.0         # camera tilt below the horizon [deg]; negative = tilted up
    forward_offset: float = 0.03     # camera position ahead of the rear axle [m]
    noise_seed: Optional[int] = None  # random camera noise; a fixed number makes a run repeatable
    max_view_distance: float = 3.0   # ground beyond this distance is not drawn [m]
    delay: float = 0.0               # video delay [s]: the program gets the picture from this long ago, like the
                                     # real car's WiFi camera (measure it with src/measure_latency.py)


@dataclass
class CarConfig:
    wheelbase: float = 0.06          # distance between axles [m]
    width: float = 0.04              # car body width [m]
    max_steer: float = 30.0          # steering angle at Wheel = 0% / 100% [deg]
    steer_left: float = 1.0          # fraction of max_steer reached to the left (the real car turns less left)
    steer_right: float = 1.0         # fraction of max_steer reached to the right
    max_speed: float = 1.2           # speed at Speed = 100% [m/s]
    speed_time_constant: float = 0.25  # how fast the speed follows the command [s]
    max_reverse: float = 50.0        # strongest reverse command allowed [%] (Speed = -50%)
    grip: float = 2.5                # max sideways acceleration before the tires slide [m/s^2]


@dataclass
class RenderConfig:
    pixels_per_meter: int = 800      # resolution of the top-down track texture
    line_width: float = 0.008        # width of painted lines [m]
    dash_length: float = 0.02        # length of one dash in the middle line [m]
    dash_gap: float = 0.03           # gap between dashes [m]
    paper_margin: float = 0.06       # white paper visible outside the boundaries [m]


@dataclass
class SimConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    car: CarConfig = field(default_factory=CarConfig)
    render: RenderConfig = field(default_factory=RenderConfig)


def real_car_config() -> SimConfig:
    """A simulator car with the real car's handicaps (measured on the mat, 14.12):
    - video 188 ms late (results/latency.json)
    - turning circle 2.85 car lengths to the right, 4.5 to the left at full byte range (measured, docs/turns.md)
    Used to develop the driver for the real car in the simulator (benchmark / drive_sim --real-car)."""
    cfg = SimConfig()
    cfg.camera.delay = 0.188
    # MEASURED 2026-12-20 (docs/turns.md, throttle 16 %, filmed from above): turning circle (car centre)
    # 2.85 car lengths to the RIGHT (byte 0x40), 4.5 car lengths to the LEFT (byte 0x7F, the car_link default).
    # With wheelbase ~0.62 car length: right ~24 deg, left ~0.63 of it (2.85 / 4.5).
    cfg.car.max_steer = 24.0
    cfg.car.steer_left = 0.63
    cfg.car.steer_right = 1.0
    return cfg

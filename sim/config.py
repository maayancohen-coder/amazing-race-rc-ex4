"""Simulator configuration: camera, car and rendering parameters.

All lengths are in meters, all angles in degrees (converted internally).
Values are initial estimates from the course FPV videos and will be
calibrated against the real car (see docs/simulation-review.md, section 6).
"""

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    width: int = 640                 # output image width [px]
    height: int = 360                # output image height [px]
    horizontal_fov: float = 120.0    # horizontal field of view [deg]
    height_above_ground: float = 0.035  # camera height [m]
    pitch_down: float = -3.0         # camera tilt below the horizon [deg]; negative = tilted up
    forward_offset: float = 0.03     # camera position ahead of the rear axle [m]
    max_view_distance: float = 3.0   # ground beyond this distance is not drawn [m]
    delay: float = 0.0               # video delay [s]: the program gets the picture from this long ago, like the
                                     # real car's WiFi camera (measure it with src/measure_latency.py)


@dataclass
class CarConfig:
    wheelbase: float = 0.06          # distance between axles [m]
    width: float = 0.04              # car body width [m]
    max_steer: float = 30.0          # steering angle at Wheel = 0% / 100% [deg]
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

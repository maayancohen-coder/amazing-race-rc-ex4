"""Simulator configuration: camera, car and rendering parameters.

All lengths are in meters, all angles in degrees (converted internally).
Two cars:
    SimConfig()          the IDEAL car: simple, no delay, wide tracks. For unit tests and comparisons.
    real_car_config()    the REAL car: lens, steering, motor, delay, WiFi and room measured from the real
                         runs (sim/real_car.py, docs/real-simulator.md). This is what src.drive uses.
"""

from dataclasses import dataclass, field
from typing import Optional

from sim import real_car


@dataclass
class CameraConfig:
    """The lens, its place on the car, the video delay and the noise of the picture."""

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
    # the lens: angle from the optical axis t -> radius in the picture = focal * (t + k1 t^3 + k2 t^5) [px at `width`]
    focal: Optional[float] = None    # None = from horizontal_fov (equidistant lens)
    k1: float = 0.0
    k2: float = 0.0
    center_x: float = 0.0            # the optical axis is not in the middle of the picture [px]
    center_y: float = 0.0
    yaw_left: float = 0.0            # the camera looks this much to the left of the driving direction [deg]
    # the picture itself (realistic simulator)
    tint: bool = False               # measured colors: dark corners, blue / purple at the left and the bottom
    exposure: float = 0.0            # motion blur: time the picture is exposed [s]
    jpeg_quality: int = 0            # video compression (0 = none)


@dataclass
class CarConfig:
    """The size of the car and how it answers to Wheel and Speed."""

    wheelbase: float = 0.06          # distance between axles [m]
    width: float = 0.04              # car body width [m]
    max_steer: float = 30.0          # steering angle at Wheel = 0% / 100% [deg]
    steer_left: float = 1.0          # fraction of max_steer reached to the left (the real car turns less left)
    steer_right: float = 1.0         # fraction of max_steer reached to the right
    max_speed: float = 1.2           # speed at Speed = 100% [m/s]
    speed_time_constant: float = 0.25  # how fast the speed follows the command [s]
    max_reverse: float = 50.0        # strongest reverse command allowed [%] (Speed = -50%)
    grip: float = 2.5                # max sideways acceleration before the tires slide [m/s^2]
    measured: bool = False           # True: move like the real car (sim/real_car.py), not like the values above
    vary: bool = True                # ... with a slightly different battery and trim in every run


@dataclass
class RenderConfig:
    """How the track is painted: resolution and sizes of the lines."""

    pixels_per_meter: int = 800      # resolution of the top-down track texture
    line_width: float = 0.008        # width of painted lines [m]
    dash_length: float = 0.02        # length of one dash in the middle line [m]
    dash_gap: float = 0.03           # gap between dashes [m]
    paper_margin: float = 0.06       # white paper visible outside the boundaries [m]
    wobble: float = 0.0              # lines drawn by hand: they wander this much [m]


@dataclass
class LinkConfig:
    """What the WiFi does to the video (realistic simulator)."""
    uneven_frames: bool = False      # time between frames as measured on the real car, with short freezes
    command_timeout: float = 0.5     # no picture = no command for this long: the car stops by itself [s]


@dataclass
class SimConfig:
    """All settings of one simulator run."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    car: CarConfig = field(default_factory=CarConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    link: LinkConfig = field(default_factory=LinkConfig)
    room: bool = False               # draw the room (desks, walls, shoes) as real objects, not as a far picture
    rescue_after: float = 0.0        # car off the mat, or standing still, this long (off the road but still on the
                                     # mat: 3 times longer): somebody puts it back on the middle line, like in the
                                     # real tests (0 = never) [s]
    seed: Optional[int] = None       # a fixed number makes a run repeatable


def real_car_config(seed: Optional[int] = None, vary: bool = True) -> SimConfig:
    """A simulator that behaves like the real car on the class mat (docs/real-simulator.md says how each number
    was measured). `vary` = small differences between runs (battery, steering trim, dust)."""
    lens = real_car.LENS
    return SimConfig(
        camera=CameraConfig(focal=lens["focal"], k1=lens["k1"], k2=lens["k2"], center_x=lens["center_x"],
                            center_y=lens["center_y"], pitch_down=lens["pitch_down"], yaw_left=lens["yaw_left"],
                            forward_offset=lens["forward_offset"], height_above_ground=real_car.CAMERA_HEIGHT,
                            max_view_distance=8.0, delay=0.188, noise_seed=seed, tint=True, exposure=0.02,
                            jpeg_quality=55),
        car=CarConfig(wheelbase=0.0465, width=0.035, measured=True, vary=vary),
        render=RenderConfig(pixels_per_meter=1200),
        link=LinkConfig(uneven_frames=True), room=True, rescue_after=3.0, seed=seed)

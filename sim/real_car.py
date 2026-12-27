"""The REAL car and its camera, measured from its own recorded videos (docs/real-simulator.md).

Everything the realistic simulator knows about the real car is in this file, so when the car changes (new
battery, new steering trim) only the numbers here are measured again:

    lens / camera pose      LENS                (from the full-lock circles, manual_20261220_*)
    steering byte -> curve  STEER_CURVE         (circles + the runs of 2026-12-22)
    throttle byte -> speed  steady_speed()      (video odometry of 8 runs, checked on manual_20261222_003602)
    time between frames     FRAME_MS            (telemetry.csv of the real runs)
    colors of the picture   TINT                (mean color of the mat in each part of the picture)

The commands go through src/car_link.to_bytes - the same function that talks to the real car. So a change in
the steering center, range or throttle limits there changes the simulator too.

LENGTHS: the video gives lengths in "camera heights". One camera height = 3.5 cm (the mat is a 70 x 100 cm board
and it comes out 18.9 x 27.6 camera heights: 3.6-3.7 cm; the floor tiles give 3.3 cm).
"""

import math

import numpy as np

CAMERA_HEIGHT = 0.035            # [m]

# r = focal * (t + k1 t^3 + k2 t^5), t = angle from the optical axis; pixels of a 640 x 360 picture
LENS = {"focal": 271.4, "k1": 0.284, "k2": -0.094, "center_x": -30.0, "center_y": 15.0,
        "pitch_down": -3.0, "yaw_left": 8.9, "forward_offset": 0.0325}

# steering byte -> curvature of the rear axle's path [1/m], + = right. Straight at 0x70 (112).
_BYTES = [1, 32, 64, 90, 112, 125, 135, 155, 165, 175, 192, 207]
_CURVE = [-6.14, -5.40, -4.46, -2.29, 0.0, 0.86, 1.71, 4.71, 5.71, 6.86, 8.71, 9.50]


def curvature(steer_byte: float) -> float:
    """The measured curvature [1/m] at this steering byte."""
    return float(np.interp(steer_byte, _BYTES, _CURVE))


# speed = K * (throttle - T0 - C * |curvature|) ^ P, throttle = byte - 0x80. The motor is weak: in a tight curve the
# scrubbing wheels take most of its force, so the same throttle that gives 10 cm/s on a straight gives 2 cm/s there.
K, T0, C, P = 0.0001863, 8.35, 0.388, 2.571
MEASURED_THROTTLE = 28.0         # highest throttle ever recorded; above it the line is continued straight ...
TOP_SPEED = 1.2                  # ... up to this [m/s] (a guess: never measured)
BATTERY = (1.0, 2.5)             # real speed / this curve: 1.0 - 1.6 in the runs it was measured on, 2.3 - 3.0 in
                                 # real_20261222_223326 (src/speed_meter.py). Every simulated run gets its own.
TAU_UP, TAU_DOWN = 0.32, 0.40    # how fast the speed follows [s]
ACTUATION_DELAY = 0.03           # command sent -> wheels and motor start to react [s]
SERVO_TAU = 0.05                 # how fast the front wheels turn [s]


def steady_speed(throttle: float, curve: float) -> float:
    """Speed after a while at this throttle (byte - 0x80, negative = reverse) and curvature [1/m]."""
    force = abs(throttle) - T0 - C * abs(curve)
    if force <= 0:
        return 0.0
    limit = MEASURED_THROTTLE - T0
    if force <= limit:
        speed = K * force ** P
    else:
        speed = K * limit ** P * (1 + P * (force - limit) / limit)
    return math.copysign(min(speed, TOP_SPEED), throttle)


# time between two frames [ms] at these percentiles (WiFi: ~30 FPS with many dropped frames, ~24 FPS on average)
_PERCENT = [0, 10, 50, 75, 90, 97, 99, 100]
FRAME_MS = [18, 27, 32, 44, 71, 115, 185, 235]
STALLS_PER_MINUTE = 0.35         # the video freezes completely ...
STALL_SECONDS = (1.4, 2.1)       # ... for this long (0.5 s without a command and the car stops by itself) ...
BROKEN_FRAMES = 8                # ... and comes back with this many broken pictures


def frame_interval(rng) -> float:
    """A random time to the next frame [s], spread like the real WiFi video."""
    return float(np.interp(rng.uniform(0, 100), _PERCENT, FRAME_MS)) / 1000.0


# color gains (blue, green, red) of the pink MAT in the picture: rows = 60 / 70 / 83 / 97 % of the height, 9 columns left to right
TINT = np.array([
    [[.97, .90, .66], [.97, 1.0, .80], [.97, 1.08, .88], [.94, 1.08, .91], [.92, 1.05, .92], [.92, 1.04, .91],
     [.92, 1.01, .87], [.89, .93, .78], [.85, .85, .69]],
    [[.98, .88, .67], [.96, .96, .79], [.99, 1.08, .90], [.98, 1.09, .96], [.96, 1.06, .98], [.96, 1.06, .97],
     [.96, 1.03, .92], [.91, .94, .81], [.89, .86, .71]],
    [[.97, .85, .66], [.97, .93, .79], [1.01, 1.01, .91], [1.01, 1.03, .98], [1.0, 1.03, 1.01], [.99, 1.01, 1.0],
     [.96, .97, .93], [.92, .90, .81], [.89, .82, .71]],
    [[.94, .72, .61], [.97, .82, .75], [1.02, .90, .87], [1.01, .95, .95], [1.0, .96, .99], [.99, .93, .97],
     [.96, .90, .90], [.90, .82, .77], [.88, .74, .68]]], np.float32)
TINT_ROWS = (0.60, 0.70, 0.83, 0.97)
# ... and of everything grey (measured on the floor): the same in every row
FLOOR_TINT = np.array([[.76, .62, .54], [.87, .77, .72], [.91, .85, .82], [.95, .92, .92], [.99, .97, .98],
                       [1.0, .99, 1.0], [1.03, .98, .95], [1.02, .93, .88], [.98, .84, .77]], np.float32)


def tint_map(width: int, height: int, mat: bool = True) -> np.ndarray:
    """Gain of every pixel, (height, width, 3), for the pink mat or for the rest of the picture."""
    if not mat:
        cols = (np.arange(width) + 0.5) / width * 9 - 0.5
        row = np.stack([np.interp(cols, range(9), FLOOR_TINT[:, c]) for c in range(3)], axis=1)
        return np.repeat(row[None], height, axis=0).astype(np.float32)
    rows = np.interp((np.arange(height) + 0.5) / height, TINT_ROWS, range(4))
    cols = (np.arange(width) + 0.5) / width * 9 - 0.5
    lo = np.clip(np.floor(rows).astype(int), 0, 2)
    a = (rows - lo)[:, None, None]
    grid = TINT[lo] * (1 - a) + TINT[lo + 1] * a                       # (height, 9, 3)
    c0 = np.clip(np.floor(cols).astype(int), 0, 7)
    b = np.clip(cols - c0, 0, 1)[None, :, None]
    return (grid[:, c0] * (1 - b) + grid[:, c0 + 1] * b).astype(np.float32)


class RealCarMotion:
    """Moves a CarState (sim/car.py) like the real car. Small time steps; commands act after ACTUATION_DELAY."""

    STEP = 0.005

    def __init__(self, rng=None, vary: bool = True):
        """`vary` = every run gets a slightly different battery and steering trim, like real runs."""
        from src.car_link import CarLinkConfig, to_bytes
        self.link, self.to_bytes = CarLinkConfig(), to_bytes
        self.rng = rng if rng is not None else np.random.default_rng()
        self.vary = vary
        # no two real runs are the same: battery level (speed) and steering trim change from run to run
        self.battery = float(self.rng.uniform(*BATTERY)) if vary else 1.0
        self.trim = float(np.clip(self.rng.normal(0.0, 1.5), -3, 3)) if vary else 0.0
        self.grip_noise = 0.0
        self.curve = 0.0
        self.pending = []                     # (time left until it acts, steer byte, throttle)
        self.steer_byte, self.throttle = float(self.link.steer_center), 0.0
        self.last_bytes = to_bytes(50.0, 0.0, self.link)

    def command(self, wheel: float, speed: float):
        """Remember a command; it starts to work after ACTUATION_DELAY."""
        steer, throttle = self.last_bytes = self.to_bytes(wheel, speed, self.link)
        self.pending.append([ACTUATION_DELAY, steer, throttle - self.link.throttle_stop])

    def move(self, st, dt: float, on_step=None):
        """Drive for `dt` seconds in small steps. `on_step` is called after every step."""
        steps = max(1, int(round(dt / self.STEP)))
        h = dt / steps
        for _ in range(steps):
            for p in self.pending:
                p[0] -= h
            while self.pending and self.pending[0][0] <= 0:
                _, self.steer_byte, self.throttle = self.pending.pop(0)
            target = curvature(self.steer_byte + self.trim)
            self.curve += (target - self.curve) * (1 - math.exp(-h / SERVO_TAU))
            if self.vary:                     # dust, seams of the mat: the speed is never quite steady (+-10 %)
                self.grip_noise += -self.grip_noise * h / 0.4 + 0.10 * math.sqrt(2 * h / 0.4) * self.rng.normal()
            goal = steady_speed(self.throttle, self.curve) * self.battery * max(0.5, 1 + self.grip_noise)
            tau = TAU_UP if abs(goal) > abs(st.speed) else TAU_DOWN
            st.speed += (goal - st.speed) * (1 - math.exp(-h / tau))
            yaw_rate = -st.speed * self.curve            # + = left
            st.x += st.speed * math.cos(st.heading) * h
            st.y += st.speed * math.sin(st.heading) * h
            st.heading = math.remainder(st.heading + yaw_rate * h, 2 * math.pi)
            if on_step is not None:
                on_step(h, st)
        return st

"""Virtual FPV camera: renders what the car's camera sees.

The camera uses an equidistant fisheye model (r = f * theta), mounted low
on the car and slightly tilted down, like the real mini RC car.

For speed, the geometry is precomputed once: for every output pixel we
store the point on the ground it looks at (in the car's own frame) or, if
it looks above the horizon, its direction (azimuth / elevation). Rendering
a frame is then just two cv2.remap calls.
"""

import math

import cv2
import numpy as np

from sim.config import CameraConfig

MAX_THETA = math.radians(100)        # ignore rays more than 100 deg off the optical axis
PANORAMA_TOP = math.radians(60)      # elevation shown at the top of the background
PANORAMA_BOTTOM = math.radians(-15)  # elevation shown at the bottom of the background


def make_room_panorama(width: int = 2048, height: int = 512, seed: int = 7) -> np.ndarray:
    """Procedural 360-degree classroom background: walls, desks, chairs, people's legs.

    It is intentionally cluttered, like the upper half of the real FPV video,
    so that the vision pipeline is tested against distracting shapes.
    """
    rng = np.random.default_rng(seed)
    pano = np.zeros((height, width, 3), np.uint8)
    rows = np.linspace(PANORAMA_TOP, PANORAMA_BOTTOM, height)
    horizon = int(np.argmin(np.abs(rows)))

    # wall gradient and floor
    for r in range(horizon):
        g = int(215 - 40 * r / horizon)
        pano[r] = (g, g, g - 5)
    pano[horizon:] = (66, 70, 78)
    cv2.line(pano, (0, horizon), (width, horizon), (90, 95, 100), 3)

    # ceiling lights and screens
    for _ in range(10):
        x = rng.integers(0, width)
        cv2.rectangle(pano, (x, 5), (x + rng.integers(40, 90), 20), (250, 250, 250), -1)
    for _ in range(3):
        x, w = rng.integers(0, width), rng.integers(150, 260)
        cv2.rectangle(pano, (x, horizon - 200), (x + w, horizon - 90), (235, 232, 225), -1)
        cv2.rectangle(pano, (x, horizon - 200), (x + w, horizon - 90), (60, 60, 60), 3)

    # desks with legs, chairs, boxes, people's legs
    for _ in range(14):
        x, w = rng.integers(0, width), rng.integers(120, 300)
        top = horizon - rng.integers(55, 80)
        cv2.rectangle(pano, (x, top), (x + w, top + 10), (150, 160, 170), -1)
        for lx in range(x + 5, x + w, max(30, w // 4)):
            cv2.line(pano, (lx, top + 10), (lx, horizon + 4), (40, 40, 45), 3)
    for _ in range(8):
        x = rng.integers(0, width)
        cv2.rectangle(pano, (x, horizon - 70), (x + 30, horizon - 30), (35, 35, 40), -1)
        cv2.line(pano, (x + 3, horizon - 30), (x + 3, horizon + 3), (30, 30, 30), 2)
        cv2.line(pano, (x + 27, horizon - 30), (x + 27, horizon + 3), (30, 30, 30), 2)
    for _ in range(5):
        x = rng.integers(0, width)
        cv2.rectangle(pano, (x, horizon - 140), (x + 26, horizon), (60, 45, 40), -1)
        cv2.rectangle(pano, (x + 34, horizon - 140), (x + 60, horizon), (60, 45, 40), -1)
        cv2.rectangle(pano, (x - 4, horizon - 6), (x + 64, horizon + 2), (230, 230, 230), -1)

    return cv2.GaussianBlur(pano, (3, 3), 0)


class FisheyeCamera:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        w, h = cfg.width, cfg.height
        f = (w / 2) / math.radians(cfg.horizontal_fov / 2)

        u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        r = np.hypot(u, v)
        theta = r / f
        phi = np.arctan2(v, u)
        xc, yc, zc = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)

        p = math.radians(cfg.pitch_down)
        fwd = -yc * math.sin(p) + zc * math.cos(p)
        left = -xc
        up = -yc * math.cos(p) - zc * math.sin(p)

        valid = theta < MAX_THETA
        hits_ground = valid & (up < -1e-6)
        t = np.where(hits_ground, cfg.height_above_ground / np.maximum(-up, 1e-6), 0.0)
        ground_fwd = cfg.forward_offset + t * fwd
        ground_left = t * left
        dist = t * np.hypot(fwd, left)

        self.ground_mask = hits_ground & (dist < cfg.max_view_distance)
        self.ground_fwd = ground_fwd.astype(np.float32)
        self.ground_left = ground_left.astype(np.float32)
        self.azimuth = np.arctan2(left, fwd).astype(np.float32)
        self.elevation = np.arctan2(up, np.hypot(fwd, left)).astype(np.float32)
        self.outside_lens = ~valid

        # darker image corners, like a cheap wide-angle lens
        vignette = 1.0 - 0.35 * np.clip(r / r.max(), 0, 1) ** 2
        self.vignette = vignette[..., None].astype(np.float32)

        self.focal = f
        self.panorama = make_room_panorama()
        self._rng = np.random.default_rng(cfg.noise_seed)

    def project(self, fwd, left, up):
        """Project points given in the car frame (rear axle, meters) to pixels.

        Returns (u, v, visible) arrays.
        """
        cfg = self.cfg
        fwd = np.asarray(fwd, float) - cfg.forward_offset
        left = np.asarray(left, float)
        up = np.asarray(up, float) - cfg.height_above_ground
        p = math.radians(cfg.pitch_down)
        xc = -left
        yc = -(fwd * math.sin(p) + up * math.cos(p))
        zc = fwd * math.cos(p) - up * math.sin(p)
        norm = np.sqrt(xc ** 2 + yc ** 2 + zc ** 2) + 1e-12
        theta = np.arccos(np.clip(zc / norm, -1, 1))
        phi = np.arctan2(yc, xc)
        r = self.focal * theta
        u = self.cfg.width / 2 + r * np.cos(phi)
        v = self.cfg.height / 2 + r * np.sin(phi)
        return u, v, theta < math.radians(95)

    def draw_boxes(self, frame, boxes):
        """Draw upright boxes (obstacles) on the frame.

        boxes: list of (fwd, left, size, color) in the car frame. Farther boxes are drawn first.
        """
        for fwd, left, size, color in sorted(boxes, key=lambda b: -math.hypot(b[0], b[1])):
            if fwd - size / 2 <= self.cfg.forward_offset + 0.005:
                continue  # behind or touching the camera
            h = size
            half = size / 2
            base = np.array([[fwd - half, left - half], [fwd - half, left + half],
                             [fwd + half, left + half], [fwd + half, left - half]])
            faces = []
            for i in range(4):
                a, b = base[i], base[(i + 1) % 4]
                quad = np.array([[a[0], a[1], 0], [b[0], b[1], 0], [b[0], b[1], h], [a[0], a[1], h]])
                center = quad[:, :2].mean(axis=0)
                faces.append((np.hypot(*center), quad, 0.75 + 0.25 * (i % 2)))
            faces.append((0.0, np.column_stack([base, np.full(4, h)]), 1.0))  # top
            for _, quad, shade in sorted(faces, key=lambda f: -f[0]):
                # subdivide edges so straight 3D edges bend like a fisheye lens bends them
                pts = []
                for i in range(4):
                    a, b = quad[i], quad[(i + 1) % 4]
                    for t in np.linspace(0, 1, 6, endpoint=False):
                        pts.append(a + (b - a) * t)
                pts = np.array(pts)
                u, v, ok = self.project(pts[:, 0], pts[:, 1], pts[:, 2])
                if not ok.all():
                    continue
                poly = np.round(np.column_stack([u, v]) * 16).astype(np.int32)
                c = tuple(int(ch * shade) for ch in color)
                cv2.fillPoly(frame, [poly], c, cv2.LINE_AA, shift=4)
        return frame

    def render(self, texture, origin, floor_color, x, y, heading, noise_std=3.0):
        """Render one FPV frame for a car at (x, y) [m] facing `heading` [rad]."""
        x0, y1, ppm = origin
        c, s = math.cos(heading), math.sin(heading)
        wx = x + self.ground_fwd * c - self.ground_left * s
        wy = y + self.ground_fwd * s + self.ground_left * c
        map_x = ((wx - x0) * ppm).astype(np.float32)
        map_y = ((y1 - wy) * ppm).astype(np.float32)
        ground = cv2.remap(texture, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=floor_color)

        ph, pw = self.panorama.shape[:2]
        world_az = np.mod(-(heading + self.azimuth), 2 * math.pi)
        pano_x = (world_az / (2 * math.pi) * pw).astype(np.float32)
        pano_y = ((PANORAMA_TOP - self.elevation) / (PANORAMA_TOP - PANORAMA_BOTTOM) * ph).astype(np.float32)
        background = cv2.remap(self.panorama, pano_x, pano_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        frame = np.where(self.ground_mask[..., None], ground, background)
        frame[self.outside_lens] = 0
        return frame if noise_std <= 0 else self.add_noise(frame, noise_std)

    def add_noise(self, frame, noise_std=3.0):
        """Lens vignetting and sensor noise, applied after everything is drawn."""
        out = frame.astype(np.float32) * self.vignette
        if noise_std > 0:
            out += self._rng.normal(0, noise_std, out.shape).astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

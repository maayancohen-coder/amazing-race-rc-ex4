"""Aviation-style HUD for the driving view (Issue #19).

Laid out like a fighter HUD / primary flight display, so the important values are always in the same
place and readable at a glance:

    top-left       annunciators: vehicle [SIM]/[REAL], driving mode, state, track, map
    top-center     steering scale (like a heading tape): Wheel 0..100 %, 50 = straight, red = full lock
                   lane-deviation scale under it (like an ILS localizer): where the middle line is
    top-right      MASTER WARNING (red) / MASTER CAUTION (amber) + what caused it
    left           speed tape: Speed %, with bugs for the top speed and the planner's limit
    right          confidence and look-ahead bars
    scene          flight path marker (where the car points now) and flight director (where the
                   controller aims); the gap between them is the steering error. NEAR and FAR
                   pointers on the middle line, the car's own path for the current wheel (#30),
                   and when the line is lost an arrow to the side where the track is.
    bottom-left    data block: FPS, processing, delay
    bottom-right   chronometer: lap, lap time, best lap (simulator) / race time (real car)

The lower middle of the picture (the lane in front of the car) is kept clear.
Green = normal, amber = caution, red = warning; every value has a black outline so it stays readable
on white, black and pink tracks.

    hud = draw_hud(frame, lane, command, telemetry)
"""

import cv2
import numpy as np

from src.overlay import draw_lane

GREEN = (90, 255, 120)
AMBER = (0, 190, 255)
RED = (70, 70, 255)
CYAN = (255, 220, 0)
MAGENTA = (255, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

STATE_COLORS = {"drive": GREEN, "hold": AMBER, "search": AMBER, "reverse": AMBER, "stop": RED, "e-stop": RED}
STATE_BANNERS = {"hold": "LINE LOST IN CURVE - HOLDING TURN", "search": "LANE LOST - SEARCHING",
                 "stop": "LANE LOST - STOPPED", "reverse": "RECOVERY - REVERSING", "e-stop": "EMERGENCY STOP"}
LOW_CONFIDENCE = 0.4


class _Pen:
    """Drawing helpers scaled to the frame (the layout is designed for 640 px wide)."""

    def __init__(self, img):
        """Draws on `img`; sizes are given for a 640 px wide picture and scaled."""
        self.img = img
        self.h, self.w = img.shape[:2]
        self.s = self.w / 640

    def p(self, v):
        """A size for 640 px -> pixels of this picture."""
        return int(round(v * self.s))

    def t(self):
        """The normal line thickness [px]."""
        return max(1, self.p(1.2))

    def text(self, text, x, y, size=0.45, color=GREEN, anchor="left", bold=False, outline=True):
        """Text with a dark outline, so it can be read on every background."""
        scale = size * self.s
        thick = max(1, self.p(1.6 if bold else 1.0))
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        if anchor == "center":
            x -= tw // 2
        elif anchor == "right":
            x -= tw
        if outline:   # a thick black copy; long strings drift from it, so backed text skips it
            cv2.putText(self.img, text, (int(x), int(y)), FONT, scale, BLACK, thick + 2, AA)
        cv2.putText(self.img, text, (int(x), int(y)), FONT, scale, color, thick, AA)
        return tw, th

    def line(self, a, b, color=GREEN, thick=None, outline=True):
        """A line with a dark outline."""
        thick = thick or self.t()
        a, b = tuple(map(int, a)), tuple(map(int, b))
        if outline:
            cv2.line(self.img, a, b, BLACK, thick + 2, AA)
        cv2.line(self.img, a, b, color, thick, AA)

    def shade(self, x0, y0, x1, y1, alpha=0.45):
        """Darken a box (only that part of the image is blended - cheap)."""
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.w, int(x1)), min(self.h, int(y1))
        if x1 > x0 and y1 > y0:
            roi = self.img[y0:y1, x0:x1]
            cv2.addWeighted(roi, 1 - alpha, np.zeros_like(roi), alpha, 0, dst=roi)

    def box(self, x0, y0, x1, y1, color, fill=False):
        """A rectangle, empty or filled."""
        x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
        if fill:
            cv2.rectangle(self.img, (x0, y0), (x1, y1), color, -1, AA)
        else:
            cv2.rectangle(self.img, (x0, y0), (x1, y1), BLACK, self.t() + 2, AA)
            cv2.rectangle(self.img, (x0, y0), (x1, y1), color, self.t(), AA)


def _num(t, key, default=0.0):
    """A number of the telemetry, or `default` if it is empty."""
    try:
        return float(t.get(key, default))
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------------------- parts
def _annunciators(pen, t, state):
    """The boxes at the top left: SIM / REAL, driving mode, state and map."""
    x, y, gap = pen.p(6), pen.p(6), pen.p(4)
    mode = t.get("mode", "sim")
    items = [("REAL" if mode == "real" else "SIM", RED if mode == "real" else GREEN, True),
             (str(t.get("driving_mode", "")).upper(), GREEN, False),
             (state.upper(), STATE_COLORS.get(state, AMBER), state != "drive")]
    memory = str(t.get("memory", ""))
    if memory.startswith("map") and "finding" not in memory:
        items.append(("MAP", GREEN, False))
    elif memory.startswith("learning") or "finding" in memory:
        items.append(("MAP LRN", AMBER, False))
    size, h = 0.4, pen.p(17)
    for label, color, filled in items:
        (tw, _), _ = cv2.getTextSize(label, FONT, size * pen.s, max(1, pen.p(1)))
        x1 = x + tw + pen.p(10)
        if filled:
            pen.box(x, y, x1, y + h, color, fill=True)
            cv2.putText(pen.img, label, (x + pen.p(5), y + h - pen.p(5)), FONT, size * pen.s, BLACK,
                        max(1, pen.p(1.4)), AA)
        else:
            pen.shade(x, y, x1, y + h, 0.5)
            pen.box(x, y, x1, y + h, color)
            pen.text(label, x + pen.p(5), y + h - pen.p(5), size, color)
        x = x1 + gap


def _steering_scale(pen, wheel):
    """Fixed scale 0..100 with a moving pointer, like a heading tape."""
    cx, y, half = pen.w // 2, pen.p(44), pen.p(120)
    x_of = lambda v: cx + (v - 50.0) / 50.0 * half
    pen.shade(cx - half - pen.p(16), y - pen.p(14), cx + half + pen.p(16), y + pen.p(10), 0.35)
    pen.line((x_of(0), y), (x_of(100), y), GREEN)
    for v in range(0, 101, 5):
        major = v % 25 == 0
        color = RED if v <= 5 or v >= 95 else GREEN
        pen.line((x_of(v), y), (x_of(v), y - pen.p(9 if major else 5)), color, outline=False)
    pen.text("L", x_of(0) - pen.p(12), y + pen.p(4), 0.4)
    pen.text("R", x_of(100) + pen.p(5), y + pen.p(4), 0.4)
    wx = x_of(min(100.0, max(0.0, wheel)))
    color = RED if abs(wheel - 50) >= 45 else GREEN
    tri = np.int32([[wx, y + pen.p(2)], [wx - pen.p(6), y + pen.p(11)], [wx + pen.p(6), y + pen.p(11)]])
    cv2.fillConvexPoly(pen.img, tri, color, AA)
    # value box above the center
    pen.shade(cx - pen.p(24), y - pen.p(33), cx + pen.p(24), y - pen.p(15), 0.6)
    pen.box(cx - pen.p(24), y - pen.p(33), cx + pen.p(24), y - pen.p(15), color)
    pen.text(f"{wheel:3.0f}", cx, y - pen.p(18), 0.5, color, anchor="center", bold=True)
    pen.text("WHEEL", cx - pen.p(32), y - pen.p(19), 0.32, GREEN, anchor="right")


def _deviation_scale(pen, offset, found, true_offset_cm):
    """Where the middle line is relative to the car (-1 left .. +1 right), like an ILS localizer."""
    cx, y, half = pen.w // 2, pen.p(70), pen.p(80)
    for v in (-1, -0.5, 0.5, 1):
        cv2.circle(pen.img, (int(cx + v * half), y), pen.p(3), BLACK, -1, AA)
        cv2.circle(pen.img, (int(cx + v * half), y), pen.p(3), GREEN, max(1, pen.p(1)), AA)
    pen.line((cx, y - pen.p(6)), (cx, y + pen.p(6)), GREEN)
    if found:
        dx = cx + max(-1.2, min(1.2, offset)) * half
        color = AMBER if abs(offset) > 0.5 else GREEN
        diamond = np.int32([[dx, y - pen.p(6)], [dx + pen.p(6), y], [dx, y + pen.p(6)], [dx - pen.p(6), y]])
        cv2.fillConvexPoly(pen.img, diamond, color, AA)
        cv2.polylines(pen.img, [diamond], True, BLACK, 1, AA)
    label = "LINE" if found else "LINE ---"
    if true_offset_cm != "":
        label += f"  {float(true_offset_cm):+.1f}cm"
    pen.text(label, cx + half + pen.p(10), y + pen.p(4), 0.35, GREEN if found else AMBER)


def _speed_tape(pen, t):
    """Moving tape: the current Speed in the box, ticks every 5 %, bugs for the top speed and limit."""
    x0, x1 = pen.p(8), pen.p(58)
    yc, half = pen.h // 2 + pen.p(5), pen.p(65)
    per = half / 30.0                          # pixels per % (shows +-30 %)
    speed = _num(t, "speed")
    pen.shade(x0, yc - half, x1, yc + half, 0.4)
    pen.line((x1, yc - half), (x1, yc + half), GREEN)
    for v in range(int(speed) - 35, int(speed) + 36):
        if v % 5 or v < -50 or v > 100:
            continue
        y = yc - (v - speed) * per
        if not (yc - half <= y <= yc + half):
            continue
        major = v % 10 == 0
        pen.line((x1 - pen.p(8 if major else 4), y), (x1, y), GREEN, outline=False)
        if major and abs(y - yc) > pen.p(12):
            pen.text(f"{v}", x1 - pen.p(11), y + pen.p(4), 0.35, GREEN, anchor="right")

    def bug(value, color, filled):
        y = min(yc + half, max(yc - half, yc - (value - speed) * per))
        pts = np.int32([[x1 + pen.p(1), y], [x1 + pen.p(9), y - pen.p(5)], [x1 + pen.p(9), y + pen.p(5)]])
        if filled:
            cv2.fillConvexPoly(pen.img, pts, color, AA)
        else:
            cv2.polylines(pen.img, [pts], True, color, max(1, pen.p(1.5)), AA)

    top, limit = _num(t, "top_speed"), _num(t, "speed_limit")
    bug(top, CYAN, False)
    if limit:
        bug(limit, AMBER, True)
    # current value box
    color = AMBER if speed < 0 else GREEN
    pen.shade(x0, yc - pen.p(10), x1 + pen.p(4), yc + pen.p(10), 0.8)
    pen.box(x0, yc - pen.p(10), x1 + pen.p(4), yc + pen.p(10), color)
    pen.text(f"{speed:4.0f}", x1 - pen.p(2), yc + pen.p(6), 0.5, color, anchor="right", bold=True)
    pen.text("SPD %", x0, yc - half - pen.p(6), 0.35)
    if t.get("speed_mps", "") != "":
        pen.text(f"{_num(t, 'speed_mps'):.2f} m/s", x1 + pen.p(12), yc + pen.p(4), 0.32)
    pen.text(f"TOP {top:.0f}", x0, yc + half + pen.p(12), 0.32, CYAN)
    if limit:
        pen.text(f"LIM {limit:.0f}", x0, yc + half + pen.p(24), 0.32, AMBER)


def _bars(pen, t):
    """Right side: detection confidence and how far ahead the line is visible."""
    x, yc, half = pen.w - pen.p(16), pen.h // 2 + pen.p(5), pen.p(65)
    conf = max(0.0, min(1.0, _num(t, "confidence")))
    visible = _num(t, "visible_m")
    for i, (label, frac, color, value) in enumerate((
            ("CNF", conf, AMBER if conf < LOW_CONFIDENCE else GREEN, f"{conf:.2f}"),
            ("VIS", min(1.0, visible / 1.0), GREEN, f"{visible:.2f}m"))):
        bx = x - i * pen.p(34)
        pen.shade(bx - pen.p(6), yc - half, bx + pen.p(6), yc + half, 0.45)
        pen.box(bx - pen.p(6), yc - half, bx + pen.p(6), yc + half, GREEN)
        top = yc + half - frac * 2 * half
        if frac > 0:
            pen.box(bx - pen.p(4), top, bx + pen.p(4), yc + half - pen.p(2), color, fill=True)
        pen.text(label, bx, yc - half - pen.p(6), 0.32, GREEN, anchor="center")
        pen.text(value, bx, yc + half + pen.p(12), 0.3, color, anchor="center")
    if conf < LOW_CONFIDENCE:
        # threshold mark on the confidence bar
        y = yc + half - LOW_CONFIDENCE * 2 * half
        pen.line((x - pen.p(9), y), (x + pen.p(9), y), RED, outline=False)
    horizon = _num(t, "horizon_s")
    if horizon:
        pen.text(f"{horizon:.1f}s AHEAD", pen.w - pen.p(6), yc + half + pen.p(24), 0.3, GREEN, anchor="right")


def _scene_cues(pen, lane, command):
    """Flight path marker = where the car points now (the camera looks straight ahead);
    flight director = where the controller aims (near sensor + racing line). FAR sensor ring."""
    if not lane.found:
        return
    w, y = pen.w, lane.lookahead_y
    fpm = (w // 2, y)
    near_x = w / 2 + lane.lookahead * w / 2
    aim_x = near_x + getattr(command, "target", 0.0) * 0.35 * w / 2
    error = abs(aim_x - fpm[0]) / (w / 2)
    # flight director: a cross where the controller aims, joined to the FPM by the steering-error line
    color = AMBER if error > 0.5 else MAGENTA
    pen.line(fpm, (aim_x, y), color, max(1, pen.p(1)))
    r = pen.p(7)
    pen.line((aim_x - r, y), (aim_x + r, y), color, pen.p(2))
    pen.line((aim_x, y - r), (aim_x, y + r), color, pen.p(2))
    # flight path marker: circle with wings and a tail
    r = pen.p(6)
    cv2.circle(pen.img, fpm, r, BLACK, pen.t() + 2, AA)
    cv2.circle(pen.img, fpm, r, GREEN, pen.t(), AA)
    pen.line((fpm[0] - r - pen.p(9), y), (fpm[0] - r, y), GREEN)
    pen.line((fpm[0] + r, y), (fpm[0] + r + pen.p(9), y), GREEN)
    pen.line((fpm[0], y - r), (fpm[0], y - r - pen.p(6)), GREEN)
    # NEAR pointer: the point on the middle line the steering follows
    nx = int(near_x)
    cv2.circle(pen.img, (nx, y), pen.p(5), BLACK, pen.t() + 2, AA)
    cv2.circle(pen.img, (nx, y), pen.p(5), WHITE, pen.t(), AA)
    pen.text("NEAR", nx + pen.p(8), y - pen.p(6), 0.3, WHITE)
    # FAR sensor
    fx = int(w / 2 + lane.far * w / 2)
    cv2.circle(pen.img, (fx, lane.far_y), pen.p(9), BLACK, pen.t() + 2, AA)
    cv2.circle(pen.img, (fx, lane.far_y), pen.p(9), CYAN, pen.t(), AA)
    pen.text("FAR", fx + pen.p(12), lane.far_y + pen.p(4), 0.3, CYAN)


def _own_path(pen, command):
    """The path the car will take with the current wheel: a curve from the bottom center bending to the
    wheel side (sharper with more wheel). Not an exact projection - a cue that shows the steering on the
    ground, next to the middle line it should follow."""
    wheel = getattr(command, "wheel", 50.0)
    if getattr(command, "speed", 0.0) <= 0:
        return
    steer = (wheel - 50.0) / 50.0
    h, w = pen.img.shape[:2]
    y0, y1 = h - 1, int(h * 0.70)
    ys = np.linspace(y0, y1, 12)
    depth = (y0 - ys) / max(1, y0 - y1)                     # 0 at the car .. 1 at the top of the path
    xs = w / 2 + steer * 0.3 * w * depth ** 2
    pts = np.column_stack([xs, ys]).astype(np.int32)
    color = AMBER if abs(steer) >= 0.95 else GREEN
    for a, b in zip(pts[:-1:2], pts[1::2]):                 # dashed, so it is not taken for a track line
        cv2.line(pen.img, tuple(map(int, a)), tuple(map(int, b)), BLACK, pen.t() + 2, AA)
        cv2.line(pen.img, tuple(map(int, a)), tuple(map(int, b)), color, pen.t(), AA)


def _wall_marker(pen, lane):
    """CORRIDOR (#32): where the solid line (or the mat edge) straight ahead is - the limit the car must not
    cross - with a chevron to the side the corridor opens. Red when close."""
    point = getattr(lane, "wall_point", None)
    if not point:
        return
    free = getattr(lane, "wall_free", 1.0)
    x, y = int(point[0]), int(point[1])
    color = RED if free < 0.65 else AMBER
    r = pen.p(10)
    pen.line((x - r, y), (x + r, y), color, pen.p(3))
    pen.text("WALL", x, y - pen.p(8), 0.32, color, anchor="center")
    side = getattr(lane, "open_side", 0.0)
    if abs(side) >= 0.3:
        d = int(np.sign(side))
        tip = (x + d * (r + pen.p(14)), y)
        pen.line((x + d * r, y - pen.p(6)), tip, color, pen.p(2))
        pen.line((x + d * r, y + pen.p(6)), tip, color, pen.p(2))


def _track_arrow(pen, command, state):
    """Line lost: a big arrow to the side where the controller looks for the track."""
    if state not in ("hold", "search"):
        return
    side = getattr(command, "track_side", 0.0)
    if abs(side) < 0.05:
        side = getattr(command, "wheel", 50.0) - 50.0
    if abs(side) < 1e-6:
        return
    right = side > 0
    h, w = pen.img.shape[:2]
    cy, size = int(h * 0.6), pen.p(22)
    x = int(w * 0.78) if right else int(w * 0.22)
    d = 1 if right else -1
    tri = np.array([[x + d * size, cy], [x - d * size // 2, cy - size], [x - d * size // 2, cy + size]], np.int32)
    cv2.fillPoly(pen.img, [tri], AMBER, AA)
    cv2.polylines(pen.img, [tri], True, BLACK, pen.t() + 1, AA)
    pen.text("TRACK", x - d * pen.p(4), cy + size + pen.p(14), 0.45, AMBER, anchor="center", bold=True)


def _master(pen, t, state, frame_count):
    """MASTER WARNING (red): violation now, stopped, e-stop. MASTER CAUTION (amber): line lost,
    low confidence, large delay. Flashes for the first moments, then stays on."""
    warnings, cautions = [], []
    active = str(t.get("active_violations") or t.get("violation") or "")
    if active:
        warnings.append(active.replace("_", " ").replace("+", ", ").upper())
    if state in ("stop", "e-stop") and t.get("armed", 1):
        warnings.append(STATE_BANNERS[state])
    if state in ("hold", "search", "reverse"):
        cautions.append(STATE_BANNERS[state])
    if _num(t, "confidence", 1.0) < LOW_CONFIDENCE and state == "drive":
        cautions.append("LOW CONFIDENCE")
    if _num(t, "delay_ms") > 250:
        cautions.append(f"DELAY {_num(t, 'delay_ms'):.0f} MS")
    if not warnings and not cautions:
        return
    level, color, lines = ("MASTER WARNING", RED, warnings) if warnings else ("MASTER CAUTION", AMBER, cautions)
    x1, y0 = pen.w - pen.p(6), pen.p(6)
    x0 = x1 - pen.p(138)
    flash = (frame_count // 4) % 2 == 0
    if flash:
        pen.box(x0, y0, x1, y0 + pen.p(20), color, fill=True)
        cv2.putText(pen.img, level, (x0 + pen.p(8), y0 + pen.p(15)), FONT, 0.42 * pen.s, BLACK, max(1, pen.p(1.5)), AA)
    else:
        pen.shade(x0, y0, x1, y0 + pen.p(20), 0.6)
        pen.box(x0, y0, x1, y0 + pen.p(20), color)
        pen.text(level, x0 + pen.p(8), y0 + pen.p(15), 0.42, color, bold=True)
    # one cause per line on its own dark backing, so it stays readable on a bright mat
    for i, line in enumerate(lines[:3]):
        y = y0 + pen.p(68 + 15 * i)        # below the steering scale
        (tw, th), _ = cv2.getTextSize(line, FONT, 0.36 * pen.s, max(1, pen.p(1)))
        pen.shade(x1 - tw - pen.p(4), y - th - pen.p(4), x1 + pen.p(2), y + pen.p(4), 0.65)
        pen.text(line, x1, y, 0.36, color, anchor="right", outline=False)


def _data_block(pen, t):
    """Bottom left: track color, FPS, processing time and delay."""
    x, y = pen.p(8), pen.h - pen.p(62)
    delay = _num(t, "delay_ms")
    rows = [(f"TRK  {str(t.get('track_type', '?')).upper()}", GREEN),
            (f"FPS  {_num(t, 'fps'):5.1f}", GREEN),
            (f"PROC {_num(t, 'process_ms'):5.1f} ms", GREEN),
            (f"DLY  {delay:5.0f} ms", AMBER if delay > 250 else GREEN)]
    pen.shade(x - pen.p(3), y - pen.p(11), x + pen.p(92), y + pen.p(42), 0.45)
    for i, (text, color) in enumerate(rows):
        pen.text(text, x, y + pen.p(13 * i), 0.34, color)


def _chronometer(pen, t):
    """Bottom right: lap and times in the simulator, race time and frame number on the real car."""
    x, y = pen.w - pen.p(8), pen.h - pen.p(62)
    if t.get("lap", "") != "":
        best = t.get("best_lap", "")
        rows = [f"LAP {int(_num(t, 'lap')) + 1}", f"T  {_num(t, 'lap_time'):6.2f} s",
                f"BEST {float(best):5.2f} s" if best != "" else "BEST  --.-- s"]
    elif t.get("driving_mode") == "manual":          # calibration needs the exact bytes sent to the car
        rows = [f"STEER 0x{int(_num(t, 'steer_byte')):02X}", f"THR 0x{int(_num(t, 'throttle_byte')):02X}",
                f"TIME {_num(t, 'race_time'):6.1f} s"]
    else:
        rows = [f"RACE {_num(t, 'race_time'):6.1f} s", f"FRAME {int(_num(t, 'frame'))}", ""]
    pen.shade(x - pen.p(96), y - pen.p(11), x + pen.p(3), y + pen.p(29), 0.45)
    for i, text in enumerate(rows):
        pen.text(text, x, y + pen.p(13 * i), 0.34, GREEN, anchor="right")


def _banner(pen, state, armed):
    """The large message in the middle: paused, line lost, searching, stopped."""
    if not armed:
        text, color = "PAUSED - PRESS ENTER / START TO DRIVE", AMBER
    elif state in STATE_BANNERS and state != "e-stop":
        text, color = STATE_BANNERS[state], STATE_COLORS[state]
    else:
        return
    y = pen.p(100)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5 * pen.s, max(1, pen.p(1.5)))
    pen.shade(pen.w // 2 - tw // 2 - pen.p(8), y - th - pen.p(7), pen.w // 2 + tw // 2 + pen.p(8), y + pen.p(7), 0.6)
    pen.box(pen.w // 2 - tw // 2 - pen.p(8), y - th - pen.p(7), pen.w // 2 + tw // 2 + pen.p(8), y + pen.p(7), color)
    pen.text(text, pen.w // 2, y, 0.5, color, anchor="center", bold=True)


# ------------------------------------------------------------------------------------------- main
def draw_hud(frame, lane, command, telemetry: dict):
    """Return a copy of `frame` with the lane and the aviation-style HUD drawn on it.
    `telemetry` is the dict built by src/race.py (missing values are shown as 0 / left out)."""
    out = frame.copy()
    pen = _Pen(out)
    draw_lane(out, lane, command, s=pen.w / 848, sensors=False)
    t = telemetry
    state = getattr(command, "state", "drive")
    _own_path(pen, command)
    _wall_marker(pen, lane)
    _scene_cues(pen, lane, command)
    _track_arrow(pen, command, state)
    _annunciators(pen, t, state)
    _steering_scale(pen, getattr(command, "wheel", 50.0))
    _deviation_scale(pen, lane.offset, lane.found, t.get("true_offset_cm", ""))
    _speed_tape(pen, t)
    _bars(pen, t)
    _master(pen, t, state, int(_num(t, "frame")))
    _data_block(pen, t)
    _chronometer(pen, t)
    _banner(pen, state, bool(t.get("armed", 1)))
    return out

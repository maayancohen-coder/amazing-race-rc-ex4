"""Draw the detection and the control commands on top of a video frame (FR-19..FR-22)."""

import cv2
import numpy as np

YELLOW = (0, 255, 255)
CYAN = (255, 220, 0)
MAGENTA = (255, 0, 255)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GREEN = (0, 200, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, text, org, scale, color=WHITE, thickness=1):
    """Text with a dark outline."""
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_lane(out, lane, command=None, s: float = 1.0, sensors: bool = True):
    """Draw the detection on `out` (in place): boundaries, the yellow middle line and its dashes,
    and with sensors=True the NEAR / FAR sensors and the racing-line target."""
    h, w = out.shape[:2]

    # track boundaries (solid lines)
    for pts, color in ((lane.left_boundary, CYAN), (lane.right_boundary, MAGENTA)):
        for x, y in pts[::2]:
            cv2.circle(out, (int(x), int(y)), max(1, int(2 * s)), color, -1, cv2.LINE_AA)

    # middle line in yellow (FR-19) and the dashes it was built from
    if lane.middle_curve:
        cv2.polylines(out, [np.int32(lane.middle_curve)], False, YELLOW, max(2, int(5 * s)), cv2.LINE_AA)
    for x, y in lane.dashes:
        cv2.circle(out, (int(x), int(y)), max(3, int(7 * s)), YELLOW, max(1, int(2 * s)), cv2.LINE_AA)

    # the two sensors: NEAR (green cross, steering) and FAR (cyan ring, next curve)
    if lane.found and sensors:
        lx = int(w / 2 + lane.lookahead * w / 2)
        cv2.drawMarker(out, (lx, lane.lookahead_y), GREEN, cv2.MARKER_CROSS, int(24 * s), max(2, int(3 * s)))
        fx = int(w / 2 + lane.far * w / 2)
        cv2.circle(out, (fx, lane.far_y), max(6, int(14 * s)), CYAN, max(2, int(3 * s)), cv2.LINE_AA)
        # racing line: where the car aims across the track (magenta), relative to the yellow line
        target = getattr(command, "target", 0.0)
        if abs(target) > 0.02:
            tx = int(lx + target * 0.35 * w / 2)
            cv2.drawMarker(out, (tx, lane.lookahead_y), MAGENTA, cv2.MARKER_DIAMOND, int(18 * s), max(2, int(3 * s)))
    if sensors:
        cv2.line(out, (w // 2, h - int(30 * s)), (w // 2, h), WHITE, max(1, int(2 * s)))
    return out


def draw_overlay(frame, lane, command, extra_lines=(), mode="Center"):
    """Return a copy of `frame` with the lane, the commands and a status panel drawn on it
    (the "classic" view; src/hud.py draws the aviation-style HUD)."""
    out = frame.copy()
    h, w = out.shape[:2]
    s = w / 848  # scale drawing sizes to the frame size (848 = width of the course videos)
    draw_lane(out, lane, command, s)

    # status panel (FR-20)
    panel_w, panel_h = int(300 * s), int((150 + 22 * len(extra_lines)) * s)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    _text(out, f"WHEEL {command.wheel:5.1f}%", (int(10 * s), int(32 * s)), 0.8 * s, YELLOW, max(1, int(2 * s)))
    _text(out, f"SPEED {command.speed:5.1f}%", (int(10 * s), int(64 * s)), 0.8 * s, YELLOW, max(1, int(2 * s)))
    limit = getattr(command, "speed_limit", 0.0)
    if limit:
        _text(out, f"limit {limit:3.0f}%", (int(200 * s), int(64 * s)), 0.5 * s)
    visible = getattr(command, "visible_m", 0.0)
    if visible:
        _text(out, f"sees {visible:.2f} m = {getattr(command, 'horizon_s', 0.0):.1f} s", (int(200 * s), int(32 * s)), 0.5 * s)

    # steering bar: 0% full left ... 50% straight ... 100% full right
    bx0, bx1, by = int(10 * s), int(250 * s), int(82 * s)
    cv2.rectangle(out, (bx0, by), (bx1, by + int(10 * s)), WHITE, 1)
    cv2.line(out, ((bx0 + bx1) // 2, by - int(3 * s)), ((bx0 + bx1) // 2, by + int(13 * s)), WHITE, 1)
    mx = int(bx0 + (bx1 - bx0) * command.wheel / 100)
    cv2.rectangle(out, (mx - int(4 * s), by - int(2 * s)), (mx + int(4 * s), by + int(12 * s)), YELLOW, -1)

    info = f"{mode} | {lane.track_type} track | conf {lane.confidence:.2f}"
    _text(out, info, (int(10 * s), int(118 * s)), 0.5 * s)
    for i, line in enumerate(extra_lines):
        _text(out, line, (int(10 * s), int((142 + 22 * i) * s)), 0.5 * s)

    # fail-safe banner (FR-22)
    if command.state != "drive":
        label = {"hold": "LINE LOST IN A CURVE - HOLDING THE TURN",
                 "search": "LANE LOST - TURNING TOWARD THE LAST SEEN LINE",
                 "stop": "LANE LOST - STOPPED", "reverse": "RECOVERY: REVERSING TO FIND THE LANE",
                 "e-stop": "EMERGENCY STOP"}[command.state]
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.9 * s, 2)
        x0 = (w - tw) // 2
        cv2.rectangle(out, (x0 - 10, h // 2 - th - 12), (x0 + tw + 10, h // 2 + 10), RED, -1)
        _text(out, label, (x0, h // 2), 0.9 * s, WHITE, max(1, int(2 * s)))
    return out

"""Turns: losing the line in a curve, how far the camera sees, and the run analysis (logs per video)."""

import csv
import json

from src.analyze_run import analyze
from src.controller import Controller, ControllerConfig
from src.horizon import CameraGeometry, visible_distance
from src.lane_detector import LaneResult

DT = 1 / 30


def lose_line_in_right_curve(cfg):
    ctl = Controller(cfg)
    for _ in range(40):          # the line runs away to the right: a right curve, wheel far to the right
        ctl.step(LaneResult(found=True, confidence=1.0, offset=0.5, lookahead=0.95, heading=0.45), DT)
    return ctl, [ctl.step(LaneResult(found=False), DT) for _ in range(60)]


def test_lost_in_a_curve_keeps_turning_and_does_not_speed_up():
    cfg = ControllerConfig(corner_speed=26.0, search_speed=30.0)
    ctl, cmds = lose_line_in_right_curve(cfg)
    searching = [c for c in cmds if c.state == "search"]
    assert searching
    assert all(c.wheel > 60 for c in searching)                     # keeps turning right
    assert all(c.speed > 0 for c in cmds)                           # never stops
    assert max(c.speed for c in searching) <= cfg.corner_speed      # not faster than in the curve


def test_hold_variant_keeps_the_same_arc():
    cfg = ControllerConfig(hold_turning=0.4)
    ctl, cmds = lose_line_in_right_curve(cfg)
    held = [c for c in cmds if c.state == "hold"]
    assert held
    assert all(c.wheel > 70 for c in held)
    assert max(c.speed for c in held) <= cfg.corner_speed


def test_ground_distance_grows_toward_the_horizon():
    cam = CameraGeometry()
    w, h = 640, 480
    near = cam.ground_distance(w / 2, h - 5, w, h)
    middle = cam.ground_distance(w / 2, h * 0.7, w, h)
    assert 0 < near < middle <= cam.max_distance


def test_visible_distance_of_a_lane():
    lane = LaneResult(found=True, confidence=1.0, far_y=300, far=0.0, frame_w=640, frame_h=480)
    assert visible_distance(lane, CameraGeometry()) > 0.05
    assert visible_distance(LaneResult(found=False), CameraGeometry()) == 0.0


def test_analyze_run_finds_losses_and_full_lock(tmp_path):
    rows = []
    for i in range(60):
        state = "search" if 20 <= i < 30 else "drive"
        wheel = 100 if 10 <= i < 20 else 50
        rows.append({"time": f"{i / 25:.3f}", "frame": i, "wheel": wheel, "speed": 25, "state": state,
                     "confidence": 1.0, "lookahead": 0.9 if wheel == 100 else 0.0})
    with open(tmp_path / "telemetry.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary, events = analyze(tmp_path, quiet=True)
    kinds = [e["event"] for e in events]
    assert kinds.count("line_lost") == 1 and kinds.count("line_found") == 1
    assert "wheel_full" in kinds
    lost = next(e for e in events if e["event"] == "line_lost")
    assert lost["frame"] == "20" and "right" in lost["detail"]
    assert json.loads((tmp_path / "summary.json").read_text())["line_lost"] == 1
    assert (tmp_path / "events.csv").exists()


def test_wrong_boundary_frames_before_a_loss_do_not_flip_the_search():
    # results/real_20261220_171941 frames 505-516: a LEFT curve (line on the left, wheel full left), then the edge
    # of the mat is read as a boundary far on the RIGHT (confidence 0.21, 0.21, 0.70), then nothing.
    # The car used to search to the RIGHT - off the track. It must keep searching to the LEFT.
    ctl = Controller(ControllerConfig(max_speed=40, corner_speed=26))
    for _ in range(30):
        ctl.step(LaneResult(found=True, confidence=0.8, source="dashes", offset=-0.75, lookahead=-0.75,
                            dashes=[(0, 0)] * 5), DT)
    for conf, look in ((0.21, 0.95), (0.21, 1.13), (0.70, 1.17)):
        ctl.step(LaneResult(found=True, confidence=conf, source="boundaries", offset=0.1, lookahead=look), DT)
    cmds = [ctl.step(LaneResult(found=False), DT) for _ in range(30)]
    assert all(c.wheel < 50 for c in cmds), [round(c.wheel) for c in cmds]

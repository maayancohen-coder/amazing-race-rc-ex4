"""Lane detection on the real class mat (#25): clutter above the mat, pieces of solid lines, glossy tape.

The frames in tests/real_frames are from results/real_20261221_145252 (640x360)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.lane_detector import DetectorConfig, LaneDetector

DATA = Path(__file__).parent / "real_frames"


def detect(image, cfg=None, frames=3):
    det = LaneDetector(cfg)
    for _ in range(frames):            # a few frames, like the start of a run (road color settles)
        result = det.detect(image)
    return det, result


def to_work(det, frame, x, y):
    """Original-frame pixel -> (column, row inside the ROI) in the detector's working image."""
    scale = det.cfg.work_width / frame.shape[1]
    top = int(round(frame.shape[0] * scale) * det.cfg.roi_top)
    return int(x * scale), y * scale - top


@pytest.mark.parametrize("name", ["real_mat_198", "real_mat_267", "real_mat_764"])
def test_no_dash_above_the_mat_edge(name):
    frame = cv2.imread(str(DATA / f"{name}.jpg"))
    det, result = detect(frame)
    assert det._mat_top is not None
    for x, y in result.dashes:
        col, row = to_work(det, frame, x, y)
        assert row >= det._mat_top[col], f"dash at ({x:.0f}, {y:.0f}) is above the mat"


def test_shoe_on_the_mat_edge_is_not_a_dash():
    # frame 198: a shoe stands right at the far edge of the mat (x ~ 445, y ~ 221 in this 640x360 frame)
    frame = cv2.imread(str(DATA / "real_mat_198.jpg"))
    _, result = detect(frame)
    assert not any(abs(x - 445) < 25 and y < 235 for x, y in result.dashes)
    # without the new rules it WAS taken as a dash (so this test checks something real)
    old = DetectorConfig(mat_edge=False, solid_extension=0, sideways=False, on_road_check=False)
    _, before = detect(frame, old)
    assert any(abs(x - 445) < 25 and y < 235 for x, y in before.dashes)


def test_real_dashes_are_still_found():
    frame = cv2.imread(str(DATA / "real_mat_267.jpg"))    # two dashes of the middle line, clearly visible
    _, result = detect(frame)
    assert result.source == "dashes" and len(result.dashes) >= 2 and result.confidence >= 0.6


def test_line_across_the_picture_is_followed_to_the_right():
    # results/real_20261221_235038, video frame 247: a RIGHT curve, the dashes run across the picture. The old
    # detector linked one dash only and did not see where the line goes.
    frame = cv2.imread(str(DATA / "real_mat_across.jpg"))
    _, result = detect(frame)
    assert result.found and result.confidence >= 0.6 and len(result.dashes) >= 3 and result.lookahead > 0.5
    _, before = detect(frame, DetectorConfig(sideways=False))
    assert len(before.dashes) < 3 and before.lookahead < 0.5


def synthetic_mat():
    """Pink mat in the lower part of the picture, grey floor above it, dashes on the mat."""
    img = np.zeros((360, 640, 3), np.uint8)
    img[:] = (150, 150, 150)                                   # floor
    cv2.rectangle(img, (0, 230), (639, 359), (170, 120, 235), -1)   # pink mat (BGR)
    for y in (330, 290, 258):                                  # middle-line dashes, smaller far away
        h = (y - 230) // 6 + 3
        cv2.rectangle(img, (316, y - h), (324, y + h), (25, 25, 25), -1)
    return img


def test_mat_edge_is_found_and_dashes_on_the_mat_are_kept():
    frame = synthetic_mat()
    det, result = detect(frame)
    _, edge_row = to_work(det, frame, 0, 230)
    assert np.all(np.abs(det._mat_top[5:-5] - edge_row) <= 2)       # the edge, across the whole width
    assert len(result.dashes) == 3 and all(abs(x - 320) < 10 for x, _ in result.dashes)


def test_piece_right_beyond_a_solid_line_is_dropped():
    det = LaneDetector()
    # a boundary going up and to the right, ending at (100, 40) in work coordinates
    ys = np.arange(40, 110)
    solid = np.column_stack([100 - (ys - 40) * 0.8, ys]).astype(np.float32)
    piece = (104.0, 35.0, 3.0)          # continues the line, 6 px beyond its end -> a piece of it
    beside = (130.0, 60.0, 3.0)         # next to the line, not on it -> a dash
    far = (140.0, 0.0, 3.0)             # on the same direction but far beyond -> may be a real dash up there
    kept = det._drop_solid_pieces([piece, beside, far], [solid])
    assert piece not in kept and beside in kept and far in kept


def test_chroma_drop_is_off_by_default_and_finds_grey_tape_when_on():
    road = np.array([101, 155, 129], np.float32)               # the real mat's pink (Lab, OpenCV scale)
    lab = np.zeros((10, 10, 3), np.uint8)
    lab[:] = road.astype(np.uint8)
    lab[4:6, :] = (110, 139, 127)                              # glossy tape: about as bright, but grey
    det = LaneDetector()
    d = det._color_distance(lab, road)
    assert np.array_equal(det._add_chroma_drop(d, lab, road), d)      # off by default
    on = LaneDetector(DetectorConfig(chroma_drop_gain=3.0))
    boosted = on._add_chroma_drop(d, lab, road)
    assert boosted[5, 5] > d[5, 5] and boosted[0, 0] == d[0, 0]

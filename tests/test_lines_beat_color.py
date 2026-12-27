"""Lines beat color (#65): a white-balance shift of the pink mat is not "off the track" while dashes are in view."""
from dataclasses import replace

import cv2
import numpy as np

from src.lane_detector import LaneDetector
from src.replay import detector_config

PINK = (160, 115, 215)          # BGR of the real mat


def track(surface=PINK):
    frame = np.full((360, 640, 3), surface, np.uint8)
    frame[:120] = (200, 200, 200)                                  # the room above the mat
    cv2.line(frame, (120, 359), (270, 130), (20, 20, 20), 6)       # solids
    cv2.line(frame, (520, 359), (370, 130), (20, 20, 20), 6)
    for y in range(355, 140, -24):                                 # dashed middle line
        cv2.line(frame, (320, y), (320, y - 10), (20, 20, 20), 6)
    return frame


def shifted(frame, db=22):
    """The camera's white balance moves the pink (b channel of Lab), as beside the wooden wall."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int16)
    lab[..., 2] = np.clip(lab[..., 2] + db, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def run(flag, later):
    det = LaneDetector(replace(detector_config(), lines_beat_color=flag))
    for _ in range(20):
        det.detect(track())                                        # learn the pink
    return [det.detect(later) for _ in range(6)][-1]


def test_real_profile_turns_it_on():
    assert detector_config().lines_beat_color is True


def test_dashes_in_view_beat_a_white_balance_shift():
    assert run(False, shifted(track())).source == "none"            # before: "off the track"
    lane = run(True, shifted(track()))
    assert lane.source == "dashes" and len(lane.dashes) >= 3


def test_the_grey_floor_stays_off_the_track_even_with_lines():
    floor = track(surface=(150, 150, 150))
    lane = run(True, floor)
    assert lane.source == "none" and not lane.on_track

"""CORRIDOR (#32): the solid lines are the limits of the track. The middle line must not be taken from
beyond a solid line, and the car must not drive over the solid line in front of it."""

import cv2
import numpy as np

from src.controller import Command, Controller, ControllerConfig
from src.lane_detector import LaneDetector, LaneResult

DT = 1 / 30


def detector_with_wall(shape, a, b):
    det = LaneDetector()
    walls = np.zeros(shape, np.uint8)
    cv2.line(walls, a, b, 1, 3)
    det._walls = walls
    return det


def test_a_link_across_a_solid_line_is_not_taken():
    det = detector_with_wall((120, 424), (180, 60), (300, 60))      # a solid line across, ahead of the car
    assert det._crosses_wall((240, 100), (240, 30))                  # straight over it
    assert not det._crosses_wall((240, 100), (240, 70))              # stays below it
    assert not det._crosses_wall((100, 100), (100, 30))              # beside its end


def test_the_chain_stops_at_a_solid_line():
    # dashes going up the middle; the solid line cuts between the 3rd and the 4th
    det = detector_with_wall((200, 424), (100, 95), (330, 95))
    dashes = [(212.0, 180.0, 9.0), (212.0, 145.0, 8.0), (212.0, 112.0, 7.0), (212.0, 80.0, 6.0), (212.0, 55.0, 5.0)]
    chain = det._chain(dashes, ref_y=185)
    assert [d[1] for d in chain] == [180.0, 145.0, 112.0]


def test_no_chain_starts_behind_a_solid_line():
    # the car looks at a solid line close in front; the only dashes are behind it (another part of the track)
    from src.lane_detector import DetectorConfig
    det = detector_with_wall((200, 424), (0, 150), (424, 150))
    det.cfg = DetectorConfig(corridor_start=True)                    # optional since #36
    dashes = [(212.0, 130.0, 8.0), (212.0, 100.0, 7.0), (212.0, 75.0, 6.0)]
    assert det._chain(dashes, ref_y=185) == []


def road_with_line_ahead(rising_to="right"):
    """White road, a black solid line across the picture ahead of the car, closer on one side."""
    frame = np.full((360, 640, 3), 235, np.uint8)
    near, far = 300, 220
    a, b = ((0, near), (640, far)) if rising_to == "right" else ((0, far), (640, near))
    cv2.line(frame, a, b, (20, 20, 20), 6)
    return frame


def test_detector_sees_the_wall_ahead_and_the_open_side():
    for side, sign in (("right", 1), ("left", -1)):
        lane = LaneDetector().detect(road_with_line_ahead(side))
        assert lane.wall_free < 0.8
        assert lane.wall_point is not None
        assert np.sign(lane.open_side) == sign


def test_no_wall_on_an_open_road():
    lane = LaneDetector().detect(np.full((360, 640, 3), 235, np.uint8))
    assert lane.wall_free == 1.0 and lane.wall_point is None


def lane_ahead(free, side, lookahead=0.1, n=1, conf=0.55):
    return LaneResult(found=True, confidence=conf, source="dashes", dashes=[(320, 300)] * n,
                      offset=0.0, lookahead=lookahead, far=lookahead, wall_free=free, open_side=side)


def test_guard_turns_away_from_a_close_wall():
    ctl = Controller(ControllerConfig(wall_guard=0.65, mode="center"))
    cmd = ctl.step(lane_ahead(0.4, 1.0), DT)
    assert cmd.wheel >= 50 + 50 * 0.5                 # at least wall_steer to the open side
    closer = Controller(ControllerConfig(wall_guard=0.65, mode="center")).step(lane_ahead(0.1, 1.0), DT)
    assert closer.wheel > cmd.wheel                   # the closer the wall, the harder


def test_guard_is_off_by_default_and_far_walls_do_nothing():
    free_cmd = Controller(ControllerConfig(mode="center")).step(lane_ahead(0.4, 1.0), DT)
    far_cmd = Controller(ControllerConfig(wall_guard=0.65, mode="center")).step(lane_ahead(0.9, 1.0), DT)
    plain = Controller(ControllerConfig(mode="center")).step(lane_ahead(1.0, 0.0), DT)
    assert free_cmd.wheel == plain.wheel == far_cmd.wheel


def test_guard_does_not_fight_a_clear_turn_the_other_way():
    ctl = Controller(ControllerConfig(wall_guard=0.65, mode="center"))
    cmd = ctl.step(lane_ahead(0.4, 1.0, lookahead=-0.8, n=4, conf=1.0), DT)
    assert cmd.wheel < 30                             # the line says left, a doubtful wall on the right


def test_guard_also_when_the_line_is_lost():
    ctl = Controller(ControllerConfig(wall_guard=0.65, mode="center", hold_turning=0.4))
    for _ in range(10):
        ctl.step(lane_ahead(1.0, 0.0, lookahead=0.0, n=4, conf=1.0), DT)
    cmd = ctl.step(LaneResult(found=False, wall_free=0.3, open_side=-1.0), DT)
    assert cmd.wheel <= 50 - 50 * 0.5


def test_profile_turns_the_guard_on_for_the_real_car():
    import json
    real = json.load(open("config/profiles.json"))["real"]["controller"]
    assert 0 < real["wall_guard"] < 1


def test_hud_marks_the_wall_ahead():
    from src.hud import draw_hud
    frame = np.full((360, 640, 3), 128, np.uint8)
    lane = LaneResult(found=False, wall_free=0.4, open_side=1.0, wall_point=(320.0, 250.0))
    out = draw_hud(frame, lane, Command(wheel=80, speed=20, state="hold", track_side=1.0), {"mode": "real"})
    red = (out[235:260, 300:370, 2] > 200) & (out[235:260, 300:370, 1] < 100) & (out[235:260, 300:370, 0] < 100)
    assert red.sum() > 20


def test_corridor_recovers_when_the_car_is_outside():
    # #36: dashes in view but none reachable inside the corridor for corridor_recover_frames frames -> take them
    from src.lane_detector import DetectorConfig
    det = detector_with_wall((200, 424), (0, 170), (424, 170))
    det.cfg = DetectorConfig(corridor_start=True, corridor_recover_frames=3)
    det._walled_out = 3
    walls = det._walls
    dashes = [(212.0, 130.0, 8.0), (212.0, 100.0, 7.0), (212.0, 75.0, 6.0)]
    assert det._chain(dashes, ref_y=185) == []                       # the veto itself still works per call
    det._walls = None                                               # what detect() does after the frames
    assert len(det._chain(dashes, ref_y=185)) == 3
    assert walls is not None

"""Detector regressions with known geometry, independent of road color."""

import cv2
import numpy as np
import pytest

from src.lane_detector import LaneDetector


@pytest.mark.parametrize("side", [-1, 1])
def test_axis_disambiguates_a_nearer_boundary_fragment(side):
    detector = LaneDetector()
    start = (212, 100, 9)
    center = (212 + side * 39, 60, 7)
    fragment = (212 - side * 18, 72, 6)
    detector._axis[start] = (np.array([side, -1]) / np.sqrt(2), 25)
    assert detector._grow_chain(start, [start, fragment, center]) == [start, center]


def test_almost_touching_collinear_pieces_are_not_two_dashes():
    detector = LaneDetector()
    pieces = [(212, 100, 7), (212, 78, 7)]
    detector._axis = {p: (np.array([0, -1]), 21) for p in pieces}
    assert detector._grow_chain(pieces[0], pieces) == pieces[:1]


def test_visible_tangent_can_carry_a_turn_beyond_sixty_degrees():
    detector = LaneDetector()
    a, b = (212, 100, 7), (260, 80, 6)
    detector._axis[a] = (np.array([12, -5]) / 13, 21)
    assert detector._grow_chain(a, [a, b]) == [a, b]


@pytest.mark.parametrize("side", [-1, 1])
def test_short_curved_fit_cannot_project_far_outside_measurements(side):
    detector = LaneDetector()
    chain = [(212 + side * x, y, 8) for x, y in [(0, 110), (3, 87), (65, 67)]]
    fit, _ = detector._fit_middle(chain, [], [])
    xs, quality = detector._project(fit, np.array([110, 87, 67, 95, 32]), chain)
    np.testing.assert_allclose(xs[:3], np.array(chain)[:, 0])
    assert 65 <= side * (xs[-1] - 212) <= 95
    assert quality < 0.7


def test_history_rejects_weak_switch_then_expires_without_inventing_a_line():
    detector = LaneDetector()
    image = np.full((240, 424, 3), 180, np.uint8)
    marked = image.copy()
    for y in (224, 197, 175, 157):
        cv2.line(marked, (212, y), (212, y - 9), (20, 20, 20), 3)
    assert detector.detect(marked).confidence >= 0.6
    other = [(313, 97, 8), (313, 72, 6)]
    assert not detector._chain(other, 96)
    assert detector._chain(other + [(313, 48, 5)], 96) == other + [(313, 48, 5)]
    for _ in range(4):
        result = detector.detect(image)
        assert not result.found and not result.dashes and not result.middle_curve
    assert detector._chain(other, 96) == other
    assert detector.detect(marked).found
    detector.reset()
    assert detector._chain(other, 96) == other


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("quality", [95, 50, 30])
def test_broken_edge_does_not_reverse_the_visible_turn(mirror, quality):
    detector = LaneDetector()
    center = [(212, 224, 7, -9), (249, 180, 6, -4), (279, 162, 4, -2)]
    edge = [(195, 195, 2, 7), (188, 169, 1, 5)]
    looks = []
    for count in (0, 1, 2, 0):
        frame = np.full((240, 424, 3), 185, np.uint8)
        for x, y, dx, dy in center + edge[:count]:
            cv2.line(frame, (x - dx, y - dy), (x + dx, y + dy), (10, 10, 10), 4)
        if mirror:
            frame = cv2.flip(frame, 1)
        encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        lane = detector.detect(cv2.imdecode(encoded, 1))
        assert lane.found and len(lane.dashes) == 3
        looks.append(lane.lookahead * (-1 if mirror else 1))
    assert min(looks) > 0.25 and np.ptp(looks) < 0.1


@pytest.mark.parametrize("sign", [-1, 1])
def test_longer_parallel_candidate_needs_evidence_before_switch(sign):
    detector = LaneDetector()
    center = [(212, y, 6) for y in (100, 75, 55, 38)]
    other = [(212 + sign * 110, y, 6) for y in (100, 75, 55, 38, 23, 11)]
    detector._history.append(tuple(center))
    assert detector._chain(other + center, 95) == center
    assert detector._chain(other, 95) == other


def test_wall_between_dashes_blocks_link():
    detector = LaneDetector()
    detector._walls = np.zeros((115, 424), np.uint8)
    detector._walls[:, 228] = 1
    first, beyond = (214, 99, 9), (238, 58, 8)
    assert detector._grow_chain(first, [first, beyond]) == [first]


def test_flat_chain_does_not_fit_a_singular_polynomial():
    chain = [(185, 80, 9), (210, 80, 8), (235, 80, 7)]
    fit, _ = LaneDetector._fit_middle(chain, [], [])
    assert np.polyval(fit, 0) == 210
    assert LaneDetector._follow_chain(chain, 90, 34)[1] == 235

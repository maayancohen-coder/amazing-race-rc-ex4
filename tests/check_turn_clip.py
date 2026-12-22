"""Optional regression. PYTHONPATH=. python tests/check_turn_clip.py 'original 2.mov'.

The trimmed recording is private and stays outside Git. Alignment was checked
against the matching overlay by image content, HUD and recorder timestamps.
"""
import hashlib
import sys
from pathlib import Path

import cv2

from src.lane_detector import LaneDetector


def check(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "ed08f7c1734f9aa263e9fd0c8bcfee4f42fc5a2ea6f9aba632cc76f4201ff2ee":
        raise ValueError("Different video. Recheck frame mapping before using these labels.")
    detector = LaneDetector()
    stream = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            result = detector.detect(frame)
            hud = 647 + count
            if hud == 772:
                assert any(abs(x - 600) < 25 and abs(y - 607) < 20 for x, y in result.dashes)
                assert not any(abs(x - 417) < 25 and abs(y - 553) < 20 for x, y in result.dashes)
            if 772 <= hud <= 779:
                assert result.found and result.confidence >= 0.4 and result.lookahead > 0
            assert abs(result.lookahead) <= 1
            count += 1
    finally:
        stream.release()
    assert count == 296
    print(f"Validated {count} decoded frames")


if __name__ == "__main__":
    check(Path(sys.argv[1]))

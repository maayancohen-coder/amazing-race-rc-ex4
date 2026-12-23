"""The public site never shows a video that is not blurred (website/videos.py)."""

import shutil

import cv2
import numpy as np
import pytest

from website import videos


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_the_room_is_blurred_and_the_floor_is_not(tmp_path):
    rng = np.random.default_rng(1)
    picture = cv2.resize(rng.integers(0, 256, (45, 80, 3), np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST)
    source, target = tmp_path / "in.mp4", tmp_path / "out" / "race.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    for _ in range(10):
        writer.write(picture)
    writer.release()
    assert videos.blur(source, target)
    cap = cv2.VideoCapture(str(target))
    ok, frame = cap.read()
    assert ok and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10             # one frame per telemetry row
    assert frame[:videos.FLOOR - 6].std(axis=(0, 1)).max() < 0.4 * picture.std()
    assert frame[videos.FLOOR + 6:].std(axis=(0, 1)).min() > 0.6 * picture.std()
    middle = frame[:videos.FLOOR - 6].mean(axis=(0, 1))
    assert np.ptp(middle) < 25                                             # grey noise stays grey, no color cast


def test_without_ffmpeg_there_is_no_video(tmp_path, monkeypatch):
    monkeypatch.setattr(videos.shutil, "which", lambda _: None)
    assert not videos.blur(tmp_path / "in.mp4", tmp_path / "out.mp4")
    assert not (tmp_path / "out.mp4").exists()

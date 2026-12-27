"""The videos are written by a thread of their own; every frame still ends up on disk, in order."""
import csv

import cv2
import numpy as np

from src.recorder import RaceRecorder


def test_all_frames_are_written_in_order(tmp_path):
    rec = RaceRecorder(tmp_path / "run", 20.0, (320, 180), telemetry_columns=["state"])
    for i in range(45):
        img = np.full((180, 320, 3), i * 5, np.uint8)
        rec.write(i * 0.05, i, img, img, 50.0, 28.0, {"state": "drive"})
    rec.close()
    rows = list(csv.DictReader(open(tmp_path / "run" / "telemetry.csv")))
    assert [int(r["frame"]) for r in rows] == list(range(45))
    for name in ("original.mp4", "overlay.mp4"):
        cap = cv2.VideoCapture(str(tmp_path / "run" / name))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 45
    assert (tmp_path / "run" / "summary.json").exists()

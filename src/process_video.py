"""Run the lane detector and the controller on a recorded FPV video (To Do item 6).

Usage (from the repository root):
    python -m src.process_video data/fpv/4.mp4            # writes results/4/
    python -m src.process_video data/fpv/4.mp4 --show     # also show it while processing

Output folder (results/<video name>/):
    original.mp4   copy of the input video
    overlay.mp4    video with the middle line in yellow, boundaries, Wheel and Speed
    commands.csv   time, frame, wheel, speed - one row per frame of the original video
    telemetry.csv  everything the detector and controller computed, per frame

`time` is the real timestamp of each frame in the video. The course videos have a
variable frame rate, so it is read from the video and not computed as frame / fps.
"""

import argparse
import shutil
import time
from pathlib import Path

import cv2

from src.controller import Controller
from src.lane_detector import LaneDetector
from src.overlay import draw_overlay
from src.recorder import RaceRecorder

TELEMETRY = ["wheel", "speed", "state", "track_type", "source", "confidence",
             "offset", "lookahead", "heading", "process_ms"]


def main():
    """Run the detector and the driver on a video file and save the overlay, commands.csv and telemetry.csv."""
    parser = argparse.ArgumentParser(description="Lane overlay and control commands for an FPV video")
    parser.add_argument("video", help="input video file")
    parser.add_argument("--out", help="output folder (default: results/<video name>)")
    parser.add_argument("--show", action="store_true", help="show the overlay while processing")
    args = parser.parse_args()

    src = Path(args.video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {src}")
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:  # variable-frame-rate files can report nonsense; estimate instead
        cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1)
        duration = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fps = frames / duration if duration > 0 else 30.0

    out_dir = Path(args.out) if args.out else Path("results") / src.stem
    recorder = RaceRecorder(out_dir, fps, (w, h), write_original=False, telemetry_columns=TELEMETRY)
    shutil.copyfile(src, out_dir / ("original" + src.suffix))

    detector, controller = LaneDetector(), Controller()
    index, prev_t, total_ms = 0, None, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        dt = 1 / fps if prev_t is None or t <= prev_t else t - prev_t
        prev_t = t

        start = time.perf_counter()
        lane = detector.detect(frame)
        cmd = controller.step(lane, dt)
        process_ms = (time.perf_counter() - start) * 1000
        total_ms += process_ms

        overlay = draw_overlay(frame, lane, cmd, [f"t = {t:6.2f} s   frame {index}", f"processing {process_ms:4.1f} ms"])
        recorder.write(t, index, frame, overlay, cmd.wheel, cmd.speed, {
            "wheel": cmd.wheel, "speed": cmd.speed, "state": cmd.state, "track_type": lane.track_type,
            "source": lane.source, "confidence": lane.confidence, "offset": lane.offset,
            "lookahead": lane.lookahead, "heading": lane.heading, "process_ms": process_ms})
        if args.show:
            cv2.imshow("Amazing Race - overlay", overlay)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        index += 1

    recorder.close()
    cap.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"Processed {index} frames ({w}x{h}, ~{fps:.1f} fps), "
          f"average processing time {total_ms / max(index, 1):.1f} ms per frame")
    print(f"Results in {out_dir}/: original{src.suffix}, overlay.mp4, commands.csv, telemetry.csv")


if __name__ == "__main__":
    main()

"""Record a race (FR-34..FR-37): original video, overlay video, commands CSV and telemetry CSV."""

import csv
import queue
import threading
from pathlib import Path

import cv2

COMMAND_COLUMNS = ["time", "frame", "wheel", "speed"]


class RaceRecorder:
    """Writes original.mp4, overlay.mp4, commands.csv and telemetry.csv, one row per frame."""

    def __init__(self, out_dir, fps: float, frame_size, write_original: bool = True, telemetry_columns=()):
        """Open the files and start the thread that writes, so that recording does not slow the driving."""
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        w, h = frame_size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.original = cv2.VideoWriter(str(self.dir / "original.mp4"), fourcc, fps, (w, h)) if write_original else None
        self.overlay = cv2.VideoWriter(str(self.dir / "overlay.mp4"), fourcc, fps, (w, h))
        self._commands_file = open(self.dir / "commands.csv", "w", newline="", encoding="utf-8")
        self._commands = csv.writer(self._commands_file)
        self._commands.writerow(COMMAND_COLUMNS)
        self.telemetry_columns = ["time", "frame", *telemetry_columns]
        self._telemetry_file = open(self.dir / "telemetry.csv", "w", newline="", encoding="utf-8")
        self._telemetry = csv.DictWriter(self._telemetry_file, fieldnames=self.telemetry_columns, extrasaction="ignore")
        self._telemetry.writeheader()
        # the two 1280x720 videos cost ~14 ms a frame - as much as the lane detection. They are written by a
        # thread of their own so the driving loop does not wait for them (run 2026-12-27 13:49: processing 28 ms,
        # frame age 46 ms, 14.4 fps). Bounded: if the disk falls behind, the loop waits instead of using memory.
        self._queue = queue.Queue(maxsize=30)
        self._error = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def write(self, time_s: float, frame_index: int, original, overlay, wheel: float, speed: float, telemetry=None):
        """Hand one frame to the writer thread (the same files, in the same order, as before)."""
        if self._error is not None:
            raise self._error
        self._queue.put((time_s, frame_index, original, overlay.copy(), wheel, speed, dict(telemetry or {})))

    def _work(self):
        """The writing thread: takes the frames from the queue in their order."""
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._write(*item)
            except Exception as error:           # reported by the next write() / close()
                self._error = error
            finally:
                self._queue.task_done()

    def _write(self, time_s: float, frame_index: int, original, overlay, wheel: float, speed: float, telemetry=None):
        """Write one frame and its rows."""
        if self.original is not None:
            self.original.write(original)
        # frame number + time on the saved video, so a line of events.csv can be found in overlay.mp4
        overlay = overlay.copy()
        h = overlay.shape[0]
        cv2.putText(overlay, f"frame {frame_index}  t={time_s:.2f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, f"frame {frame_index}  t={time_s:.2f}s", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
        self.overlay.write(overlay)
        self._commands.writerow([f"{time_s:.4f}", frame_index, f"{wheel:.1f}", f"{speed:.1f}"])
        row = {"time": f"{time_s:.4f}", "frame": frame_index}
        for k, v in (telemetry or {}).items():
            row[k] = f"{v:.4f}" if isinstance(v, float) else v
        self._telemetry.writerow(row)

    def close(self):
        """Write everything that is waiting and close the files. Without it the videos cannot be played."""
        self._queue.put(None)                    # everything queued is written first
        self._thread.join()
        if self._error is not None:
            print(f"Recording error: {self._error}")
        for writer in (self.original, self.overlay):
            if writer is not None:
                writer.release()
        self._commands_file.close()
        self._telemetry_file.close()
        try:
            # events.csv + summary.json for this video (losses, full-lock moments, stops, violations)
            from src.analyze_run import analyze
            analyze(self.dir, quiet=True)
        except Exception as error:          # the recording itself is already safe on disk
            print(f"Could not analyze {self.dir}: {error}")

"""Recorded races in results/ for the Races list and the Debrief (FR-38..FR-40, FR-44).

results/ on disk is the source of truth; the cloud copy (web/cloud.py) is optional.
"""

import csv
import json
import re
import threading
from datetime import datetime
from pathlib import Path

import cv2

RESULTS = Path(__file__).resolve().parent.parent / "results"
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
# columns sent to the Debrief graphs (all of them would make the page slow on a phone)
DEBRIEF_COLUMNS = ["time", "frame", "wheel", "speed", "offset", "confidence", "state", "delay_ms", "process_ms",
                   "lap", "lap_time", "true_offset_cm", "violation", "armed"]


def race_dir(race_id: str, root: Path = None) -> Path:
    """The folder of one race; refuses anything that is not a plain folder name (no ../ tricks)."""
    root = root or RESULTS
    if not SAFE_ID.match(race_id or "") or race_id in (".", ".."):
        raise ValueError("bad race id")
    path = (root / race_id).resolve()
    if path.parent != root.resolve() or not (path / "telemetry.csv").exists():
        raise FileNotFoundError(race_id)
    return path


def _read_json(path: Path):
    """The JSON file, or {} if it is missing or broken."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _started(path: Path, info: dict):
    """When the race started: from race.json, or from the folder's name."""
    if info.get("started"):
        return info["started"]
    match = re.search(r"(\d{8})_(\d{6})", path.name)
    if match:
        return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S").isoformat()
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def describe(path: Path) -> dict:
    """One race for the list: its name, vehicle, time and main numbers."""
    info, summary = _read_json(path / "race.json"), _read_json(path / "summary.json")
    prefix = path.name.split("_")[0]
    mode = (info.get("mode") or summary.get("mode")
            or ("manual" if summary.get("manual") else prefix if prefix in ("real", "sim", "manual") else "video"))
    return {"id": path.name, "mode": mode, "started": _started(path, info),
            "track": info.get("track", ""), "style": info.get("style", ""),
            "driving_mode": info.get("driving_mode", ""), "summary": summary,
            "has_video": (path / "overlay.mp4").exists(), "synced": (path / "cloud.json").exists()}


def list_races(root: Path = None) -> list:
    """All the recorded races."""
    root = root or RESULTS
    if not root.exists():
        return []
    races = [describe(p) for p in root.iterdir() if p.is_dir() and (p / "telemetry.csv").exists()]
    return sorted(races, key=lambda r: r["started"], reverse=True)


def _number(value):
    """The CSV value as a number; text stays text and empty becomes None."""
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return value if value != "" else None


def load_telemetry(path: Path, columns=DEBRIEF_COLUMNS, every: int = 1) -> dict:
    """Telemetry as {column: [values]} (every n-th row)."""
    with open(path / "telemetry.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[::max(1, every)]
    present = [c for c in columns if rows and c in rows[0]]
    return {c: [_number(r.get(c, "")) for r in rows] for c in present}


def load_events(path: Path) -> list:
    """The events of a race, for the timeline."""
    events = []
    file = path / "events.csv"
    if file.exists():
        with open(file, newline="", encoding="utf-8") as f:
            events = list(csv.DictReader(f))
    return events


def details(race_id: str, root: Path = None) -> dict:
    """Everything the debrief shows about one race."""
    path = race_dir(race_id, root)
    return {**describe(path), "info": _read_json(path / "race.json"), "events": load_events(path),
            "telemetry": load_telemetry(path)}


class FrameReader:
    """Frames of overlay.mp4 as JPEG. Reading on is fast; jumping (seek) is slower but fine for a replay.
    (The videos are MPEG-4 Part 2, which browsers cannot play, so the page shows them frame by frame.)"""

    def __init__(self):
        """No video is open yet."""
        self._lock = threading.Lock()
        self._race, self._cap, self._next = None, None, 0

    def jpeg(self, race_id: str, index: int, root: Path = None, quality: int = 75) -> bytes:
        """Frame number `index` of the overlay video as a JPEG."""
        path = race_dir(race_id, root) / "overlay.mp4"
        with self._lock:
            if self._race != race_id or self._cap is None:
                if self._cap is not None:
                    self._cap.release()
                self._cap = cv2.VideoCapture(str(path))
                self._race, self._next = race_id, 0
            if index != self._next:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self._cap.read()
            self._next = index + 1
        if not ok:
            raise FileNotFoundError(f"{race_id} frame {index}")
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

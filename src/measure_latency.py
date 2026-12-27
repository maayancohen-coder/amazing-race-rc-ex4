"""Measure the video delay of the car's camera, "glass to glass" (Issue #10).

How: the laptop screen flashes black / white at random moments. Point the car's camera at the
screen. The program knows when it changed the screen, and sees in the car's video when the
change arrives. The difference is the delay: camera + video encoder + WiFi + decoder
(+ about one screen refresh, ~10 ms, so the real camera delay is a little lower).

Run (from the repository root), laptop connected to the car's WiFi:
    python -m src.measure_latency                    # measure with the default settings
    python -m src.measure_latency --compare          # try several video settings and compare them
    python -m src.measure_latency --rtsp rtsp://172.16.11.1/live/ch00_0    # another stream of the camera
    python -m src.measure_latency --rtsp 0           # a laptop webcam (to try the tool without the car)

1. Put the car about 20-30 cm in front of the screen, camera toward its middle.
2. In the small preview (bottom right) the green box must be inside the flashing area.
3. Wait: after 20 flashes the result is printed and saved in results/latency.json.
   drive_real reads that file and compensates for the delay. Keys: Q / ESC = stop early.
"""

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.car_link import CarLinkConfig, VideoStream

RESULT_FILE = Path("results/latency.json")
WINDOW = "Latency test - point the car's camera at this screen (Q = stop)"


def roi_brightness(frame, size: float = 0.4) -> float:
    """Mean brightness of the middle of the frame (the part that should see the flashing screen)."""
    h, w = frame.shape[:2]
    y0, x0 = int(h * (1 - size) / 2), int(w * (1 - size) / 2)
    return float(cv2.cvtColor(frame[y0:h - y0, x0:w - x0], cv2.COLOR_BGR2GRAY).mean())


def find_delays(flashes, samples, min_contrast: float = 30.0):
    """Delays [s] between each screen change and the first video frame that shows it.

    flashes: [(time, level)]  level 1 = screen turned white, 0 = turned black
    samples: [(receive_time, brightness)] for every video frame
    A change counts only if it was seen before the next change (otherwise the delay is longer
    than the time between flashes and cannot be matched safely).
    """
    if len(samples) < 10:
        return []
    values = np.array([b for _, b in samples])
    lo, hi = np.percentile(values, 10), np.percentile(values, 90)
    if hi - lo < min_contrast:
        return []                       # the camera does not see the flashes
    mid = (lo + hi) / 2
    times = np.array([t for t, _ in samples])
    delays = []
    for i, (t, level) in enumerate(flashes):
        t_next = flashes[i + 1][0] if i + 1 < len(flashes) else times[-1] + 1
        before = np.nonzero(times <= t)[0]
        if len(before) == 0 or (values[before[-1]] > mid) == bool(level):
            continue                    # the screen was not in the other state before this change
        after = np.nonzero((times > t) & (times < t_next) & ((values > mid) == bool(level)))[0]
        if len(after):
            delays.append(times[after[0]] - t)
    return delays


def measure(url, transport: str, threads: int, flashes_wanted: int, screen=(1280, 720)):
    """Run one measurement. Returns a result dict, or None if the video could not be opened."""
    samples = []
    try:
        stream = VideoStream(url, transport, threads)
    except ConnectionError as e:
        print(e)
        return None
    stream.on_frame = lambda frame, t: samples.append((t, roi_brightness(frame)))
    W, H = screen
    flashes, level, next_flash = [], 0, time.monotonic() + 2.0
    preview, delays, size = None, [], None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    deadline = time.monotonic() + 15 + flashes_wanted * 1.5
    try:
        while len(delays) < flashes_wanted and time.monotonic() < deadline:
            toggled = False
            if time.monotonic() >= next_flash:
                level, toggled = 1 - level, True
                next_flash = time.monotonic() + random.uniform(0.6, 1.0)   # random: cannot fall into step
            img = np.full((H, W, 3), 255 if level else 0, np.uint8)
            frame, _, _ = stream.read(timeout=0.001)
            if frame is not None:
                size = frame.shape[1], frame.shape[0]
                preview = cv2.resize(frame, (W // 4, H // 4))
                ph, pw = preview.shape[:2]
                cv2.rectangle(preview, (int(pw * 0.3), int(ph * 0.3)), (int(pw * 0.7), int(ph * 0.7)), (0, 255, 0), 2)
            if preview is not None:
                img[H - preview.shape[0]:, W - preview.shape[1]:] = preview
            cv2.rectangle(img, (0, 0), (W, 60), (90, 90, 90), -1)
            delays = find_delays(flashes, list(samples))
            text = (f"{url} {transport} threads={threads}   flashes seen {len(delays)}/{flashes_wanted}   "
                    + (f"median {np.median(delays) * 1000:.0f} ms" if delays else "waiting for the camera..."))
            cv2.putText(img, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(WINDOW, img)
            key = cv2.waitKey(1)
            if toggled:
                flashes.append((time.monotonic(), level))     # the new picture is on the screen now
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        stream.close()
    delays = find_delays(flashes, samples)
    gaps = np.diff([t for t, _ in samples]) if len(samples) > 1 else np.array([0.0])
    return {
        "url": str(url), "transport": transport, "decoder_threads": threads,
        "resolution": f"{size[0]}x{size[1]}" if size else "",
        "flashes_seen": len(delays),
        "glass_to_glass_ms": round(float(np.median(delays)) * 1000, 1) if delays else None,
        "min_ms": round(float(np.min(delays)) * 1000, 1) if delays else None,
        "max_ms": round(float(np.max(delays)) * 1000, 1) if delays else None,
        "video_fps": round(len(samples) / max(1e-3, samples[-1][0] - samples[0][0]), 1) if len(samples) > 1 else 0,
        "longest_gap_ms": round(float(gaps.max()) * 1000, 1),
        "time": datetime.now().isoformat(timespec="seconds"),
    }


def other_stream(url: str) -> str:
    """The camera's other stream (ch00_0 <-> ch00_1): often a different resolution / delay."""
    if url.endswith("_1"):
        return url[:-2] + "_0"
    if url.endswith("_0"):
        return url[:-2] + "_1"
    return None


def describe(r) -> str:
    """One result as a line of text."""
    if r is None:
        return "could not open the video"
    if r["glass_to_glass_ms"] is None:
        return f"{r['resolution']}  the camera did not see the flashes"
    return (f"{r['resolution']:>9s}  delay {r['glass_to_glass_ms']:6.1f} ms (min {r['min_ms']:.0f}, "
            f"max {r['max_ms']:.0f}, {r['flashes_seen']} flashes)  video {r['video_fps']} FPS, "
            f"longest gap {r['longest_gap_ms']:.0f} ms")


def main():
    """Measure the camera's delay by flashing the screen, and save it in results/latency.json."""
    parser = argparse.ArgumentParser(description="Measure the car camera's video delay (glass to glass)")
    parser.add_argument("--rtsp", default=CarLinkConfig.rtsp_url, help="video URL, or a webcam number (0)")
    parser.add_argument("--transport", default=CarLinkConfig.transport, choices=["udp", "tcp"])
    parser.add_argument("--decoder-threads", type=int, default=CarLinkConfig.decoder_threads)
    parser.add_argument("--flashes", type=int, default=20, help="flashes to measure")
    parser.add_argument("--compare", action="store_true",
                        help="also try tcp, all decoder threads and the camera's other stream")
    args = parser.parse_args()
    url = int(args.rtsp) if args.rtsp.isdigit() else args.rtsp

    settings = [(url, args.transport, args.decoder_threads)]
    if args.compare and isinstance(url, str):
        settings += [(url, args.transport, 0), (url, "tcp", args.decoder_threads)]
        if other_stream(url):
            settings.append((other_stream(url), args.transport, args.decoder_threads))
    results = []
    for u, transport, threads in settings:
        print(f"Measuring {u}  transport={transport}  decoder threads={threads or 'all'} ...")
        r = measure(u, transport, threads, args.flashes)
        print("  ", describe(r))
        results.append(r)
    cv2.destroyAllWindows()

    good = [r for r in results if r and r["glass_to_glass_ms"] is not None]
    if not good:
        print("No result: the camera did not see the flashing screen. Aim it at the middle of the screen.")
        return
    best = min(good, key=lambda r: r["glass_to_glass_ms"])
    print(f"\nBest: {best['url']}  transport={best['transport']}  decoder threads={best['decoder_threads']}"
          f"  -> {best['glass_to_glass_ms']:.0f} ms")
    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULT_FILE.write_text(json.dumps({"best": best, "all": results}, indent=2), encoding="utf-8")
    print(f"Saved {RESULT_FILE} (drive_real will compensate for {best['glass_to_glass_ms']:.0f} ms)")


def saved_latency_ms():
    """The last measured delay [ms] from results/latency.json, or None if it was never measured."""
    try:
        return float(json.loads(RESULT_FILE.read_text(encoding="utf-8"))["best"]["glass_to_glass_ms"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


if __name__ == "__main__":
    main()

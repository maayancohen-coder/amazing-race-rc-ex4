"""Drive report for the project site: what went well, lessons, hardest moments and what to try next.

Rules of thumb on the recorded telemetry, checked against the SRS targets. Every statement names the
numbers it comes from, so it can be checked in the graph.
"""

from statistics import mean

LOST = {"search", "hold"}
TARGET_DELAY_MS = 150          # NFR-2 / Issue #10
TARGET_FPS = 20
FULL_LOCK = 45.0


def _f(row, key, default=None):
    """A number from a telemetry row, or `default`."""
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return default


def _losses(rows):
    """Stretches where the line was lost: start time, duration, side of the turn, speed before."""
    out, start = [], None
    for i, r in enumerate(rows):
        lost = r.get("state") in LOST
        if lost and start is None:
            start = i
        elif not lost and start is not None:
            out.append(_loss(rows, start, i))
            start = None
    if start is not None:
        out.append(_loss(rows, start, len(rows) - 1, open_end=True))
    return out


def _loss(rows, a, b, open_end=False):
    """One stretch without the line: when, how long, in which turn, and whether the car found it again."""
    before = rows[max(0, a - 10):a] or rows[a:a + 1]
    wheel = mean(_f(r, "wheel", 50) for r in before)
    side = "left" if wheel < 45 else "right" if wheel > 55 else "straight"
    return {"t": _f(rows[a], "time", 0), "dur": round((_f(rows[b], "time", 0) or 0) - (_f(rows[a], "time", 0) or 0), 2),
            "side": side, "speed": round(mean(_f(r, "speed", 0) for r in before), 1),
            # ended by the line found again, not by the car giving up and stopping or by the end of the recording
            "recovered": not open_end and rows[b].get("state") not in ("stop", "e-stop")}


def _verdict(score):
    """The score (0-100) in words, with its color."""
    return ("good", "Good drive") if score >= 75 else ("warn", "OK, with clear things to fix") if score >= 50 \
        else ("bad", "Hard drive: several problems")


def manual_report(rows, summary):
    """The report of a drive with the keyboard."""
    steer = [_f(r, "steer_byte") for r in rows if _f(r, "steer_byte") is not None]
    thr = [_f(r, "throttle_byte") for r in rows if _f(r, "throttle_byte") is not None]
    good, lessons = [f"Manual drive of {summary.get('duration_s', 0)} s recorded ({len(rows)} commands)."], []
    if steer:
        left, right = sum(s < 0x60 for s in steer), sum(s > 0xA0 for s in steer)
        good.append(f"Steering bytes used {int(min(steer)):#04x}..{int(max(steer)):#04x}.")
        if left and right and max(left, right) > 2 * min(left, right):
            lessons.append(f"Hard steering mostly to the {'left' if left > right else 'right'} "
                           f"({max(left, right)} vs {min(left, right)} commands): check the steering calibration (Issue #6).")
    if thr:
        moving = sum(t > 0x80 for t in thr) / len(thr) * 100
        good.append(f"Throttle forward {moving:.0f}% of the time.")
    lessons.append("A manual drive has no camera detection data: use it to calibrate turns and speeds, not to judge the driver.")
    return {"score": None, "level": "info", "verdict": "Manual drive (calibration)", "good": good, "lessons": lessons,
            "moments": [], "next": [], "vs_previous": []}


def drive_report(rows, summary, previous=None):
    """previous: summary of the drive before this one with the same vehicle (or None)."""
    if not rows:
        return {"score": None, "level": "info", "verdict": "No telemetry recorded", "good": [], "lessons": [],
                "moments": [], "next": [], "vs_previous": []}
    if "state" not in rows[0]:
        return manual_report(rows, summary)
    s = summary
    good, lessons, nxt = [], [], []
    score = 100.0
    losses = _losses(rows)
    lost_pct = s.get("lost_percent", 0) or 0
    delay = s.get("mean_delay_ms")
    fps = s.get("fps")
    lowconf = s.get("low_confidence_percent", 0) or 0
    lock = s.get("wheel_full_lock", 0) or 0
    dur = max(s.get("duration_s", 0) or 0, 1e-3)
    violations = s.get("violations", 0) or 0

    # ---- following the line
    if lost_pct <= 5:
        good.append(f"Kept the line almost all the time (lost only {lost_pct}% of the drive).")
    else:
        score -= min(35, lost_pct * 1.2)
        sides = {k: sum(1 for l in losses if l["side"] == k) for k in ("left", "right", "straight")}
        worst_side = max(sides, key=sides.get)
        lessons.append(f"The line was lost {lost_pct}% of the time ({len(losses)} times, longest "
                       f"{s.get('longest_loss_s') or max((l['dur'] for l in losses), default=0):.1f} s). Most losses came "
                       f"{'on straights' if worst_side == 'straight' else f'in {worst_side} turns'} "
                       f"({sides[worst_side]} of {len(losses)}).")
        moving = [_f(r, "speed", 0) for r in rows if (_f(r, "speed", 0) or 0) > 1]
        if losses and moving and mean(l["speed"] for l in losses) > mean(moving) * 1.1:
            lessons.append(f"Losses start at higher speed ({mean(l['speed'] for l in losses):.0f}% before losing the line "
                           f"vs {mean(moving):.0f}% on average): the car enters the turns too fast.")
            nxt.append("Lower the corner speed by about 3–5% (web app: − 5%, or --corner-speed) and compare the line-lost %.")
        if worst_side in ("left", "right") and sides[worst_side] >= 2 * max(1, sides["left" if worst_side == "right" else "right"]):
            nxt.append(f"Losses are one-sided ({worst_side}): check the {worst_side} steering range (Issue #6) and the "
                       "lens/camera alignment.")
    recovered = sum(l["recovered"] for l in losses)
    if losses and recovered == len(losses):
        good.append(f"Found the line again every time ({recovered} of {len(losses)} recoveries).")
    elif losses:
        lessons.append(f"Did not find the line again {len(losses) - recovered} time(s): the car gave up and stopped "
                       f"({recovered} of {len(losses)} recoveries).")
        score -= 10
    long_losses = [l for l in losses if l["dur"] > 2]
    if long_losses:
        nxt.append(f"{len(long_losses)} losses lasted more than 2 s: watch them in the graph (Hardest moments) and check "
                   "the search direction after losing the line.")

    # ---- steering
    per_min = lock / dur * 60
    if lock == 0:
        good.append("The wheel never stayed at full lock: the steering range was enough.")
    elif per_min > 6:
        score -= min(15, per_min)
        lessons.append(f"The wheel was at full lock {lock} times ({per_min:.0f} per minute): the car steers too late or "
                       "the steering range is too small.")
        nxt.append("Look further ahead (racing / center mode look-ahead) or widen the steering range (Issue #6).")

    # ---- latency and speed of the loop
    if delay is not None:
        if delay <= TARGET_DELAY_MS:
            good.append(f"Video delay {delay:.0f} ms, within the {TARGET_DELAY_MS} ms target.")
        else:
            score -= min(15, (delay - TARGET_DELAY_MS) / 4)
            lessons.append(f"Video delay {delay:.0f} ms is above the {TARGET_DELAY_MS} ms target: the car reacts to "
                           f"where it was {delay / 1000 * 0.5 * 100:.0f} cm ago at 0.5 m/s.")
            nxt.append("Try a lower stream resolution or latency compensation (docs/latency.md, Issue #10).")
    if fps:
        if fps >= TARGET_FPS:
            good.append(f"The control loop ran at {fps} FPS.")
        else:
            score -= 10
            lessons.append(f"Only {fps} FPS (target {TARGET_FPS}): check the laptop load and the WiFi signal.")
    if lowconf > 25:
        score -= min(10, lowconf / 4)
        lessons.append(f"The detector was unsure {lowconf}% of the time: lighting, reflections or the track color "
                       "settings (track type / style).")
        nxt.append("Record a short video of the mat in this light and check the overlay (python -m src.process_video).")
    if violations:
        score -= min(30, violations * 10)
        lessons.append(f"{violations} rule violations (lane departure / off track / collision).")
    else:
        good.append("No violations.")

    # ---- compared with the previous drive
    vs = []
    if previous:
        for key, label, better in (("lost_percent", "line lost %", -1), ("mean_delay_ms", "delay ms", -1),
                                   ("mean_speed", "mean speed %", 1), ("wheel_full_lock", "full-lock count", -1)):
            a, b = previous.get(key), s.get(key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != b:
                improved = (b - a) * better > 0
                vs.append({"level": "good" if improved else "bad",
                           "text": f"{label}: {a:g} → {b:g} ({'better' if improved else 'worse'})"})

    moments = [{"t": l["t"], "text": f"Line lost for {l['dur']:.1f} s "
                                    f"{'on a straight' if l['side'] == 'straight' else 'in a ' + l['side'] + ' turn'}"
                                    f" at {l['speed']:.0f}% speed" + ("" if l["recovered"] else " – not recovered")}
               for l in sorted(losses, key=lambda l: -l["dur"])[:5]]
    if not nxt and score >= 75:
        nxt.append("Raise the top speed by 5% and check that the line-lost % stays low.")
    score = max(0, round(score))
    level, verdict = _verdict(score)
    return {"score": score, "level": level, "verdict": verdict, "good": good, "lessons": lessons,
            "moments": moments, "next": nxt, "vs_previous": vs}

"""Summarize the JSON lines from turn_bench.py, one argument per revision."""
import json
import sys
from pathlib import Path

import numpy as np

from sim.track import Track


def metrics(run):
    t, distance, offset, off, lost, look, wheel, _, ms = np.array(run["rows"]).T
    jumps = np.diff(wheel)
    flips = (wheel[:-1] - 50) * (wheel[1:] - 50) < 0
    duration = max(np.diff(np.r_[-1, np.where(lost == 0)[0], len(t)]) - 1) * .04
    track = Track.load(run["track"])
    events = []
    for sign in (1, -1):
        # Contiguous bends above 1/m for at least 10 cm. Count only
        # encountered bends and report completed laps separately.
        active = track.curvature * sign > 1
        segments = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
        for a, b in segments:
            if (b - a) * track.SPACING < .1:
                continue
            start, end = a * track.SPACING, b * track.SPACING
            ids = np.flatnonzero((distance >= start) & (distance < end))
            if not len(ids):
                continue
            i = ids[0]
            ok = distance[ids].max() >= end - .03 and not off[ids].any()
            window = (t >= t[i] - .5) & (t < t[i]) & (lost == 0)
            hit = np.flatnonzero(window & (-sign * look > .1))
            events.append((sign, ok, t[i] - t[hit[0]] if len(hit) else 0))
    return (len(t), lost.sum(), duration, sum(flips & (abs(jumps) > 35)), sum(abs(look) > 1),
            sum(jumps**2), max(abs(offset)) * 100, run["laps"] and not run["violations"],
            run["departures"], run["seconds"]), events, ms


def summarize(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    scores, events, times = zip(*(metrics(run) for run in rows))
    values = np.array(scores)
    n, lost, _, flips, outside, sq, _, clean, dep, seconds = values.sum(axis=0)
    turns = np.array(sum(events, []))
    result = dict(runs=len(rows), frames=n, lost_pct=lost / n * 100, longest_s=values[:, 2].max(),
                  flips=flips, outside=outside, rms=np.sqrt(sq / (n - len(rows))),
                  peak_cm=values[:, 6].max(), clean=clean, departures=dep, mean_s=seconds / len(rows),
                  mean_ms=np.mean(np.concatenate(times)), p95_ms=np.percentile(np.concatenate(times), 95))
    if len(turns):
        result["lead_s"] = turns[:, 2].mean()
        for sign, name in ((1, "left"), (-1, "right")):
            group = turns[turns[:, 0] == sign]
            result[name] = f"{int(group[:, 1].sum())}/{len(group)}"
    return result


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        print(filename, json.dumps(summarize(filename)))

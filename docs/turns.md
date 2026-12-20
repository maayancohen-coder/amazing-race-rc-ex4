# Turns: what changed and what was measured

Issues: "lost the line in a curve - keep turning", "how many seconds ahead the car sees", "logs per video".

## What the real runs showed (results/real_20261214_*)

`python -m src.analyze_run results/real_20261214_205234`:

| | |
|---|---|
| line lost | 33 times in 82 s (27 % of the frames) |
| wheel at full lock for >= 5 frames | 41 times |
| low confidence (< 0.4) | 40 % of the frames |

Almost every loss comes right after the wheel was at full lock with the line escaping to the same side
(`lookahead` +-0.9): the car enters the curve too fast or turns in too late, the line leaves the picture
on the inside of the curve, and then the search sped the car up (search 30 % > corner 26 %).

## Changes (on by default)

* **Lost in a curve: keep turning, do not speed up.** If the wheel was turned more than 40 % when the
  line was lost, the search keeps the same turn and its speed is capped at the corner speed.
* **Understeer guard.** Wheel at full lock and the line still escaping to that side for 2 frames ->
  slow to `understeer_speed` (75 %) of the corner speed until the line comes back toward the middle.
* **Real car in the simulator.** `python -m src.benchmark --real-car --styles pink_mat` runs the
  simulator with the real car's numbers: 188 ms video delay, max steering 12 deg, weaker left steering
  (0.8), pink mat with black lines, top 40 % / corner 26 %.
* **Horizon (display + log).** `src/horizon.py` turns the farthest visible point of the middle line into
  meters on the floor (fisheye camera at 3.5 cm). The overlay shows `sees X m = Y s` and the telemetry
  has `visible_m`, `horizon_s`. Checked against the simulator geometry: within ~4 %.
* **Logs per video.** Every recording now also has `events.csv` (time, frame, event, details) and
  `summary.json`; the frame number is drawn on `overlay.mp4`.

## Tried and left OFF (enable with --set)

| option | idea | simulator result |
|---|---|---|
| `hold_turning=0.4` | lost in a curve: hold the exact arc (state `hold`) | 13/18 vs 16/18 normal; better only with the camera blind 0.4 s in curves |
| `min_horizon=0.6` | never drive faster than seeing 0.6 s ahead | pink_lines 2/4 vs 4/4: the far point jumps, the speed jumps |
| `wide_tight_curves=true` | tight curves: stay outside, turn in late | serpentine: a departure vs none |

Simulator check: 18 runs (pink, pink_mat x oval, chicane, wavy x 3): 16/18 with the changes, 16/18
before them. The simulator camera is not the real one - the real test is on the mat.

## Real run 2026-12-20 (results/real_20261220_171941)

`python -m src.analyze_run` (compared with 2026-12-14): line lost 15/min (was 24/min), full lock 13/min
(was 30/min), lost 24 % of the time (was 27 %).

The worst moment (frames 505-516): a LEFT U-turn, line on the left, wheel full left. Then three frames found
the line only from "boundaries" far on the RIGHT (the edge of the mat, pink -> floor), the last one with
confidence 0.70, and then nothing. The search went RIGHT, into the empty middle of the mat, and stopped.

Fix: the search direction comes from the last **trusted** frame (confidence >= 0.6, and a boundaries-only
frame is trusted only if it does not jump away from the last trusted line). Replaying the run's telemetry
through the new controller changes only this event: the search now goes left
(test: `test_wrong_boundary_frames_before_a_loss_do_not_flip_the_search`).
`distrust_boundary_jumps` (hold such jumps while driving, too) is OFF: no clear result in the simulator.

The telemetry now also has `far`, `far_distance`, `n_dashes`, `target`, so a run can be replayed exactly.

Note on the simulator benchmark: the same code gives 11-16 of 18 runs from run to run (camera noise is not
seeded), so differences of 2-3 runs between versions are noise.

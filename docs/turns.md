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

## Turning circle (measured 2026-12-20, results/manual_20261220_184440 / _202538 / _202758 + phone videos)

Full lock, throttle 16 %, on the floor tiles. The car was tracked in the phone videos, the camera motion
removed (ORB + homography to the first frame), and a circle fitted to the car's path (residual 2-4 px).
Scale: the floor tile and the car's own length in the same frame (car = 0.125 tile); +-10 %.

| side | steering byte (change from 0x80) | diameter, car lengths | in floor tiles |
|---|---|---|---|
| right | 192 (+0x40) | **2.85** | 0.36 |
| left | 64 (-0x40) | **6.2** | 0.77 |
| left | 32 (-0x60) | **5.1** | 0.63 |
| left | 1 (-0x7F) | **4.5** | 0.60 |

* The left side turns much less, and a larger byte helps only partly: the wheels reach their mechanical stop.
  `car_link` now uses the whole range to the left (`steer_left_range = 0x7F`).
* The mat's U-turns (dashed middle line) are about 2.3-3.2 car lengths across. To the right the car makes them;
  to the left, even at 0x7F (4.5), it cannot make the tight one on its own. That needs a reverse manoeuvre
  (back up a little with the wheel to the other side, then forward again).
* The simulator's `--real-car` preset uses these numbers (max_steer 24 deg, left 0.63).
* Not measured yet: whether the RIGHT side also turns further with more than 0x40.

## Track side, near / far check, own path (#30, 2026-12-21)

Real run `results/real_20261221_222756`: the car left the mat in curves. In frames 558, 746 and 1002 the
line was found only from the **boundaries** (one of them was the edge of the mat) and the near sensor
jumped to "hard right" (lookahead +0.45 .. +1.1) while the dash in view, and the track before, were on
the **left**. The car turned full right and drove off the mat.

* **Near vs far check**: boundaries that point to the other side than the dash in view are not followed
  (hold for up to 6 frames, then follow the dash).
* **Remembered track side**: from trusted frames (far sensor). A boundaries-only reading that appears
  after a loss or jump and points hard to the other side is held the same way.
* **Hold the turn** when the line is lost in a curve is now **on** (`hold_turning = 0.4`), at most
  corner / search speed while blind.
* **HUD**: NEAR and FAR pointers on the middle line, the car's own path for the current wheel (dashed),
  and an amber **TRACK** arrow to the side the car turns to while the line is lost. `track_side` is in the
  telemetry.

Replay of the run's telemetry through the new controller: in the three frames the wheel stays at 46-52
instead of 94-100. Simulator with the measured real-car steering (pink_mat, 4 tracks x 3 seeds, 3 laps):
2.61 laps/min, 0 violations (before: 2.60, 0). Faster settings were worse there: top 48 -> 2.12 laps/min
and 21 violations, corner 28 -> 3 violations. With this car's steering, more laps per minute comes from
losing the line less, not from a higher top speed.

## Corridor: the solid lines are the limits (#32, 2026-12-22)

Real run `results/real_20261222_012913` (198 s): better, but the car sometimes saw a far part of the track
(the other side of a U-turn) and cut toward it, over the solid lines. Rule: **the solid lines in front of the
car are the walls of a corridor; the car may not cross them.**

* **Detector**: the solid lines (pieces that reach the picture's edge or are at least 0.3 x the width; a
  middle-line dash seen sideways can look like a short solid piece) and the **edge of the mat** form a wall
  mask. A link of the dash chain - and the first link, from the car to the first dash - may not cross a wall:
  dashes behind a solid line belong to another part of the track (frame 4532: the dashes on the right were
  behind the left boundary). The fitted / guessed middle line is cut where it meets a wall.
* **Wall ahead**: a ray straight ahead from the car gives `wall_free` (0 = wall at the car, 1 = no wall in
  the picture) and rays at +-20/40/60 deg give `open_side` (where the corridor opens). Both are in the telemetry.
* **Controller guard** (`wall_guard`, real car 0.65, off in the simulator by default): wall closer than that
  -> turn to the open side at least `wall_steer` (0.5), harder the closer it is, at most corner speed. Not
  against a clear reading (3+ dashes) that turns the other way. Frames 3099-3111: one weak dash eased the
  wheel to 41-70 while the mat edge was straight ahead and the corridor opened to the right; the guard keeps
  it at 80-82 there.
* **HUD**: `WALL` marker where the straight-ahead ray meets the wall (red when close) with a chevron to the
  open side.

Simulator (pink_mat real-car preset, 4 tracks x 3 seeds, 3 laps): 2.58 laps/min, 0 violations, the same
with and without the guard. Oval 16 seeds: pink 16/16, pink_lines 16/16, white 16/16.

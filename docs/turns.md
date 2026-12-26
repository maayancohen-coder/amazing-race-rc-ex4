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
## Audit of the runs 2026-12-21 23:50 and 2026-12-22 00:34, replay check (#34, 2026-12-22)

Both runs used the OLD controller (`racing` mode; PR #31 was not merged yet on the PC).

* **`steer_byte == 1`** is full LEFT lock, not a reset: wheel 0 -> `0x80 - steer_left_range (0x7F)` = 1 (the
  measured left range, `car_link.py`). Full right is `0x80 + 0x40` = 192. Test: `test_steer_byte_1_is_full_left_not_a_reset`.
* **`stop` 27 % (00:34)** is the end of the run: after 4 s of search (`give_up`) the car stopped, already OFF
  the mat, facing the wall (video 16-24 s). It stayed stopped until the run ended (193 frames, all `source=none`).
  The stop is the safety rule working; the failure is what came before it (next point).
* **Root cause at 13.4-15.0 s**: one dash in view moved steadily from +0.31 to +0.98 (right). One dash gives
  confidence 0.38 < `min_confidence` 0.4, so the frames counted as lost, and the search went full LEFT for
  1.6 s (the last trusted reading had been a weak left one). The car left the mat.
  Fix: **weak guide** (`weak_frames = 3` in the real profile): weak readings (confidence >= 0.3, dashes) that
  agree for 3 frames in a row (each step <= `max_jump` 0.35) steer the hold / search toward them,
  `wheel = 50 + 50 * sign(la) * min(1, max(k_lookahead * |la|, current arc))`, at most corner / search
  speed, and that time does not count toward give-up. A committed turn (#30) the other way still wins.
  Three agreeing frames: a random wrong dash that jumps more than 0.35 each frame never passes.
* **Positive offset bias (+0.17)**: not a calibration error. In drive frames with the line seen, 56 % (00:34)
  are right turns, and in them offset = +0.50 (the line inside, the car swept outside) with the wheel at full
  right lock in 106 of 182 frames: the curve is tighter than the car's turning circle (right 2.85 car
  lengths). Weighted: 0.56 x 0.50 + 0.08 x (-0.47) + 0.37 x (-0.15) = +0.19. The racing line added +0.07 on
  top (target mean); `center` mode (now the profile) removes that part.
* **Delay 195 ms and `compensate: False`**: at Speed 25 % (~0.3 m/s) and full right lock (R ~ 0.36 m) the car
  turns v/R x 0.195 s ~ 9 deg before the picture arrives. In a U-turn the wheel is at full lock anyway, so
  compensation cannot add turning there; it only matters on the way into the curve. See the simulator check below.

* **Steering center 0x70** (measured 2026-12-22, local work in PR #33): the runs above drove with center
  0x80, which pulls right. With the new center and the old right range 0x40, full right became 0xB0 instead of
  the 0xC0 at which the right turning circle (2.85 car lengths) was measured: less turning to the right. The run
  01:29 drove with full right at byte 0xCF (telemetry: wheel 100 -> 207), so `steer_right_range = 0x5F`, the
  same as that run. Whether 0xCF turns tighter than 0xC0 is not measured yet (turning circle, docs above).

**Replay check** (`python -m src.replay results/real_20261222_003435 results/real_20261221_235038`, add
`--video` for the detector too): open loop - the same pictures, today's decisions (it cannot show where the car
would have gone instead). `tests/test_replay.py` runs it on the committed telemetry.

| run | metric | recorded | today's profile |
|---|---|---|---|
| 00:34 | longest full lock while lost [s] | 4.90 (search) | 0.73 (hold) |
| 00:34 | wheel at 13.5-15.0 s | 0 (left) | 88-100 (right, toward the dash) |
| 00:34 | stop frames | 193 | 193 (the car is off the mat: no track in the pictures) |
| 23:50 | longest full lock while lost [s] | 3.83 (search) | 1.54 (hold) |
| 23:50 | stop frames | 141 | 115 |

With the video (`--video`: today's detector with the corridor of #32 AND today's controller):

| run | metric | recorded | replay |
|---|---|---|---|
| 00:34 | lost_percent | 26.7 | 13.9 |
| 00:34 | line_lost events / longest loss [s] | 7 / 1.63 | 3 / 0.07 |
| 00:34 | first stop [s] | 20.7 | 20.2 (both when the car is already off the mat) |
| 23:50 | lost_percent | 25.6 | 19.3 |
| 23:50 | line_lost events | 18 | 8 |
| 23:50 | stop frames | 141 | 119 |

From the telemetry readings alone (no video) `lost_percent` does not go down (30 %): hold frames count as lost,
and the old detector's readings still lose the line where they did. The longest full lock in DRIVE grows in the
video replay (5.1 / 6.1 s): open loop, the pictures keep showing the line escaping because the recorded car did
not turn - in a real drive the car would turn and the line would come back. Only a drive can show that.

Simulator check of delay compensation (pink_mat real-car preset with 188 ms delay, 4 tracks x 3 seeds, 3 laps,
center + commitment): without compensation 2.66 laps/min, 0 violations; with `latency = 0.195`
2.03 laps/min, 24 violations (chicane 4, serpentine 20). Extrapolating the error by 0.195 s x its derivative
amplifies the noisy single-dash readings. **Compensation stays off on the real car.**

## Runs 2026-12-22 21:23 and 21:37:58, audit (#36)

* **Delay ~200 ms** = the camera's measured glass-to-glass time (188.3 ms, `results/latency.json`: camera
  encoder + WiFi + RTSP decoder, already without buffering: `nobuffer`, buffer size 1, 1 decoder thread, which
  took it from 629 to 188 ms) + frame age (mean 12.9 ms). It is not spent in our program: `delay_ms =
  camera_delay_ms + frame_age_ms` (`src/vehicle.py`), process time is separate (9.6 ms). Summaries now also
  log `mean_frame_age_ms`, `wall_close_percent` and `pauses_s`.
* **WALL**: the guard did not change the wheel in a single frame of 21:23 (replay with and without it); the
  marker is the HUD only.
* **Hold** is bounded (`hold_seconds`, then search, then give-up): longest hold 1.34 s in 21:23. The full-lock
  holds (25-28 s) were toward the track (TRACK arrow right).
* **Corridor cost**: on 21:37:58, 36-38 s the car was near / over the outer line, the track in view, and the
  detector took nothing (full left hold 2.7 s). The check of the FIRST link (car -> first dash) was the cause:
  frames with a line 86.6 -> 73.3 % (21:37:58) and 98.6 -> 83.0 % (21:23). `corridor_start` is now off by
  default; the links between dashes and the cut of the fitted line at a wall stay. After 8 frames with dashes
  in view and nothing inside the corridor, the corridor is lifted for that frame (`corridor_recover_frames`).
* **Speed**: 21:23 went 26 -> 33 % in 0.15 s on the short straight and entered the second right U-turn too fast
  (left the mat at 16-18 s). Real profile `accel_per_second` 60 -> 25. 21:37:58 (top 28) never passed 28.
* **Red signs** (start sign): pixels within 6 % of the width around saturated red are not line pixels
  (`ignore_red`). In 21:23 the line the car followed at 19.5-21.5 s was the far track, not the sign, so this is
  a safety net, not the fix of that moment.

## The third turn (2026-12-22, runs 21:23 and 21:37)

Real run `real_20261222_212314`: two turns fine, the third (second half of the U-turn) not. What happened:
14.3 s wheel full LEFT just before the right turn; 15.4-17.3 s full right, but already aimed at the outer line; 17.4 s the
dash seen from the side was read as a solid line, the line was "lost" and the wheel eased to 76; 18.0 s pieces of the
outer line were read as the middle line. `real_20261222_213758` failed in the same U-turn.

* **Lines by their real size** (`DetectorConfig.metric`, `src/ground.py`): every line is measured on the floor. Seen from
  end to end and up to 5.5 cm = a dash; longer = a solid line; wider than a dash = writing. The next dash must be one
  step (2-9 cm) ahead on the floor, in the direction of this one, and not behind a solid line.
* **Steering by a circle on the floor** (`floor_reach`): the wheel is the circle from the rear axle to the point of the
  middle line 14 cm away, for where the car is now, not 0.2 s ago.
* **Line lost in a curve** (`floor_memory`): the line is followed as it was last seen for 18 cm more.
* **Enough throttle in curves** (`floor_top`, `floor_corner` in m/s): the Speed % comes from the measured motor. In this mode
  `corner_speed` is not used while the line is seen; `--top-speed` still is the limit.

Simulator, 5 runs of 75 s, top speed 34: old 1 lap per run (68-75 s) and put back by hand 1-2 times; new 1-2 laps per run
(28-40 s), never put back. Solid lines are still touched 1-4 times per run. A hard left before the U-turn is rarer, not
gone (wheel 24-44, once 0; old 0-45). With a car that differs from the measurements: speed -30 / +40 % and steering trim still
fine; with 15-25 % less steering it sometimes leaves the road.

Tried and removed: averaging the correction with a point twice as far (3 times put back instead of 0).
## First drives on the real mat (2026-12-22 22:29 - 22:34, top speed 28)

* `real_20261222_222937`: three full rounds in a row without a hand on the car: 14.0, 13.7 and 13.9 s. In each of them the car
  left the mat for a moment in the SECOND U-turn (the corner with "2A") and came back by itself, so they are not clean laps.
  Later it left there and did not come back.
* `real_20261222_223326`: passed the third turn 3 of 3 times and made one full round (about 12 s).
* The floor rules accept fewer lines (21:23: a trusted line in 70 % of the frames, the picture rules 88 %, some of them
  wrong lines); the line memory covers the gaps.
* In `real_20261222_223326` the car drove 19-25 cm/s, 2.3 - 3 times what the measured motor curve says for that throttle
  (it was 1.0 - 1.6 times in the older runs). So the line memory and the delay correction moved the line too little, and the
  car ran wide in the U-turns.

## The real speed, from the picture

`src/speed_meter.py` follows corners of the lines from picture to picture and finds the motion of the car on the floor
(4 ms per picture; within about 1 cm/s of the slow offline odometry). The driver compares it with the motor curve and learns
the ratio while driving (`speed_scale` in telemetry.csv, the speed itself is `measured_speed`). The ratio corrects the line
memory, the delay correction and the throttle, so 16 cm/s on a straight and 6 cm/s at full lock are kept with any battery.
The top speed is still the upper limit of the throttle.

Simulator, `class_mat`, 60 s runs, top speed 28 ("crossed" = the car went over a line):

| real speed / motor curve | speed measured | lap | crossed per run | put back |
|---|---|---|---|---|
| 2.4 (as on 22.12) | no  | 15 - 21 s | 9, 7 | 0, 1 |
| 2.4 | yes | 27 - 29 s | 1, 4, 1 | 0 |
| 1.0 | yes | 35 - 40 s | 0, 2, 1 | 0 |
| 1.7 | yes | 27 - 30 s | 1, 4, 4 | 0 |
| 3.0 | yes | 22 - 29 s | 1, 2, 2 | 0 |

The price is time: the laps are slower. Faster: `"floor_top"` (straight, m/s) and `"floor_corner"` (full lock) in the
controller part of `config/profiles.json`; 0.22 / 0.10 gave 19 s laps but 5 - 9 crossings. Also tried and not kept: braking
earlier for a curve that is coming, and bending the remembered line more.

**Not driven on the real car yet.** Off the mat, on a plain floor, there is little to follow and the measured speed is wrong.

The profile's top speed is 28 now, the speed of these drives. To go back to the old rules: remove `floor_reach`,
`floor_memory` and `"detector"` from `config/profiles.json`.

## Run 2026-12-22 22:19: turning to the boxes at the end of the mat (#38)

* **8.59 s, wheel 100 -> 0 with the line at +0.16**: the damping term. Frames come in bursts (dt 0.016-0.2 s)
  and the error's rate was divided by the tiny dt. The rate now uses at least 1/30 s and its term is bounded to
  0.3 of full lock (`derivative_min_dt`, `derivative_max`). Replay of the telemetry: wheel jumps > 50 per run
  16 -> 10 (21:23), 8 -> 5 (21:37:58), 60 -> 37 (01:29). That wrong full-left frame had also committed the
  turn LEFT (#30), so when the line was lost at 9.67 s the search went left, toward the boxes.
* **8.3-10.4 s, dashes on the foot of a box / the sign**: a dash within 45 px below the mat edge must have mat
  above it (`on_road_check`, `_on_road`). Where a box hides the edge (the box reads as surface, its letters as
  line pixels) the median visible edge is used.
* Replay with the full video: wheel at 8.59 s 48 (was 0), the lost line at 9.67-10.0 s holds RIGHT (100).
  Frames with a line: 22:19 80.3 -> 78.9 %, 21:23 98.6 -> 94.2 %, 21:37:58 86.7 -> 85.4 %; the frames lost in
  21:23 and 21:37:58 are all with the car off the mat facing the floor (checked on the video).
* `FRAME` (HUD, telemetry `frame`) is the camera's frame counter since connecting; the recording starts at the
  first armed frame (31 in 22:19). Row i of telemetry.csv = frame i of original.mp4 / overlay.mp4: the +31 is
  a constant offset, not a skew.
* Delay 199 ms mean = camera glass-to-glass 188 ms + frame age 10.7 ms (summary.json).

## Speed under the driver's control (#45, 2026-12-23)

Run 15:13 drove at an almost constant 28 % (top 28): with the floor steering, the speed came from `floor_top`
(0.16 m/s, about 30 %), so a higher `--top-speed`, the Up key or the web app's Top % changed nothing above ~30 %.
Now `_floor_speed` uses the driver's settings: Top % on a straight, Corner % at full lock, in between by the bend,
and never less throttle than keeps the car moving in a tight curve (`floor_corner` through the motor model).
Real profile: top 34, corner 29. (Back to 28 / 26 for the submission: the only speed with a clean lap on the real
mat. For the faster setting: `--top-speed 34 --corner-speed 29`.)

Realistic simulator (class mat, 2 seeds x 60 s, `python -m src.compare_sim_real --seeds 2 --seconds 60`):

| setting | lap times [s] | off track | laps/min |
|---|---|---|---|
| before, top 28 (as 15:13) | 35.8, 33.9 | 0 | 1.0 |
| top 28 / corner 26 | 36.8, 35.0 | 0 | 1.0 |
| top 34 / corner 29 | 25.8, 23.9, 23.4, 24.7 | 0 | 2.0 |
| top 37 / corner 29 | 24.9, 21.1, 23.5, 20.6 | 1 | 2.0 |
| top 40 / corner 30 | 20.1, 20.0, 14.5, 17.9, 17.3, 19.3 | 3 | 3.0 |


## Run 22:29, 9.1-11.4 s: the infield between two parts of the track (#43)

* 9.13 s: 8 dashes, confidence 1.0, line at the far left: the car turned full left (a strong reading).
* 9.58-11.26 s: no dashes; between two solid lines the detector drew their middle as the line ("boundaries",
  confidence 0.70 - the CNF bar) while VIS was 0. The floor steering did not steer by it (no floor path: it
  followed its memory of the line), but the memory held full left at 28 % for 1.7 s, because the "0.18 m" of
  memory is measured with the motor model, which counted the distance slowly.
* Changes: the real profile takes no middle from two solid lines (`middle_from_boundaries` false: two solids
  without dashes between them are not a lane on this mat); the floor memory lasts at most
  `floor_memory_seconds` 0.8 s, then the ordinary hold / search / give-up limits apply.
* `FRAME` 396 vs video frame 264: the recording starts at camera frame 132 (first telemetry row), and RACE counts
  from the start of the race, 7.4 s before the first recorded frame. Constant offsets, not a skew.
* PROC 13.9 ms mean in 22:29 (21:23: 9.6 ms): the metric detector (floor maps, floor chain). FPS 23.2.

## A/B protocol tools and lap 2+ map speed (#59, 2026-12-26)

* `python -m src.drive --vehicle real --record --set NAME=VALUE ...` sets controller values for one run
  (B2: `--set wall_guard=0`, B3: `--set map_speed=true`). race.json now records `wall_guard`, `map_speed`, `low_fps`.
* `python -m src.ab_report A=results/... B1=results/... --out results/ab_<date>` prints / writes the A/B table with
  pass/fail (boundaries_only_frames 0, wheel jumps <= 2/min, lost <= A + 2 and <= 12 %, no loss > 1 s, DLY p95 <= 240,
  FPS >= 20, no stop). The real car has no lap counter yet (#47), so lap_time_s stays empty for real runs.
* Lap 2+ (`map_speed`, off by default): `_floor_speed()` takes min(driver speed, map speed), the map speed is Top %
  when the next `map_ahead` 1.0 m of the learned bend profile is below `map_straight` 0.3, Corner % above
  `map_curve` 0.6 or at a hazard, linear between. Only when the map is ready and matches (`TrackMemory.match` >= 0.8),
  FPS >= `low_fps`, delay p95 <= 240 ms and no loss > 0.5 s in the last 3 s. Hazards: map positions where the line was
  lost > 0.3 s (`TrackMemory.mark_hazard`, saved in maps/<name>.json).
* Throttled PC: below `low_fps` 15 frames/s the speed is capped at Corner % (24 Dec: 9-10 frames/s, car left the track).

Realistic simulator, class mat, 2 seeds x 90 s:

| setting | lap times [s] | lane departures | off track / put back |
|---|---|---|---|
| top 37 / corner 30 | 21.2 19.8 19.5 19.3 / 19.0 19.6 17.6 19.2 | 12 | 0 / 0 |
| top 37 / corner 30 + map | 21.2 20.3 20.8 22.6 / 19.0 20.7 20.0 21.1 | 7 | 0 / 0 |
| top 42 / corner 30 | 20.2 17.3 17.2 16.7 / 17.6 16.8 16.4 18.3 16.8 | 13 | 1 / 2 |
| top 42 / corner 30 + map | 20.2 17.8 20.5 18.6 / 17.6 17.7 18.9 19.0 | 6 | 0 / 0 |

## Run 2026-12-26 16:23: last right turn, the floor memory straightened up (#62)

15.7-16.0 s the line got weak (one dash) entering the right turn, wheel 63 -> 80. 15.9-17.9 s HOLD on the floor
memory at 28 % for 2 s, the wheel going 80 -> 66 (straightening up inside the turn), while three weak readings at
+0.87..+0.98 (the line far right) were ignored because the memory came first. From 18 s the car was off the mat,
stuck at the edge (identical pictures for 5 s). Fixes: steady weak readings (weak guide, 3 frames) now come before the
memory; in a turn the memory never turns less than the wheel at the loss; with #43 the memory lasts at most 0.8 s.
Realistic simulator 34/29, 2 x 90 s: the same with and without this change (seed 1 left the track twice in both).

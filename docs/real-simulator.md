# The realistic simulator: measured from the real car

`python -m src.drive --vehicle sim --track class_mat` now drives a simulated copy of **our** car on a copy of
**our** mat, with the real car's own settings (`config/profiles.json`, `real`). Everything below was measured from
the videos and telemetry the car recorded itself, not guessed. All numbers are in `sim/real_car.py`.

![simulator and real video](images/sim_vs_real.jpg)

## Why the old simulator was not enough

| | old simulator | real car (measured) |
|---|---|---|
| road width | 30 cm | **about 12.8 cm** |
| tightest curves (middle line) | 20 cm or more | **well under 10 cm**; the car itself needs 10.5 cm to the right, 16 cm to the left |
| speed at Speed 25 % on a straight | 30 cm/s | **about 8 cm/s** |
| speed at Speed 25 % at full lock | 30 cm/s | **about 2-3 cm/s**: the motor almost stalls |
| dashes | 2 cm, gap 3 cm | **3.2 cm, gap 2.1 cm** |
| lens | even fisheye, looks straight ahead | axis off the picture center, camera turned about 9 deg to the left |
| frames | exactly 30 per second | 24 per second on average, uneven, sometimes a freeze of 1.5-2 s |
| background | a far picture | a desk 25 cm from the mat, with a dark gap under it |

## How it was measured

1. **Lens and camera angle**: in the full-lock circles (`manual_20261220_*`) the car turns exactly 360 degrees between
   two equal pictures. That fixes the focal length and the distortion. The horizon row and the equal length of the
   dashes on the mat fix the tilt.
2. **Motion**: with the lens known, the floor in every picture gives how far the car moved and turned since the
   picture before (video odometry). Eight stretches of driving gave speed and turning for each command byte.
3. **The mat**: a photo from above (2026-12-22), straightened with the four corners of the board. Set to 70 x 100 cm,
   the 60 cm floor tiles around it come out as 59.7 and 60.0 cm, so the size is right. The middle line follows the
   real dashes, and the distance to the solid lines is measured every 4 cm (it changes from 4.7 to 9.2 cm: the mat
   is drawn by hand). The photo itself (`sim/tracks/class_mat.jpg`), in the camera's colors, is what the simulated
   camera sees, so every dash has its real shape.
4. **Colors, frame times**: averages over four runs, and the times in `telemetry.csv`.

![the photo, and what was measured in it](images/class_mat_map.jpg)

## How close is it?

**Same commands, same motion?** The recorded command bytes were given to the simulated car, and its motion was
compared with the video in windows of 120 frames:

| run | used for fitting? | distance real / sim | turning real / sim |
|---|---|---|---|
| `012913` | yes | 689 / 577 cm | 881 / 948 deg |
| `012117` | yes | 200 / 176 cm | 305 / 252 deg |
| `235038` | yes | 203 / 193 cm | 86 / 130 deg |
| `003435` | **no** | 104 / 98 cm | 115 / 102 deg |
| `222756` | **no** (3 windows only) | 153 / 139 cm | 80 / 102 deg |

**Same program, same behavior?** `python -m src.compare_sim_real` drives the simulated car with today's program:

| | real `012117` / `012913` | simulator, 6 runs of 90 s: middle (range) |
|---|---|---|
| line lost, % of the time | 23.1 / 19.9 | 26.1 (22.4 - 41.8) |
| line lost, times per minute | 10.9 / 20.2 | 13.0 (10.2 - 18.0) |
| wheel at full lock, % | 47.0 / 36.1 | 47.5 (40.5 - 50.4) |
| low confidence, % | 26.0 / 22.7 | 30.1 (27.1 - 46.1) |
| fewer than 3 dashes in view, % | 38.2 / 41.7 | 51.5 (41.2 - 58.6) |
| mean throttle (byte - 128) | 17.7 / 19.1 | 18.4 (18.2 - 18.7) |
| frames per second | 22.8 / 22.7 | 21.9 (21.4 - 22.7) |

The simulated car also fails where the real one did: mostly at the two hairpins. It is a little pessimistic: it sees
few dashes, and is unsure, somewhat more often than the real car.

The real runs used the program of the night of 22.12, before the corridor (#32) and the weak guide (#34) were
merged, so a small difference is expected.

**First thing it showed** (6 runs of 90 s each, not tried on the real car yet): at corner speed 26 % the motor almost
stalls at full lock, so the car crawls and the 4 s give-up time ends before it finds the line. With
`corner_speed=34 search_speed=34` laps per minute went from 0.78 to 2.11, but the car crossed the solid lines more
often (7-10 times per run instead of 2-4). Laps after being put back by hand are counted too.

## What is still a guess

- **Speeds above Speed 40 %**: never recorded. The curve is continued in a straight line up to 1.2 m/s.
- **Absolute speeds** (+-5 %): the video gives lengths in camera heights; 3.5 cm is used, the mat gives 3.6-3.7 cm.
- **Car size** in the lane-departure check (3.5 cm wide) and reflections of the lamps on the tape (not drawn).
- The other tracks are 30 cm wide: the same car, but easier than the mat. Judge the real car's program on `class_mat`.

## Using it

```bash
python -m src.drive --vehicle sim --track class_mat             # watch it drive
python -m src.drive --vehicle sim --track class_mat --seed 3    # the same run again
python -m sim.run_sim --track class_mat                         # drive it yourself with the arrows
python -m src.compare_sim_real                                  # real and simulated numbers side by side
python -m src.compare_sim_real --set corner_speed=34            # try a setting before trying it on the mat
python -m src.drive --vehicle sim --track oval --car ideal      # the old, simple car
```

When the car leaves the mat or stands still for 3 s it is put back on the road a little further on, as we do by hand.
These moments are counted ("put back"); a good program needs none. `--no-rescue` turns it off.
Every run has a different battery (1.0 - 2.5 times the measured motor curve, as seen in the real runs) and steering trim, so compare settings over several seeds, not one run.

**After every real test**: add the run to `--runs` in `compare_sim_real`. If a real number is outside the simulated
range, something changed in the car, and `sim/real_car.py` has to be measured again. `src/car_link.py` (steering
center, ranges, throttle limits) is shared, so a change there reaches the simulator by itself.

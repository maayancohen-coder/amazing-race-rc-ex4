# Testing Strategy

How we know that the car works, before it drives in class. The requirements (FR / NFR / AC) are in the
[SRS](SRS.md).

## The idea: cheap tests first

A bug should be caught by the cheapest level that can see it. A unit test takes milliseconds; a run on the mat
needs the car, a charged battery and the mat itself.

| Level | Question it answers | How | When |
|---|---|---|---|
| 1. Automated tests | Does each part do what it should? | `python -m pytest` | before every commit |
| 2. Simulator benchmark | Does the whole driver complete laps? | `python -m src.benchmark` | after a change to vision or control |
| 3. Real-video benchmark | Does the camera's real picture still work? | `python -m src.benchmark_video` | after a change to vision |
| 4. The real car | Does it really drive? | `python -m src.drive --vehicle real --record` | after levels 1-3 pass |

Levels 2 and 3 complete each other: the simulator knows the true position of the car but its picture is not
real; the videos are real but the car in them does not react to our commands.

## Level 1 - automated tests

Tests run without a window, a car, a network connection or files from outside the repository.
Random camera noise uses a fixed seed, so a failure can be repeated.

| Area | File | Requirements |
|---|---|---|
| Lane detection, control, lost line, full laps by camera only | `tests/test_vision.py` | FR-3, 5, 11, 13, 15-18, 47, 48, 52, 57 |
| Real pictures of the class mat | `tests/test_real_mat.py` | FR-3 |
| Curves, losing the line in a curve, run analysis | `tests/test_turns.py` | FR-13, 15 |
| Learning the track | `tests/test_track_memory.py` | FR-54, 55, 55a, 55b |
| Simulator and its timing | `tests/test_simulator.py` | FR-26, 60 |
| Tracks, track editor, menu | `tests/test_tracks.py` | FR-28, 62, 63, 65 |
| Violations | `tests/test_violations.py` | FR-25, 66-68 |
| Simulator / real car switch, preflight, video loss | `tests/test_vehicle.py` | FR-30, 70-74 |
| Commands to the car, stop when commands stop | `tests/test_car_link.py` | FR-14, NFR-2a, NFR-11 |
| Video delay | `tests/test_latency.py` | NFR-2 |
| Driving display | `tests/test_hud.py` | FR-31, 75 |
| Web app, emergency stop, races list | `tests/test_web.py` | FR-41-44, 76-78, NFR-4 |
| Training and the real-video benchmark | `tests/test_training.py` | FR-45, 46 |
| Solid lines are not crossed (corridor) | `tests/test_corridor.py`, `tests/test_markers.py` | FR-3, 11 |
| Lines by their size on the floor, speed from the picture | `tests/test_metric_lines.py`, `tests/test_speed_meter.py` | FR-3, 13 |
| Recorded drives played back through the driver | `tests/test_replay.py` | FR-3, 11 |
| The simulated copy of the real car | `tests/test_real_simulator.py` | FR-26, 27 |
| Lap time from the video, 60-second race | `tests/test_measure_laps.py`, `tests/test_vehicle.py` | FR-23, 24 |
| Project site | `tests/test_site_report.py` | - |

Rule: when a bug is fixed, a test that fails without the fix is added. If it was seen on the real car, the
picture or the telemetry of that moment becomes the test (example: `tests/real_frames/`).

## Level 2 - simulator benchmark

```bash
python -m src.benchmark --laps 2                # every track x every color
python -m src.benchmark --laps 2 --real-car     # the same, with the real car's delay, steering and speeds
```

A run **passes** if it completes all its laps with no violation. The benchmark's camera noise is not seeded, so
one or two runs can change between two identical versions. Compare the number of passes, not a single run.

## Level 3 - real-video benchmark

```bash
python -m src.benchmark_video
```

Compare the `ALL` line with the last saved table in `results/`. A change to the detector is good if
`usable_percent` goes up **and** `jumps_per_min` does not. More usable frames together with more jumps usually
means that the detector started to accept wrong lines.

## Level 4 - the real car

1. Wheels off the ground: `python -m src.drive_manual`. Check left, right, forward and stop.
2. Preflight: `python -m src.drive --vehicle real --record` checks the video before the car may move.
3. Three runs of 60 s on the mat (`--seconds 60`), always recorded. Between the runs change **one** thing only.
4. Write down for each run: full laps, times the car left the lane, times a person touched the car.
   `python -m src.measure_laps <folder>` gives the lap time from the video; check it by watching.
5. After each run look at `summary.json` and at `events.csv` (time and frame of every lost line), and open
   `overlay.mp4` at those frames.

**Pass:** one full lap in less than 60 s without leaving the lane and without touching the car (AC-1).
**Goal:** 9 of 10 runs without leaving the lane (NFR-10).

## Acceptance criteria - where they are checked

| AC | Checked by | Status, 2026-12-27 |
|---|---|---|
| AC-1 full lap in under 60 s | level 4 (level 2 in the simulator) | simulator: yes. Real car: **yes**, 9.8 s best lap, 4 laps in 40.7 s ([results](results.md)) |
| AC-2 overlay on a real video | `python -m src.process_video results/final_20261227_182033/original_360p.mp4` | works |
| AC-3 all simulator tracks | level 2 | see [results](results.md) |
| AC-5 camera hidden | `test_vision.py`, `test_vehicle.py` | tested without the car |
| AC-6 videos and CSV per race | every `--record` run | works |
| AC-7 speed and delay | levels 2-3, `docs/latency.md` | processing: yes. Total delay is about 215 ms, within the 250 ms of NFR-2 |
| AC-8 a non-CS student starts a race | ask a student, use a stopwatch | tried on 27.12 with a non-CS student: worked in 9 of 10 attempts. The time was not measured |
| AC-9 replay | `test_web.py` | tested |
| AC-10 black, white and pink | level 2, `test_vision.py` | see [results](results.md) |
| AC-11 racing line faster than center | compare `--mode racing` and `--mode center` | measured in the simulator: **not faster** |
| AC-12 track map faster than no map | `python -m src.benchmark` with and without `--no-memory` | measured in the simulator: **not faster** |
| AC-13 track changed between laps | - | **no test yet** |
| AC-14 reverse and find the lane | `test_vision.py` | logic tested, not on the mat |

Also missing: the real car does not count laps while it drives (only afterwards, from the video).

## Demo day

- [ ] Batteries of the car and the laptop charged; a spare battery
- [ ] `python -m pytest` and one simulator race pass on the laptop that will be used
- [ ] Laptop plugged in, other programs closed: `PROC` under 20 ms and `FPS` above 20 on the screen
- [ ] No old track map: delete `maps/real_track.json`, and drive with `--no-memory`
- [ ] Speed: the default (top 40 %, corners 30 %). Do not raise it during the race
- [ ] Laptop on the car's WiFi, preflight passes, camera lens clean
- [ ] `--record` is on, and someone films the track from the side with a phone
- [ ] A recorded simulator race is ready, in case the WiFi fails
- [ ] After the race: copy the run folder and the phone video to a second place the same day

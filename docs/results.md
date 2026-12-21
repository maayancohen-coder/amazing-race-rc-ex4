# Results and Conclusions

Measured 21-22.12.2026. Commands to repeat every number are in [Training and Benchmark](training.md) and
[Testing Strategy](testing-strategy.md).

## Summary

| | Simulator | Real car (class mat) |
|---|---|---|
| Full lap in under 60 s without leaving the lane (minimum to pass) | **yes**, on every track | **not yet** |
| Laps in 60 s | oval 8, wavy (pink lines) 7, serpentine 3 | 0 |
| Processing per frame | 6 ms | 5-6 ms |
| Video delay | 0-188 ms (simulated) | 188-199 ms |

The framework is complete: overlay, simulator, autonomous control loop, recording, phone app, benchmarks and
training. The open problem is perception on the real mat: the car loses the middle line in 26-38 % of the
frames of a drive, so it never completes a lap.

## Simulator

**Recorded 60-second races** (`python -m src.drive --vehicle sim --track T --style S --seconds 60 --seed 0 --relearn --headless --record`):

| Race folder | Laps | Lap times [s] | Violations |
|---|---|---|---|
| `results/sim_oval_white_20261221_234342` | 8 | 8.07, 7.03, 6.50, 6.57, 6.50, 6.50, 6.53, 6.53 | none |
| `results/sim_serpentine_black_20261221_234535` | 3 | 20.17, 18.70, 17.67 | none |
| `results/sim_wavy_pink_lines_20261221_234439` | 7 | 10.10, 8.77, 8.23, 8.27, 8.03, 8.27, 8.10 | none |

The first lap is slower: the track is still being learned. The videos (`original.mp4`, `overlay.mp4`) are
on the laptop, not in git.

**Benchmark, 4 tracks x 5 colors, 2 laps** (`results/benchmark_sim_*.csv`):

| | Passed | Best lap: oval / wavy / chicane / serpentine [s] |
|---|---|---|
| Ideal car, top speed 100 % | 15 / 20 | 6.8 / 9.0 / 8.8 / 18.4 |
| Real car's handicaps (188 ms delay, weak left steering, speed 40 %) | 18 / 20 | 14.4 / 18.5 / 18.3 / 38.1 |

All failures are on the pink surface (pink and pink_mat) and on serpentine with pink lines. White and black
pass everywhere.

**Acceptance checks in the simulator** (white and black, 3 laps, mean best lap):

| Check | Result |
|---|---|
| AC-11: racing line faster than center? | **No.** Center was 0.1-0.3 s faster on oval, wavy and chicane; the same on serpentine. |
| AC-12: track map faster than vision only? | **No.** Vision only was as fast or faster (serpentine 17.1 s vs 17.8 s). |

Both ideas are implemented and safe (no violations) but do not give the speed we expected. To keep the
first-lap safety and lose less time, `--mode center` is a reasonable choice for the race.

## Real videos

`python -m src.benchmark_video`, 14 videos, 17,651 frames in which the car was driving
(`results/benchmark_video_20261222.csv`):

| Videos | Frames with a usable line | Line jumps per minute |
|---|---|---|
| Course videos (`data/fpv/4.mp4`) | 91 % | 62 |
| Course videos (`data/fpv/demo1.mp4`) | 55 % | 8 |
| Our drives on the class mat (14-22.12) | 41-76 % | 17-70 |
| **All** | **56 %** | **45** |

Processing: 5.9 ms per frame on average, well under the 33 ms of 30 FPS (NFR-1).

## Training

| | Training set | Validation set (never trained on) | Verdict |
|---|---|---|---|
| Detector, on real videos | 13.6 -> 17.8 | 21.4 -> 26.4 | **keep current**: one lap less in the simulator (2.74 -> 2.72) |
| Controller, simulator with the real car's handicaps | 2.66 -> 2.92 laps | 2.74 -> 2.83 laps | **adopt**, after a test on the mat |

The controller's new settings: `k_offset 0.5 -> 0.91`, `corner_speed 26 -> 39`, `brake_per_meter 45 -> 36`,
`outside 0.4 -> 0.33`, `inside 0.3 -> 0.19`. They won on 4 of the 6 validation runs and lost on 2 (both pink).
Not yet in the code: `results/training_controller_20261222_000953.json`.

## Real car

| Date | Drives | Line lost (% of frames) | Longest loss |
|---|---|---|---|
| 14.12 | 7 | 18-41 % | - |
| 20.12 | 2 | 13-24 % | 8.4 s |
| 21-22.12 | 4 | 26-38 % | 1.6-23 s |

Every drive: `results/real_*/` (`commands.csv`, `telemetry.csv`, `events.csv`, `summary.json`).

**What we learned**

1. **Video delay matters most.** The default OpenCV decoder delayed the video by 629 ms. One decoder thread
   brought it to 188 ms ([latency](latency.md)). At 0.5 m/s that is still 10 cm of driving blind.
2. **The car turns less to the left.** Measured turning circle: 2.85 car lengths to the right, 4.5 to the left
   ([turns](turns.md)). The tightest left U-turn of the mat is narrower than that.
3. **The real mat is harder than the simulator.** Glossy tape looks grey, objects beyond the mat look like
   dashes. Every case we found became a test (`tests/real_frames/`).
4. **The simulator is too easy.** 18 of 20 simulator runs pass with the real car's handicaps, but 0 real laps.
   The simulator needs the real mat's look: reflections, clutter, the low camera.

## Next steps

1. Test the trained controller settings on the mat, record, compare with `python -m src.benchmark_video`.
2. Lap counting on the real car (FR-23) and a 60-second limit (FR-24).
3. A reverse manoeuvre for the tight left U-turn.
4. Obstacle avoidance (FR-6-10) - not implemented in Ex4.

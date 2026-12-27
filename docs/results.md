# Results and Conclusions

Measured 21-24.12.2026 (simulator and benchmarks), real drives of 22-27.12. How to repeat the numbers: [Training and Benchmark](training.md) and
[Testing Strategy](testing-strategy.md). Every drive is on the project site, with its video and graphs.

## Summary

| | Simulator | Real car (class mat) |
|---|---|---|
| Full lap in under 60 s (minimum to pass) | **yes** | **yes** |
| Best lap | 6.6 s (oval) | **9.8 s** (final run, 27.12) |
| Laps in one minute | 3 - 8 | **4 laps in 40.7 s** (final run, 27.12) |
| Longest drive that stayed in the lane | 60 s | 54 s (the whole recording) |
| Processing per frame | about 6-18 ms | 16-18 ms |
| Video delay | simulated | 188 ms, about 215 ms with processing |

The system does the whole job: it finds the middle line in live video, marks it in yellow, computes Wheel and
Speed, and drives the car around the class mat with no human in the loop.

## Official races

Click a race to watch its video. Every folder has the original video, the overlay video and `commands.csv` (`time, frame, wheel, speed`), with one
row per video frame. Git holds 640x360 copies of the videos, most of them with people blurred; the full videos are on the laptop.

### Real car

| Folder in `results/` | Speed setting (top / corner) | Lap | What happened |
|---|---|---|---|
| [`final_20261227_182033`](../results/final_20261227_182033/README.md) **(final run)** | 40 / 30 % | 9.8 s | **27.12.2026, 18:20: 4 laps in 40.7 s** (10.0 / 9.8 / 10.2 / 10.6 s), measured from a video taken from above. It left the track in the fifth lap |
| [`real_20261223_151339`](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=real_20261223_151339) | 28 / 26 % | 36 s | 54 s on the mat until the recording ended. The line was lost for 0.4 s at most |
| [`real_20261222_222937`](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=real_20261222_222937) | 28 / 26 % | 14 s | Three laps in a row (14.0 / 13.7 / 13.9 s) with an earlier version, but the car ran wide in the U-turns. Not counted as clean |

Lap times come from the video: the time until the camera sees the same place again
(`python -m src.measure_laps results/real_20261223_151339`). That the first drive stayed between the solid lines
was checked by eye on sampled frames of the overlay video; the car has no sensor for it.
"Violations: 0" in `summary.json` of a real drive means *not measured*, not *none*.

### Simulator, 60 seconds each

| Folder in `results/` | Car | Laps | Best lap | Lane departures |
|---|---|---|---|---|
| [`sim_oval_white_20261224_125453`](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=sim_oval_white_20261224_125453) | ideal | 8 | 6.60 s | 0 |
| [`sim_wavy_white_20261224_125453`](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=sim_wavy_white_20261224_125453) | ideal | 6 | 8.50 s | 0 |
| [`sim_serpentine_black_20261224_125453`](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=sim_serpentine_black_20261224_125453) | ideal | 3 | 17.87 s | 0 |
| [`sim_class_mat_class_mat_20261224_125118`](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=sim_class_mat_class_mat_20261224_125118) | copy of the real car | 1 | 35.78 s | 2 |

On the simulated class mat the lap time (35.8 s) is almost the same as the real one with the same settings (36 s).
The simulated car touched the solid line twice; there the lane is only 5-9 cm wide on each side of the car's path.

## Race version

`main` drives exactly like the tag `race-v1`. Faster driving changes (#55, #57, #60, #62) were tried and taken out before
the submission, because they gave no clean lap on the real mat. They are kept in the git history for the final project.
In the simulated copy of our car, 3 drives of 60 s each:

| Version | Speed (top / corner) | Laps per minute | Lane departures | Left the track |
|---|---|---|---|---|
| `race-v1` (submitted) | 28 / 26 % | 1.3 | 5 | 0 |
| with the changes | 28 / 26 % | 1.3 | 5 | 1 |
| with the changes | 34 / 29 % | 2.7 | 10 | 2 |

Three drives are few: this shows that the changes are not proven better, not that they are worse.

## Benchmarks

**Simulator** (`results/benchmark_sim_20261224.csv`): 4 tracks x 4 colors, 2 laps, ideal car: **16 of 16 passed**.
On 21.12 it was 15 of 20, with the failures on pink.

**Real videos** (`results/benchmark_video_20261224.csv`):

| Video | Frames with a usable line |
|---|---|
| Course video `4.mp4` | 90 % |
| Course video `demo1.mp4` | 33 % |
| Drive 22.12, 22:29 | 78 % |
| Drive 23.12, 15:13 | 99 % |

`demo1.mp4` went down from 55 % (21.12): the detector now knows the real size of the lines on our mat, and
the lines of that track are different.

## What worked

1. **Low video delay.** One decoder thread instead of the default: 629 ms -> 188 ms ([latency](latency.md)).
2. **Working in real sizes.** Finding the lines by their size on the floor, and steering along a circle on the floor,
   gave the first full laps ([turns](turns.md)).
3. **A simulator measured from our own drives** ([realistic simulator](real-simulator.md)). It fails in the same
   places as the car, so a change can be tried before the car is charged.
4. **Recording everything.** Most of the fixes came from looking at the frame where the line was lost.

## What did not work

1. **Speed.** With the top speed at 55-70 % the car left the mat. The clean drive was at 28 %.
2. **Racing line and track memory** are safe, but gave no better lap times in the simulator, so the real car drives in
   `center` mode.
3. **Automatic training.** The settings it found won in the simulator, but were never proven on the mat, so they are
   not used.
4. **Live lap counting on the real car.** Laps are measured after the drive, from the video.

## Left for the final project

Obstacles, other cars and overtaking, live lap counting on the real car, higher speed, and stronger tests against
light changes and reflections.

## Credits

The connection to the car (addresses and command packet) is based on
[naomital/my-car-control](https://github.com/naomital/my-car-control), the starting point given in the course.

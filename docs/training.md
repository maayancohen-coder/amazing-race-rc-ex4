# Training and Benchmark

## What is trained

The driver has no neural network: it finds the lines with classic image processing and steers with a controller.
So nothing learns from thousands of labelled pictures. Two things do improve automatically:

| | What improves | Where | How |
|---|---|---|---|
| 1 | The **settings** (gains, speeds, thresholds) | simulator and real videos | `python -m src.train` |
| 2 | The **track map** | while driving | learned in the first lap, saved in `maps/` (`src/track_memory.py`) |

## How the settings are trained

Like evolution: start from the current settings, try small random changes, keep the best, repeat.

```bash
python -m src.train controller     # in the simulator, with the real car's delay, steering and speeds
python -m src.train detector       # on the real videos in data/fpv/ and results/real_*/
```

| | `controller` | `detector` |
|---|---|---|
| Trained on | 4 simulator runs (oval, wavy, serpentine x 2) | two thirds of the real videos |
| Score | laps in 60 s; counting stops at the first violation | % usable frames, minus 1 per line jump per minute |
| Validated on | 6 other runs, with other noise, other colors, and a track it never saw (chicane) | the other third of the videos, **and** the 6 simulator runs |

**Why a validation set?** Settings can fit the training runs by luck. The verdict is `ADOPT` only if the new
settings also win on runs they were not trained on.

**Why the penalty for jumps?** Without it, the easiest way to more "usable" frames is to accept wrong lines.

**The program never changes the code.** It saves every attempt (`results/training_*.csv`) and the verdict
(`results/training_*.json`). A person decides, and then tests on the mat.
To try settings: `python -m src.benchmark --set corner_speed=30` or
`python -m src.benchmark_video --set min_contrast=30`.

## Benchmarks

| | Simulator | Real videos |
|---|---|---|
| Command | `python -m src.benchmark` | `python -m src.benchmark_video` |
| Measures | laps, lap times, violations, distance from the middle line | usable frames, longest gap, line jumps, processing time |
| Cannot measure | the look of the real room and mat | laps and true position: nobody marked where the line really is |

The videos are not in git (too large). The detector runs with the real car's settings. Put the videos in `data/fpv/`, or record runs with `--record`.
Results: [results.md](results.md).

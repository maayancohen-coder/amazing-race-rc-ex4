# The Amazing Race – Autonomous RC Car (I2SE Ex4)

An end-to-end autonomous driving framework for a mini FPV RC car: from a live
video feed to real-time steering and speed commands — no human in the loop.

**Result (final run, 27 December 2026, 18:20):** the real car drives **4 laps of the class mat in 40.7 seconds** by itself
(the minimum is one lap in 60). In the simulator: 3 to 8 laps per minute with no lane departure.

[![Final run, the last of the 4 laps](results/final_20261227_182033/last_lap.gif)](https://maayancohen-coder.github.io/amazing-race-rc-ex4/final.html)

**[▶ Watch the whole final run](https://maayancohen-coder.github.io/amazing-race-rc-ex4/final.html)** (plays in the browser) - [its times and data](results/final_20261227_182033/README.md) -
[Results and conclusions](docs/results.md) - [an earlier drive, 23 December](https://maayancohen-coder.github.io/amazing-race-rc-ex4/race.html?id=real_20261223_151339) (no sign-in needed)

## Start Here (no programming needed)

1. Install [Python](https://www.python.org/downloads/) (on Windows, mark *Add Python to PATH*).
2. On this page press **Code > Download ZIP** and unzip it.
3. Open a terminal in that folder and type:
   ```bash
   pip install -r requirements.txt
   python -m web
   ```
4. Scan the QR code with a phone on the same WiFi, choose **Simulator** and press **START**.

For the real car, connect the laptop and the phone to the car's WiFi and follow the [real car guide](docs/real-car-setup.md).

## The Assignment, Requirement by Requirement

| Requirement | Where |
|---|---|
| Repository, problem and scope | this page |
| Software requirements (SRS) | [docs/SRS.md](docs/SRS.md) |
| Technical review of simulators | [docs/simulation-review.md](docs/simulation-review.md) |
| A simulator close to the real car | [`sim/`](sim), [docs/real-simulator.md](docs/real-simulator.md) |
| Control loop, the same in the simulator and on the car | [`src/controller.py`](src/controller.py), [`src/race.py`](src/race.py), [docs/turns.md](docs/turns.md) |
| Overlay: middle line in yellow, Wheel and Speed | [`src/lane_detector.py`](src/lane_detector.py), [`src/hud.py`](src/hud.py) |
| Training and benchmark (simulator and real videos) | [docs/training.md](docs/training.md) |
| Testing strategy | [docs/testing-strategy.md](docs/testing-strategy.md) |
| Recorded races: original, overlay, CSV `time, frame, wheel, speed` | [`results/`](results) |
| Recorded demo | [final run, 27.12.2026, 18:20](results/final_20261227_182033/README.md) |
| Simple phone app (web) | [`web/`](web), [docs/web-app.md](docs/web-app.md) |
| Results and conclusions | [docs/results.md](docs/results.md) |

## Problem Statement

Given a live first-person-view (FPV) video feed from a mini RC car, design a
real-time control loop that drives the car autonomously around a track.
The goal is to complete as many laps as possible within 1 minute without
crossing the track boundaries; the minimal requirement is one full lap in under 1 minute.

The system receives video frames as input and outputs two control commands
per frame: **Wheel** (steering, e.g. 50% = straight, 55% = slightly right) and
**Speed** (forward; reverse only to recover after losing the lane). All control decisions are made by the
computer — there is no human in the loop.

## Key Goals

- **Real-time performance** – process frames fast enough to avoid noticeable
  delay between what the camera sees and the command sent to the car.
- **High-fidelity simulator** – a simulation that looks and behaves as close as
  possible to the real FPV video and the car's control dynamics.
- **Live telemetry** – the simulator displays real-time telemetry
  (wheel, speed, FPS, latency, lap time, lane offset).
- **Track selection** – the simulator lets the user choose between different tracks.
- **Adaptive speed** – full speed on straights, braking before curves: a near sensor (where the line is
  in front of the car) steers, a far sensor (the farthest visible point of the line) sees the next curve.
- **Track memory** – the track is learned in the first lap and saved in `maps/<track>.json`; from then on
  the car knows the next curves before the camera sees them. (In the final run on the real car the map was not active.)
- **Driving modes** – Racing line (default in the simulator with the ideal car: wide arcs, outside-inside-outside
  through curves), Center (on the middle line, default on the real car), and Road (stay on the right side, like a real road).
- **Violation alerts** – the simulator flashes an alert (and can beep) on lane departure, leaving the track,
  collision or driving the wrong way, and logs every violation.
- **Fail-safe and recovery** – when the lane is lost the car slows down and turns toward where it last saw
  the line, without stopping (`--lost reverse` for the older stop-and-back-up recovery).
- **Debrief mode** – replay each race with the overlay video synchronized to its telemetry.

## Scope

### In scope
- Real-time lane-center detection, marked as an overlay (yellow line) on the video
- Support for black, white and colored tracks, including pink (pink surface or pink lines)
- Computing and displaying the required controls (Wheel %, Speed %) on each frame
- Adaptive speed control and a fail-safe for lost lane detection
- Automatic lap counting and lap timing in the simulator; on the real car, laps are measured from the video after the drive
- A live telemetry dashboard and a post-race debrief (replay) mode
- A simulator with track selection and live telemetry, calibrated to match the real car
- A real-time control loop, demonstrated first in simulation and then on the real car
- Recording of every race: original video, overlay video, and a CSV log of
  `<time, frame, wheel, speed>` at the original video frame rate
- A simple web-based smartphone app for running the system (KISS)
- A training mechanism and benchmark, both in simulation and on real videos
- A testing strategy and a live demo in class

### Out of scope
- Racing in reverse (reverse is used only for recovery)
- Racing against other cars on the same track
- Obstacle detection and avoidance (left for the course final project)
- Hardware modifications to the RC car
- Driving outside a marked track (open roads, unmarked surfaces)

## Requirements Overview

- Must work in a live demo in class
- **KISS** – usable by any student, not only CS students
- Control runs fully autonomously (no human in the loop)
- Full requirements are defined in the [SRS](docs/SRS.md)

## Quick Start – Simulator

```bash
pip install -r requirements.txt
python -m sim.run_sim                                     # menu: choose track, style, obstacles; drive with the arrows
python -m sim.run_sim --track wavy --style black --obstacles
python -m sim.run_sim --track oval --auto                 # ground-truth autopilot (simulator self-test)
python -m sim.track_editor                                # draw your own track
python -m pytest                                          # run the tests (pip install pytest)
```

**The simulator copies the real car** (default): lens, motor, steering, video delay, WiFi and room were measured from
the real runs, and `class_mat` is the real mat in its real size. How, and how close it is:
[Realistic simulator](docs/real-simulator.md). `--car ideal` gives the simple car of before.

Available tracks: `class_mat` (the real mat), `oval`, `wavy`, `chicane`, `serpentine` (U-turns, like the class mat). Styles: `white`, `black`, `pink` (pink sheet, white lines),
`pink_lines` (white sheet, pink lines).

**Your own track:** draw it with the mouse in the track editor, or write a JSON file –
see [How to add a track](docs/how-to-add-a-track.md).

## Project Site

All documents and every recorded race, with its video and telemetry graphs: **https://maayancohen-coder.github.io/amazing-race-rc-ex4/** (built by `.github/workflows/pages.yml` on every push to `main`; locally: `pip install markdown`, then `python -m website.build` and open `_site/index.html`).

**Add new drives to the site:** `python -m website.videos` (makes small videos with the people blurred; needs ffmpeg), then `git add results`, commit, push and merge to `main`.

## Quick Start – Web App (phone)

```bash
python -m web            # prints a link + QR code: open it on a phone on the same WiFi
```

Choose Simulator or Real car, the track and the driving mode, and tap **START**. Live video with the HUD,
telemetry and graphs, a big **EMERGENCY STOP**, and every recorded race with a frame-by-frame debrief.
Races can also be copied to Firebase (optional). Details: [Web app guide](docs/web-app.md).

## Quick Start – Lane Detection and Autonomous Driving

```bash
python -m src.process_video results/final_20261227_182033/original_360p.mp4 --show   # overlay on a real FPV video
python -m src.drive --vehicle sim --track wavy --style black   # the car drives itself in the simulator (camera only)
python -m src.drive --vehicle sim --track oval --laps 2 --record   # -> results/sim_oval_white_<date_time>/
python -m src.drive --vehicle sim --track oval --laps 2 --seed 3            # same seed = the same run again (camera noise)
python -m src.drive --vehicle sim --track class_mat        # like the real car on the real mat
python -m src.compare_sim_real                             # is the simulator still like the real car?
python -m src.drive --vehicle sim --sound                  # beep on every violation
python -m src.drive --vehicle sim --track oval --relearn   # forget the saved map and learn the track again
python -m src.drive --vehicle real --record                # the real car (see docs/real-car-setup.md)
python -m src.drive --vehicle real --record --seconds 60   # a 60-second race
python -m src.measure_laps results/real_20261223_151339    # lap time of a recorded real drive
```

The videos of the course are too large for git: put them in `data/fpv/` and give their path in the same way.

**Simulator or real car – one program.** `--vehicle sim` (default) or `--vehicle real` switches only the
vehicle (`src/vehicle.py`); the detector, controller, overlay, recording and telemetry are the same
(`src/race.py`). Defaults for each vehicle are in `config/profiles.json` (the real car gets lower speeds and a
give-up time). On the real car a preflight checklist runs first (video arriving, video rate, delay measured),
and the car does not move until you press ENTER. The screen always shows `[SIM]` or `[REAL]`, and every
recording saves `mode` in `telemetry.csv`, `summary.json` and `race.json`.
`python -m src.drive_sim` and `python -m src.drive_real` still work (same as `--vehicle sim` / `--vehicle real`).
`--mode` is still the driving mode (racing / center / road).

Each processed video / race produces `overlay.mp4`, `commands.csv` (`time, frame, wheel, speed`,
one row per original frame, with the real frame timestamp) and `telemetry.csv`.

**Aviation-style HUD** (Issue #19). The driving view looks like a fighter HUD / primary flight display: annunciators
(`SIM`/`REAL`, driving mode, state, map) top-left; the steering scale (Wheel, 50 = straight, red = full lock) and a
lane-deviation scale top-center; `MASTER WARNING` (red: violation, stopped) / `MASTER CAUTION` (amber: line lost, low
confidence, large delay) top-right; a speed tape with bugs for the top speed (cyan) and the planner's limit (amber) on
the left; confidence and look-ahead bars on the right; in the picture, the flight path marker (where the car points)
and the flight director cross (where the controller aims). Bottom: data block (track, FPS, processing, delay) and
chronometer (lap, lap time, best lap). `--hud classic` shows the old text panel.

| Driving | Line lost + violation | Real-car mode, paused (simulator picture, staged values) |
|---|---|---|
| ![HUD](docs/images/hud_drive.jpg) | ![HUD warning](docs/images/hud_warning.jpg) | ![HUD paused](docs/images/hud_real_paused.jpg) |

**How it works:** the detector keeps only the area below the horizon, detects the track type
(white / black), extracts thin painted lines with a top-hat filter, separates short blobs (dashes)
from long ones (solid boundaries), chains the dashes from the bottom up into the middle line and
fits a curve through them. The controller steers toward the middle line a bit ahead of the car,
slows down in curves, and applies the fail-safe when the lane is lost.

## How the Final Version Drives

```
camera -> lane_detector -> controller (tiers) -> car_link -> car      about 24 times a second
              |                 |                                      18 ms of processing per frame
              +---- hud / overlay / recorder / telemetry ----+         about 210 ms from the lens to the command
```

1. **See.** The dashes and the solid lines are found, and their place on the floor is computed in meters.
2. **Correct for the delay.** The picture is about 0.2 s old, so the line is moved back by the way the car drove since then.
3. **Decide how sure we are.** Three dashes or more: follow them at once. Two or one: more gently. Only a solid line ahead:
   turn to its open side. The side is a vote of the last 4 frames, so one wrong frame does not turn the wheel.
4. **Set the speed.** Up to 40 % on the straights and 30 % in curves, and slower before a solid line or while the video stutters.
5. **Send and record** Wheel and Speed; every frame is saved with all its values.

| File | What it does |
|---|---|
| [`src/drive.py`](src/drive.py) | The program: one command for the simulator and the real car |
| [`src/race.py`](src/race.py) | One race: read, detect, decide, drive, draw, record |
| [`src/lane_detector.py`](src/lane_detector.py) | The picture -> middle line and solid lines |
| [`src/controller.py`](src/controller.py), [`src/tiers.py`](src/tiers.py) | The lines -> Wheel and Speed |
| [`src/ground.py`](src/ground.py), [`src/speed_meter.py`](src/speed_meter.py) | Meters on the floor, video delay, the car's real speed |
| [`src/car_link.py`](src/car_link.py) | Video and commands over the car's WiFi |
| [`config/profiles.json`](config/profiles.json) | All settings of the simulator and of the real car |

The measurements behind it: [docs/turns.md](docs/turns.md).

## Training, Benchmark and Results

```bash
python -m src.benchmark --laps 2                 # simulator: every track x every color
python -m src.benchmark_video                    # real videos (data/fpv/, results/real_*/)
python -m src.train controller                   # search better settings, checked on a validation set
```

- [Testing strategy](docs/testing-strategy.md) - four levels, from unit tests to the real car
- [Training and benchmark](docs/training.md) - what is trained and how
- [Results and conclusions](docs/results.md) - the official races, what worked and what did not

## Project Structure

| Folder     | Contents                                              |
|------------|-------------------------------------------------------|
| `docs/`    | SRS, simulation review, [testing strategy](docs/testing-strategy.md), [training](docs/training.md), [results](docs/results.md) |
| `src/`     | Lane detection, controller, overlay, recording        |
| `sim/`     | Simulator, tracks and telemetry display               |
| `results/` | Sample CSV logs and overlay videos                    |
| `web/`     | Web app for the phone (`python -m web`)               |
| `config/`  | Profiles per vehicle, web app settings                |
| `tests/`   | Automated tests                                       |

## Team

- Maayan Cohen – [@maayancohen-coder](https://github.com/maayancohen-coder)
- Talya Elmaliah – [@talyaelmaliah-dot](https://github.com/talyaelmaliah-dot)
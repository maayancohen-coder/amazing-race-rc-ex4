# Technical Review: Simulators for an FPV RC Car

**Goal:** choose (or build) a simulator that is as close as possible to the real
FPV video and control behavior of our mini RC car (To Do item 3–4).

## 1. What the real car looks like

Based on the course FPV videos (`4.mp4`, `demo1.mp4`):

| Property | Observation |
|----------|-------------|
| Camera height | Very low, almost at floor level |
| Lens | Wide-angle with visible fisheye distortion at the image edges |
| Resolution / rate | 848×478, ~25 FPS, **variable frame rate** |
| White track | White paper, black solid boundaries, black dashed middle line |
| Black track | Black mat, white dashed middle line, colored borders (orange/green/blue) |
| Track shape | Tabletop scale, tight curves, serpentine sections |
| Background | Upper half of the frame is cluttered: people, desks, chairs, projector |
| Edge cases | Boundaries leave the frame in sharp curves; paper edge and dark floor visible |

## 2. Evaluation criteria

Derived from the SRS:

| # | Criterion | Why it matters |
|---|-----------|----------------|
| C1 | Visual similarity to the real FPV (low camera, wide FOV, fisheye) | A controller tuned on a "clean" camera fails on the real car |
| C2 | Custom tracks, in both black and white versions | FR-28, FR-47–FR-49 |
| C3 | Static obstacles | FR-29 |
| C4 | Python API, same pipeline for sim and real car | FR-30 |
| C5 | Runs on a standard student laptop, no dedicated GPU | C-3 |
| C6 | Car dynamics close to a small Ackermann-steered RC car | FR-27 |
| C7 | Easy to install for any student (KISS) | NFR-8 |
| C8 | Telemetry, lap counting, ground truth for benchmarking | FR-23, FR-31, FR-45 |

## 3. Candidates

### 3.1 Donkey Car Simulator (gym-donkeycar / sdsandbox)
- Unity-based 3D simulator with a Python (OpenAI Gym) wrapper; communicates over TCP/JSON.
- Several built-in tracks, including small-scale race tracks.
- Camera is configurable: field of view, fisheye distortion on x/y axes, image size (up to 512 px).
- Recent releases added a lap counter, last lap time and car odometry.
- **Pros:** designed for small RC cars; realistic 3D rendering; fisheye support; built-in lap data.
- **Cons:** custom tracks with our exact textures (black mat / white paper) require Unity work;
  separate binary to download; image size limited.

### 3.2 Gym-Duckietown
- Lightweight simulator written in pure Python/OpenGL (Pyglet); installed with pip.
- Accurate camera (fisheye) distortion, extensive domain randomization, multiple maps and a random map generator.
- Supports obstacles (duckies, other robots).
- **Pros:** fast, open, runs on a laptop; strong sim-to-real tools.
- **Cons:** tile-based "Duckietown" road style (city intersections) rather than a race track;
  models a differential-drive robot, not an Ackermann RC car; restyling tracks means editing its tiles/textures.

### 3.3 AWS DeepRacer
- 1/18 scale RC car with a 3D simulator, oriented to reinforcement learning.
- The managed service was removed from the AWS Console on December 15, 2025; it is now an
  open-source "DeepRacer on AWS" solution that must be deployed in one's own AWS account.
- **Pros:** closest to our use case in spirit (small car, race tracks, fisheye camera).
- **Cons:** cloud-only, RL-only workflow, AWS costs, no local real-time loop with our own controller.

### 3.4 CARLA
- High-fidelity Unreal Engine simulator for full-size autonomous driving research, with a Python API.
- Requires a dedicated GPU (8 GB VRAM recommended for the UE4 version; RTX 3000 series with 16 GB for the UE5 version) and ~20 GB of disk.
- **Pros:** photorealistic; many sensors; industry standard.
- **Cons:** full-size city roads, not a tabletop track; far too heavy for a student laptop (fails C5, C7).

### 3.5 tinycarlo
- Small 2D Gym simulator for model cars; custom tracks defined in a YAML file; configurable camera resolution and ROI.
- Originally targeted the Carolo-Cup (white markings on a black surface).
- **Pros:** very light; custom tracks; black-track style out of the box.
- **Cons:** simplified rendering; smaller community; needs verification of current maintenance.

### 3.6 Custom simulator (Python + OpenCV)
- Track drawn as a top-down image (white paper or black mat textures, any layout, obstacles as sprites).
- FPV frame produced by projecting the top-down view through a virtual camera matching the
  real one (height, pitch, FOV), then applying fisheye distortion calibrated from the real videos.
- Background clutter added from real footage above the horizon.
- Car motion from a kinematic bicycle model, with steering/speed response calibrated against the real car.
- **Pros:** full control over every criterion; exact track textures; trivial track editor and track map
  ground truth; runs anywhere OpenCV runs; same code path as the real pipeline.
- **Cons:** development effort; physics is simplified (no tire slip unless modeled).

## 4. Comparison

✅ = good, ⚠️ = partial / needs work, ❌ = poor

| Criterion | Donkey | Duckietown | DeepRacer | CARLA | tinycarlo | Custom |
|-----------|:------:|:----------:|:---------:|:-----:|:---------:|:------:|
| C1 Visual similarity (low cam, fisheye) | ✅ | ✅ | ⚠️ | ⚠️ | ⚠️ | ✅ |
| C2 Black & white custom tracks | ⚠️ | ⚠️ | ❌ | ❌ | ⚠️ | ✅ |
| C3 Static obstacles | ✅ | ✅ | ✅ | ✅ | ⚠️ | ✅ |
| C4 Python API, same pipeline | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ |
| C5 Runs on a student laptop | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ |
| C6 Ackermann RC dynamics | ✅ | ❌ | ✅ | ⚠️ | ⚠️ | ⚠️ |
| C7 Easy install (KISS) | ⚠️ | ✅ | ❌ | ❌ | ✅ | ✅ |
| C8 Telemetry / laps / ground truth | ✅ | ⚠️ | ⚠️ | ✅ | ⚠️ | ✅ |

## 5. Recommendation

**Primary: a custom Python/OpenCV simulator (3.6).**
It is the only option that reproduces both course tracks exactly, matches the real camera,
supports track selection, obstacles and a track editor, and runs on any laptop with no extra
install. It also gives exact ground truth (car pose, track map) for the benchmark and for the
racing-line / track-learning features.

**Secondary: Donkey Car Simulator (3.1)** as an independent 3D cross-check of the controller
(different rendering, real physics engine), to make sure the controller is not over-fitted to our own simulator.

**Not selected:** CARLA (hardware, scale), DeepRacer (cloud-only since Dec 2025, RL-only),
Duckietown (city tiles, differential drive), tinycarlo (kept as a reference for track-definition design).

## 6. Calibration plan (sim ↔ real)

1. Estimate camera height, pitch and FOV from the real videos (vanishing point of straight track lines).
2. Estimate fisheye distortion coefficients from straight lines that appear curved near the image edges.
3. Build the white and black track textures from photos of the real tracks.
4. Measure steering and speed response of the real car (Wheel % → turn radius, Speed % → m/s) once the car is received.
5. Validate: run the lane detector on real and simulated frames of similar scenes and compare
   detection results and lane-offset statistics.

## 6a. Real mat vs simulator: lane detection (#25, 2026-12-21)

The real run `results/real_20261221_145252` was replayed through `LaneDetector` (the replay gives the
same results as the run's telemetry). Before the change, 74 % of the frames that followed dashes had
only 1-2 of them, and the picked "dash" was often not the middle line:

| cause | example frames | rule added |
|---|---|---|
| dark things above the far edge of the mat (shoe, door, floor) | 198, 764 | find the mat's top edge; ignore line pixels above it; near the edge a dash needs road above it too |
| the far end of a thin solid line breaks into short pieces | 198, 575 | a "dash" within 20 px beyond the far end of a solid line, on its direction, is a piece of it |
| glossy middle-line tape looks grey, not black | 198 | chroma-drop option (`chroma_drop_gain`), **off**: no gain on the real run, more departures in the simulator |
| stains / printed marks taken as one dash | 575, 2303 | not changed: one dash alone has confidence < 0.4, so the controller treats it as "line lost" |
| a dark object on the mat itself | 764 | not solved |

Replay of `real_20261221_145252` (3313 frames):

| | before | after |
|---|---|---|
| frames without a line | 1302 | 1040 |
| frames with confidence >= 0.4 | 42.4 % | 46.3 % |

Simulator, oval, one lap, camera-noise seeds (laps without departure):

| style | before | after |
|---|---|---|
| white (seeds 0-11) | 12 / 12 | 12 / 12 |
| black (seeds 0-11) | 12 / 12 | 12 / 12 |
| pink (seeds 0-15) | 11 / 16 | 14 / 16 |
| pink_lines (seeds 0-11) | 10 / 12 | 11 / 12 |
| pink_mat (seeds 0-11) | 10 / 12 | 10 / 12 |

The mat-edge rule also helps #24 (pink: 11 -> 14 of 16), but does not solve it.
Tests: `tests/test_real_mat.py` (three real frames in `tests/real_frames`).

## 7. Sources

- Donkey Car documentation – Donkey Simulator: https://docs.donkeycar.com/guide/deep_learning/simulator/
- gym-donkeycar releases: https://github.com/tawnkramer/gym-donkeycar/releases
- Gym-Duckietown: https://github.com/duckietown/gym-duckietown
- AWS DeepRacer FAQ: https://aws.amazon.com/deepracer/faqs/
- CARLA quick start: https://carla.readthedocs.io/en/latest/start_quickstart/
- tinycarlo (PyPI): https://pypi.org/project/tinycarlo

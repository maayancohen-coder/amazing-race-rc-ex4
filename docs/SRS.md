# Software Requirements Specification (SRS)
## The Amazing Race – Autonomous RC Car (I2SE Ex4)

| Version | Date       | Description   |
|---------|------------|---------------|
| 0.1     | 2026-12-06 | Initial draft |
| 0.2     | 2026-12-06 | Support for both black and white tracks |
| 0.3     | 2026-12-06 | Driving modes, racing line, track learning, lane-departure definition |
| 0.4     | 2026-12-09 | Reverse for recovery (lecturer's recommendation) |
| 0.5     | 2026-12-09 | Tracks in any color, including pink |
| 0.6     | 2026-12-09 | Track selection menu, user-defined tracks, track editor |
| 0.7     | 2026-12-09 | Violation alerts in the simulator |
| 0.8     | 2026-12-14 | Two sensors (near / far), maximum speed with braking before curves, saved track maps, searching instead of stopping when the lane is lost, low-latency video |
| 0.9     | 2026-12-22 | Obstacle detection and avoidance removed from Ex4 (left for the final project) |
| 1.0     | 2026-12-24 | Matches what was built: real car interface, default driving modes, delay limits, 60-second race, open points (Section 7) |
| 1.1     | 2026-12-27 | Final run: AC-1 reached on the real car with 4 laps in 40.7 s |
| 1.2     | 2026-12-27 | Requirements of the final driving version (3.18), all recorded files (5.3), requirements traced to code and tests (Section 8) |

---

## 1. Introduction

### 1.1 Purpose
This document specifies the requirements for an autonomous driving framework
for a mini FPV RC car. It defines what the system must do, how well it must do
it, and how each requirement will be verified. It serves as the reference for
design, implementation, testing and the final demo.

### 1.2 Scope
The system receives a first-person-view (FPV) video feed from a mini RC car and,
in real time, computes steering (Wheel) and speed (Speed) commands that drive the
car around a track — with no human in the loop. The goal is to complete as many
laps as possible within 1 minute without a lane departure.

The system includes:
- A real-time vision and control pipeline (lane detection, control)
- A simulator, calibrated to the real car's video and dynamics, with track selection
- A live telemetry dashboard and a post-race replay (debrief) mode
- Recording of every race (original video, overlay video, CSV command log)
- A simple web-based smartphone app for operating the system

### 1.3 Definitions
| Term | Meaning |
|------|---------|
| FPV | First-Person View – video from a camera mounted on the car |
| Wheel | Steering command in %: 0% = full left, 50% = straight, 100% = full right |
| Speed | Speed command in %: 0% = stop, 100% = maximum forward speed, negative = reverse (down to -50%) |
| Recovery | Backing up after the lane was lost, to find it again (FR-57) |
| Middle line | The dashed line in the middle of the track |
| Track boundaries | The two solid lines at the edges of the track |
| Drivable area | The whole area between the two track boundaries (both sides of the middle line) |
| Lane departure | Crossing a track boundary (solid line). Crossing the middle line is **not** a lane departure |
| Black track | Dark track surface with light lane markings |
| White track | Light track surface with dark lane markings |
| Colored track | Track whose surface or lines are colored (e.g. pink surface with white lines, or white surface with pink lines) |
| Lane offset | Horizontal distance between the car's position and the middle line |
| Target path | The path the controller steers toward; depends on the driving mode |
| Driving mode | Center, Racing line, or Road (see Section 3.13) |
| Racing line | Out-in-out path through a curve: enter from the outside, cut to the inside at the apex, exit to the outside |
| Apex | The point of a curve where the racing line is closest to the inside boundary |
| Track map | A model of the track's shape built by the system during the first lap |
| Overlay | Graphics drawn on top of the video (middle line, target path, commands) |
| Telemetry | Live measurements of the system: Wheel, Speed, FPS, latency, lane offset, lap data |
| Latency | Time from capturing a frame to sending the command computed from it |
| FPS | Frames processed per second |
| Lap | One full circuit of the track, from the start line back to the start line |
| Fail-safe | A safe behavior triggered when the system cannot trust its own perception |
| Debrief | Post-race replay of the video synchronized with the recorded telemetry |
| KISS | "Keep It Simple, Stupid" – usable by any student, not only CS students |

### 1.4 References
- I2SE Ex4 assignment: "The Amazing Race: Real-time Autonomous Control of RC cars"
- Project README (`../README.md`)

---

## 2. Overall Description

### 2.1 Users
| User | Description | Main needs |
|------|-------------|------------|
| Student operator | Any student (not necessarily CS) running a race | Start/stop a race and choose a track from a phone, with no setup knowledge |
| Developer | Team member tuning the pipeline | Live telemetry, debrief replay, recorded logs, benchmarks |
| Course staff | Lecturer / TA evaluating the demo | Clear on-screen overlay, lap count and timer, recorded results |

### 2.2 Operating Environment
- Processing runs on a laptop (Windows or Linux) using Python 3 and OpenCV.
- The smartphone app runs in a standard mobile browser (Chrome / Safari); no installation.
- The laptop and the smartphone are on the same local network.
- The RC car streams FPV video to the laptop and receives control commands from it.

### 2.3 Constraints
- C-1: Control must be fully autonomous; no human input while the car is driving.
- C-2: Racing is done driving forward. Reverse is used only for recovery (FR-57) and in manual driving.
- C-3: The system must run on a standard student laptop (no dedicated GPU required).
- C-4: The solution must work in a live demo in class.
- C-5: The user interface must follow the KISS principle.

### 2.4 Assumptions and Dependencies
- A-1: The track has visible lane markings that contrast with the track surface. The track may be
  a black track (dark surface, light markings), a white track (light surface, dark markings),
  or a colored track (e.g. pink).
- A-3: Lighting in the class is reasonably stable during a race.
- A-4: The car is the "Tech FPV Car" used in the course; its interface is in Section 5.1.
- A-5: The track layout in the final race may differ from the practice track.

---

## 3. Functional Requirements

The numbers that are missing (FR-6 to FR-10, FR-21, AC-4) belonged to obstacles, which moved to the final project (Section 7).

### 3.1 Video Input
- **FR-1:** The system shall receive FPV video either from a recorded video file or from the car's live stream.
- **FR-2:** The system shall process every incoming frame in order, and identify each frame by its index and timestamp.

### 3.2 Lane Detection
- **FR-3:** The system shall detect the middle line and both track boundaries in every processed frame.
- **FR-4:** The system shall compute the lane offset and the curvature and direction of the upcoming curve from the detected lines.
- **FR-5:** The system shall report a detection confidence value for each frame.
- **FR-47:** The system shall detect the lane on black, white and colored tracks (including pink), using the same pipeline and without changing settings. Lines are detected by color difference from the track surface, not only by brightness.
- **FR-48:** The system shall identify the track surface color (black / white / pink / other) automatically; the operator may also set it manually in the app.

### 3.4 Control
- **FR-11:** The system shall compute a Wheel command (0–100%) and a Speed command (0–100%) for every processed frame.
- **FR-12:** The system shall issue a reverse command (Speed < 0) only during recovery (FR-57) or in manual driving, never while racing normally.
- **FR-13 (Adaptive speed):** The system shall reduce Speed before and during curves and increase Speed on straight segments, based on the curvature ahead.
- **FR-14:** The system shall send the commands to the car (or to the simulator) without any human input.

### 3.5 Fail-safe
- **FR-15:** If the lane is not detected (or confidence is below threshold) for more than 3 consecutive frames, the system shall reduce Speed to the search speed (at most 30%) and steer toward the side where the middle line was last seen ("search").
- **FR-16:** While searching, the system shall not stop the car (only the emergency stop, FR-18, stops it). Stopping and reversing (FR-57) is an optional recovery strategy, selected with a setting.
- **FR-17:** The system shall resume normal driving automatically once the lane is detected again with sufficient confidence.
- **FR-18:** The operator shall be able to trigger an emergency stop from the app at any time.

### 3.6 Overlay
- **FR-19:** The system shall draw the detected middle line on the video in yellow.
- **FR-19a:** The system shall draw the current target path on the video in a different color, and display the active driving mode.
- **FR-20:** The system shall display the current Wheel and Speed commands on the video.
- **FR-22:** The system shall display the fail-safe state on the video when it is active.

### 3.7 Lap Counting and Timing
- **FR-23:** The simulator shall count laps automatically. On the real car, lap times shall be measured from the recorded video (`src/measure_laps.py`).
- **FR-24:** The system shall measure the time of each lap and the total race time, and stop the race after a chosen driving time (`--seconds 60`, or *Seconds* in the app). Pauses do not count.
- **FR-25:** The system shall detect and record lane departures (crossing a track boundary) during a race. Crossing the middle line shall not be recorded as a lane departure.

### 3.8 Simulator
- **FR-26:** The system shall provide a simulator that produces FPV frames visually similar to the real car's video (camera angle, field of view, resolution, track colors).
- **FR-27:** The simulator shall model the car's response to Wheel and Speed commands, calibrated against the real car.
- **FR-28:** The simulator shall let the user choose between at least 3 different tracks, from a start menu that shows a preview of each track, its length, the style and whether obstacles are on.
- **FR-62:** Users shall be able to add their own tracks, either by drawing them with the mouse in a track editor or by writing a JSON file; a new track appears in the menu automatically.
- **FR-63:** Before a track is saved or used, the system shall check it (at least 4 points, length ≥ 2 m, no curve tighter than 20 cm radius, parts of the track at least 45 cm apart) and explain any problem to the user.
- **FR-64:** The project shall include a step-by-step guide for adding a track (`docs/how-to-add-a-track.md`).
- **FR-65:** The track editor shall let the user place obstacles on the track.
- **FR-29:** The simulator shall support placing static obstacles on the track.
- **FR-49:** The simulator shall provide each track in black, white and pink versions (pink surface with white lines, and white surface with pink lines).
- **FR-30:** The same control pipeline shall run unchanged on both the simulator and the real car.

### 3.9 Live Telemetry Dashboard
- **FR-31:** The system shall display live telemetry: Wheel, Speed, FPS, latency, lane offset, detection confidence, lap count and lap time.
- **FR-32:** The dashboard shall show live graphs of Wheel, Speed and lane offset over time.
- **FR-33:** The dashboard shall be available both in the simulator view and in the smartphone app.

### 3.10 Recording
- **FR-34:** For every race, the system shall save the original video.
- **FR-35:** For every race, the system shall save the overlay video.
- **FR-36:** For every race, the system shall save a CSV log with the columns `time, frame, wheel, speed`, one row per frame at the original video frame rate. Since source videos may have a variable frame rate, `time` shall be the actual timestamp of each frame, not a value derived from an assumed constant rate.
- **FR-37:** For every race, the system shall save the full telemetry log (all values listed in FR-31) for use in the debrief.

### 3.11 Debrief (Replay)
- **FR-38:** The system shall replay a recorded race, showing the overlay video synchronized with the telemetry graphs.
- **FR-39:** In replay, the user shall be able to pause, seek, and step frame by frame.
- **FR-40:** In replay, lane departures and fail-safe events shall be marked on the timeline.

### 3.12 Smartphone Web App
- **FR-41:** The app shall allow the operator to choose a track (simulator) and a driving mode, and start a race with a single tap.
- **FR-50:** The app shall show the detected track type (black / white) and allow the operator to override it.
- **FR-42:** The app shall provide a clearly visible Stop / Emergency Stop button.
- **FR-43:** The app shall show the live telemetry dashboard (FR-31).
- **FR-44:** The app shall list past races and open their debrief replay.

### 3.13 Driving Modes
- **FR-51:** The system shall support three driving modes: **Center** (follow the middle line), **Racing line** (fastest path inside the drivable area), and **Road** (stay on the right-hand side of the middle line). Center shall be the default on the real car, Racing line with the ideal car in the simulator.
- **FR-52:** In Racing line mode, the system shall drive curves out-in-out: move toward the outside of the curve before it, cut toward the inside at the apex, and return toward the outside on exit — without a lane departure.
- **FR-53:** The system shall detect an upcoming curve and its direction early enough to position the car on the outside before the curve begins, based on the curvature of the middle line in the farthest visible part of the track.
- **FR-54:** During the first lap, the system shall build a track map (sequence of straights and curves, with direction and curvature).
- **FR-55:** From the second lap on, the system shall use the track map to plan the racing line and speed ahead of each curve, while vision keeps correcting the car's actual position on the track.
- **FR-55a:** The system shall tell a full lap from a repeating part of a symmetric track (e.g. half an oval) by checking that the learned lap turns the car by about one full circle.
- **FR-55b:** Every learned track map shall be saved under the track's name and loaded automatically the next time that track is driven, so a known track is driven with its map from the first lap.
- **FR-55c:** The system shall use two sensors from the camera image: a near sensor (where the middle line is in front of the car, for steering) and a far sensor (the farthest visible point of the middle line, to detect the next curve and brake before it).
- **FR-56:** If the car's position does not match the track map (e.g., the track was changed or the car lost its place), the system shall discard the map and fall back to vision-only driving.

### 3.14 Benchmark
- **FR-45:** The system shall run a benchmark over a fixed set of recorded videos and simulator tracks, and report: laps completed, lap times, lane departures, mean absolute lane offset, average FPS and average latency.
- **FR-46:** Benchmark results shall be saved so that different versions of the controller can be compared.

---

### 3.15 Recovery with Reverse
- **FR-57:** After stopping because the lane was lost (FR-16), the system shall wait at Speed 0% for a short pause, then reverse at no more than 30% speed with the last forward steering angle, retracing its path back toward the track, for at most 1.5 seconds.
- **FR-58:** During recovery, as soon as the lane is detected with sufficient confidence, the system shall switch back to driving forward.
- **FR-59:** If the lane is not found by the end of the reverse period, the system shall stop and wait until the lane is detected again.
- **FR-60:** Reverse shall be possible in manual driving (simulator and app), limited to -50% speed.
- **FR-61:** Recovery with reverse shall be configurable (on / off) without code changes.

### 3.16 Violation Alerts (Simulator)
- **FR-66:** The simulator shall detect these violations: lane departure (crossing a solid boundary), off track (leaving the track completely), collision (hitting an obstacle or another car), and wrong way (driving forward against the track direction for more than 0.5 s; backing up during recovery is not a violation).
- **FR-67:** When a violation starts, the simulator shall alert immediately: a flashing red frame and the violation name on screen for 1.5 s, and optionally a sound.
- **FR-68:** Each violation shall be counted once when it starts, logged with its time, frame and details, and written to `violations.csv` and to the `violation` column of `telemetry.csv` when the race is recorded.
- **FR-69:** The dashboard shall show the number of violations of each type during the race, highlighting the ones happening right now, and the race summary shall list them all.

### 3.17 Simulator / Real Car Switch
- **FR-70:** The operator shall choose the vehicle – Simulator or Real car – with one option (`--vehicle sim|real`) or one control in the app; the detection, control, overlay, recording and telemetry code shall be the same for both.
- **FR-71:** Each vehicle shall have its own default profile (speed limits, give-up time, delay compensation) in a configuration file; the real car's profile shall use safe defaults.
- **FR-72:** Before driving the real car, the system shall run a preflight checklist (video arriving, video frame rate, camera delay measured) and refuse to start if a critical check fails.
- **FR-73:** The real car shall start paused and move only after an explicit Start by the operator; the vehicle cannot be switched during a race.
- **FR-74:** The current vehicle shall always be visible on screen, and every recording shall store it (`mode` in `telemetry.csv`, `summary.json` and `race.json`).

- **FR-75:** The driving view shall use an aviation-style HUD: fixed positions for every FR-31 value, green / amber / red by severity, a master warning / caution annunciator, and the lower middle of the picture kept clear. Drawing it shall take less than 3 ms per frame; the classic text panel shall remain available as an option.

- **FR-76:** The app shall open only with a session key shown on the laptop (link / QR code), so other devices on the same network cannot drive the car.
- **FR-77:** Recorded races may optionally be copied to a cloud database (Firebase Firestore): race information, summary, events and reduced telemetry. The local `results/` folder remains the source of truth, and the system shall work fully without the cloud.
- **FR-78:** On the real car, the app that pressed DRIVE is the operator's dead-man: if it stops communicating for more than 0.35 s, or its connection closes, the car shall pause, so it stops within 0.5 s of losing the phone. Other open pages do not keep the car driving.

### 3.18 Driving the Real Car (Final Version)
- **FR-79 (Steering by certainty):** The system shall steer by how much of the line it sees: three dashes or more are followed at once, two and one dash with a limited steering rate, and only a solid line ahead turns the car to its open side.
- **FR-80 (Choice of side):** The side of a turn shall be a vote of the last 4 frames. For 1 s after three dashes or more showed a curve, one or two dashes shall not turn the car to the other side.
- **FR-81 (Meters and delay):** On the real car the system shall compute the place of the lines on the floor in meters, and correct it by the distance the car drove since the picture was taken.
- **FR-82 (Solid line ahead):** The system shall slow down before a solid line, by its distance and the car's speed.
- **FR-83 (Stuttering video):** While frames arrive more than 0.12 s apart, the system shall drive at the corner speed at most.
- **FR-84 (Measured speed):** The system shall measure the car's speed from the motion of the floor in the picture, because the car has no speed sensor.
- **FR-85 (Standing still):** If the car stands still in a hard turn, the system shall add throttle step by step, up to a fixed limit, until it moves.

## 4. Non-Functional Requirements

### 4.1 Performance
- **NFR-1:** The pipeline shall process at least 30 frames per second at 640×480 resolution on a standard student laptop.
- **NFR-2:** End-to-end latency (frame capture → command sent) shall be at most 250 ms on the real car. (The first target, 100 ms, cannot be reached: the car's camera and WiFi alone take 188 ms. Our own processing shall take at most 33 ms per frame.)
- **NFR-2a:** On the real car, video shall be read without buffering (only the newest frame is used), and a new command shall be sent to the car immediately, not only at the next heartbeat. The live view shall show the video frame rate and the longest gap between frames.
- **NFR-4:** Telemetry shown in the app shall refresh at least 10 times per second.
- **NFR-5:** Recording (FR-34–FR-37) shall not reduce the processing rate below NFR-1.

### 4.2 Usability
- **NFR-6:** A student with no CS background shall be able to start a race from the app within 1 minute, using only the on-screen instructions.
- **NFR-7:** Starting a race shall require no more than 3 taps in the app.
- **NFR-8:** The project shall be installable and runnable by following the README, with a single command to start the system.

### 4.3 Reliability
- **NFR-9:** The fail-safe (FR-15–FR-18) shall activate in 100% of test cases where the lane is hidden or lost.
- **NFR-10:** The system shall complete at least 9 out of 10 test runs on the practice track without a lane departure.
- **NFR-11:** A crash in the app or the dashboard shall not stop the control loop; a crash in the control loop shall stop the car.

### 4.4 Maintainability
- **NFR-12:** Vision, control, simulator, telemetry and app shall be separate modules with defined interfaces, so that each can be replaced independently (e.g., replacing the lane detector in the final project).
- **NFR-13:** Control parameters (gains, speed limits, thresholds) shall be stored in a configuration file, not hard-coded.

---

## 5. External Interfaces

### 5.1 RC Car
- Reverse: many RC speed controllers require a pause at neutral (or a brake-neutral-reverse sequence) before reversing; the neutral pause in FR-57 covers this and will be verified on the real car.
- Input: FPV video stream from the car's camera.
- Output: Wheel (0–100%) and Speed (−50% to 100%; negative = reverse) commands.
- Connection: the car is a WiFi access point, address `172.16.11.1`.
- Video in: RTSP, `rtsp://172.16.11.1/live/ch00_1`, about 25 frames per second.
- Commands out: 16-byte UDP packets to port 23458, sent at every new command and repeated 20 times per second.
- Steering: byte 9. Straight is `0x70`, full left `0x01`, full right `0xCF`. The car turns less to the left.
- Throttle: byte 10. Stop is `0x80`. Byte 14 is a checksum (XOR of bytes 9-11).
- If the program stops sending drive commands, stop is sent after 0.5 s.

### 5.2 Smartphone Web App
- Served by the laptop over the local network; opened in a mobile browser by URL or QR code.
- Screens: Home (track selection + Start), Live (dashboard + Stop), Races (list of past races → Debrief).

### 5.3 Files
| File | Format | Contents |
|------|--------|----------|
| `original.mp4` | Video | Raw FPV video of the race |
| `overlay.mp4` | Video | Video with middle line, target path, commands and status |
| `commands.csv` | CSV | `time, frame, wheel, speed` – one row per frame |
| `telemetry.csv` | CSV | All telemetry values per frame (FR-31) |
| `events.csv` | CSV | Moments of the race: line lost and found, full lock, stops |
| `race.json` | JSON | The choices of the race: vehicle, mode, speeds, start time |
| `summary.json` | JSON | The race in numbers: duration, FPS, delay, how long the line was lost |
| `violations.csv` | CSV | Simulator only: every violation (FR-68) |
| `maps/<track>.json` | JSON | A learned track (FR-55b) |
| `config/profiles.json` | JSON | The settings of each vehicle (FR-71) |

In git the videos are small copies (`original_360p.mp4`, `overlay_360p.mp4`).

---

## 6. Acceptance Criteria

| ID | Criterion | Verifies |
|----|-----------|----------|
| AC-1 | The car completes at least one full lap on the given track in under 60 seconds without a lane departure | FR-11–FR-14, FR-23–FR-25 |
| AC-2 | On a real FPV video, the middle line is marked in yellow and Wheel/Speed are shown on every frame | FR-3, FR-19, FR-20 |
| AC-3 | The same controller completes a lap in the simulator on all available tracks | FR-26–FR-30 |
| AC-5 | Hiding the camera view triggers slow-down and a search toward the last seen line, without stopping | FR-15–FR-17 |
| AC-6 | Each race produces the original video, overlay video and a CSV at the original frame rate | FR-34–FR-36 |
| AC-7 | Measured FPS and latency meet NFR-1 and NFR-2 | NFR-1, NFR-2 |
| AC-8 | A non-CS student starts a race from the phone without help | NFR-6, NFR-7 |
| AC-9 | A recorded race can be replayed with synchronized telemetry | FR-38–FR-40 |
| AC-10 | The same controller completes a full lap on black, white and pink tracks, without changing its configuration | FR-47–FR-49 |
| AC-11 | In Racing line mode, the average lap time is shorter than in Center mode on the same track, with no lane departures | FR-51, FR-52 |
| AC-12 | From the second lap on, using the track map yields a shorter lap time than vision-only driving | FR-54, FR-55 |
| AC-13 | When the track is changed between laps, the system detects the mismatch and continues with vision-only driving | FR-56 |
| AC-14 | A car pointed off the track stops, reverses, finds the lane and continues driving forward | FR-57, FR-58 |

---

## 7. Open Points at Submission

Everything else in this document is implemented. These points are not finished, and are not needed for the minimum
of the assignment:

| Item | State |
|------|-------|
| AC-8, NFR-6 (a non-CS student starts a race) | Tried on 2026-12-27 with a student who does not study computer science: it worked in 9 of 10 attempts (reported by the team). The time to start was not measured |
| AC-11, AC-12 (racing line and track map are faster) | Implemented and safe, but not faster in our measurements |
| AC-13 (track changed between laps) | No test |
| AC-14, FR-57 (reverse and find the lane) | Tested without the car only; off by default |
| NFR-10 (9 of 10 runs without a lane departure) | Not reached on the real car |
| FR-6 to FR-10, FR-21, NFR-3, AC-4 (obstacles) | Moved to the final project |

---

## 8. Traceability: From Requirement to Code and Test

| Requirements | Code | Tests |
|---|---|---|
| FR-1, FR-2 video | `src/car_link.py`, `src/vehicle.py`, `src/process_video.py` | `test_car_link.py`, `test_vehicle.py` |
| FR-3 to FR-5, FR-47, FR-48 lane detection | `src/lane_detector.py` | `test_vision.py`, `test_real_mat.py`, `test_metric_lines.py` |
| FR-11 to FR-14 control | `src/controller.py`, `src/ground.py` | `test_vision.py`, `test_turns.py` |
| FR-15 to FR-18 fail-safe | `src/controller.py`, `web/server.py` | `test_vision.py`, `test_turns.py`, `test_web.py` |
| FR-19 to FR-22 overlay, FR-75 HUD | `src/overlay.py`, `src/hud.py` | `test_hud.py` |
| FR-23 to FR-25 laps | `sim/simulator.py`, `src/measure_laps.py` | `test_simulator.py`, `test_measure_laps.py` |
| FR-26 to FR-30, FR-49 simulator | `sim/` | `test_simulator.py`, `test_real_simulator.py` |
| FR-31 to FR-33 telemetry | `src/race.py`, `web/static/app.js` | `test_vehicle.py`, `test_web.py` |
| FR-34 to FR-37 recording | `src/recorder.py` | `test_recorder_thread.py` |
| FR-38 to FR-44, FR-50, FR-76 to FR-78 app and debrief | `web/` | `test_web.py` |
| FR-45, FR-46 benchmark | `src/benchmark.py`, `src/benchmark_video.py` | `test_training.py` |
| FR-51 to FR-56 driving modes and track map | `src/controller.py`, `src/track_memory.py` | `test_track_memory.py`, `test_map_speed.py` |
| FR-57 to FR-61 reverse | `src/controller.py` | `test_vision.py` |
| FR-62 to FR-65 own tracks | `sim/track_editor.py`, `sim/track.py` | `test_tracks.py` |
| FR-66 to FR-69 violations | `sim/violations.py` | `test_violations.py` |
| FR-70 to FR-74 simulator or real car | `src/drive.py`, `src/vehicle.py` | `test_vehicle.py` |
| FR-79, FR-80, FR-82 steering by tiers | `src/tiers.py`, `src/controller.py` | `test_tiers.py` |
| FR-81 meters and delay | `src/ground.py` | `test_metric_lines.py`, `test_speed_meter.py` |
| FR-83 stuttering video | `src/controller.py` | `test_slow_video.py` |
| FR-84 measured speed | `src/speed_meter.py` | `test_speed_meter.py` |
| FR-85 standing still | `src/controller.py` | `test_stall_guard.py` |

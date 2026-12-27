# Final run and recorded demo – 27 December 2026, 18:20

**4 laps of the class mat in 40.7 seconds**, driven by the car itself.

[![Final run, the last of the 4 laps](last_lap.gif)](https://maayancohen-coder.github.io/amazing-race-rc-ex4/final.html)

**[▶ Watch the video](https://maayancohen-coder.github.io/amazing-race-rc-ex4/final.html)** (plays in the browser; the file is `split_screen.mp4`) – left: the track from above, right: the car's camera with the HUD, at the same moment.

| Lap | Time |
|---|---|
| 1 | 10.0 s |
| 2 | 9.8 s |
| 3 | 10.2 s |
| 4 | 10.6 s |

| | |
|---|---|
| Date and time | 2026-12-27, 18:20:33 |
| Code | `f1c6b08` (merged to `main` in #70) |
| Speed setting (top / corner) | 40 / 30 % |
| Track | the class mat, 70 x 100 cm |

How it was measured: the car was followed in a phone video taken from above; the time starts when the car starts to
move, and a lap ends when it passes its starting place again.

About the video: the view from above was straightened and stabilized (the phone was held by hand). The mat is one still
picture made from the phone video; the car comes from every single frame. The video ends after the 4 laps; in the
fifth lap, not counted, the car left the track while the WiFi video was arriving in bursts. The data files hold the
whole recording (47 s).

Files: `original_360p.mp4` and `overlay_360p.mp4` (the whole recording; the room is blurred), `commands.csv` (`time, frame, wheel, speed`), `telemetry.csv`, `events.csv`, `race.json`, `summary.json`.

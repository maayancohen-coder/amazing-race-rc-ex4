# Camera Latency (Issue #10)

The car drives on what the camera saw some time ago. At 0.5 m/s, 200 ms of delay means the car
is already 10 cm further than the picture shows - in a tight curve of the mat that is the
difference between following the line and leaving the mat.

## How we measure it

```powershell
python -m src.measure_latency --compare
```

"Glass to glass": the laptop screen flashes black / white at random moments; the car's camera
looks at the screen. The program knows when it changed the screen and sees when the change
arrives in the car's video. Median of 20 flashes. The number includes camera + video encoder +
WiFi + decoder, and about one screen refresh of the laptop (~10 ms).
Result: `results/latency.json` (read by `drive_real`).

The time from a received frame to the command sent is measured in every drive
(`frame_age_ms` in `telemetry.csv`).

## Results (14.12.2026, Tech FPV Car, stream `ch00_1`, 1280x720, ~26 FPS)

| Setting | Glass to glass (median) | min - max |
|---|---|---|
| **Before:** UDP, decoder threads = all cores (OpenCV default, 12) | **629 ms** | 576 - 744 ms |
| **After:** UDP, decoder threads = 1 | **188 ms** | 155 - 241 ms |
| TCP, decoder threads = 1 | no result (stream did not deliver usable frames) | |
| Other stream `ch00_0` | could not be opened | |

Program part (from the drives' telemetry): processing ~5 ms per frame, frame age at the moment
the command is sent ~5-8 ms (95 %: ~20 ms). WiFi stalls: the longest gap between two frames
was 200-550 ms a few times per drive.

**Why the big difference:** with several threads, FFmpeg decodes several frames in parallel
("frame threading") and gives each frame out only after the next ones arrived - up to
(threads - 1) frames late. 11 frames x 40 ms = 440 ms, exactly the difference we measured.
One thread decodes a 1280x720 frame in a few ms, so it adds no delay.

## What was done

- **Reduce:**
  - one decoder thread (`decoder_threads = 1`, `--decoder-threads`): **629 -> 188 ms**
  - RTSP/FFmpeg low-delay options: UDP, no input buffering, no reordering, fast start
  - a reader thread keeps only the newest frame; the program is woken the moment it arrives
    (no polling), and a new command is sent at once, not at the next heartbeat
  - GStreamer: not available in the pip OpenCV build (`cv2.getBuildInformation()`: GStreamer NO)
- **Compensate** (`ControllerConfig.latency`): the controller predicts where the line is *now*
  (continues its recent movement for the delay) and brakes earlier by the distance the car
  drives during the delay. `drive_real` uses the measured delay + the program's own delay.
- **Show and log:** the drive window shows `delay = camera + program` on every frame;
  `telemetry.csv` has `delay_ms` and `frame_age_ms`.
- **Simulator:** `python -m src.drive_sim --latency 188` and `python -m src.benchmark --latency 188`
  give the simulated camera the same delay, to test the driver with it.

## Still open

- The target was below 150 ms; we are at 188 ms. Next: a lower resolution / bitrate stream
  (the camera sends 1280x720; the driver needs much less), if the camera supports it.
- The compensation is not yet confirmed in the simulator; until it is, drive with
  `--latency 0` (no compensation; the delay reduction is active anyway).

# Real Car Setup – "Tech FPV Car"

## 1. Connect

1. **Turn the car on** (switch under the car) and wait ~30 seconds for the camera module on the roof to start.
2. **Connect the laptop to the car's WiFi.** Open the WiFi list and look for a new network – usually a name
   with `FPV`, `CAR` or `WIFI` in it. No password, or the one printed on the box.
   The laptop will have **no internet** while connected to the car – that is expected.
3. **Check the car's address.** In a terminal:
   ```powershell
   ipconfig
   ```
   Under the WiFi adapter, look at **Default Gateway**. That is the car's IP.
   The code expects `172.16.11.1`. If yours is different, pass it with `--ip <address>` and
   `--rtsp rtsp://<address>/live/ch00_1`.
4. **Check the video without Python (optional):** in VLC, *Media → Open Network Stream* →
   `rtsp://172.16.11.1/live/ch00_1`. If you see video, the network is fine.

## 2. First drive – manual, wheels off the ground

Put the car on something so the wheels do not touch the table.

```powershell
python -m src.drive_manual
```

Click the video window, then:

| Key | Action |
|---|---|
| ↑ / ↓ | Speed ±5 % (below 0 = reverse) |
| ← / → | Wheel ∓5 % |
| C | Center the wheel |
| SPACE | Stop |
| Q | Quit (stops the car first) |

**Check and fix:**

| What you see | Fix |
|---|---|
| ↑ makes the wheels spin backward | add `--throttle-invert` |
| → (Wheel > 50) turns the wheels left | add `--steer-invert` |
| Wheels do not move at small speeds | raise `throttle_deadband` in `src/car_link.py` |
| At Wheel 50 the car does not drive straight | change `steer_center` in `src/car_link.py` (trim) |

The window shows the exact bytes sent (`steer 0x80  throttle 0x80`) – write down the values you find
(Issue #6: calibrate steering).

**Steering range, each side separately** (wheels off the ground):

1. `python -m src.drive_manual --steer-range 0x7F` (each ← / → step = ~13 in the byte)
2. Press ← step by step. Write down the `steer` byte at which the wheels **stop turning further**.
   Same with →.
3. Full lock left = 0x80 − that byte, right = that byte − 0x80. Pass them to every program, e.g.
   `--steer-left 0x30 --steer-right 0x40`. Then the whole Wheel range is used, without a "dead" part
   at the end where the wheel does not move (that makes the car swing from side to side).

On our car (14.12): 0x7F turns no further than the default 0x40, and the wheels turn **less to
the left** than to the right – left curves need a lower speed.

## 3. Autonomous

```powershell
python -m src.drive_real --record
```

The car starts **paused**. Put it on the track, click the window and press **ENTER** to start.
**SPACE** stops it immediately. **↑ / ↓** make it faster / slower while driving: top speed ±5 %,
corner speed in proportion. Defaults on the real car: top 40 %, corners 30 % (`--top-speed`,
`--corner-speed`). At 55–70 % the car ran off the mat in the first curve: raise step by step.
The final run (4 laps in 40.7 s) was at the default speed. A weak battery makes the car much slower: charge it. `--seconds 60` ends the race after
60 seconds of driving. With `--record`, the race is saved in `results/real_<date_time>/` (original video, overlay video,
`commands.csv`, `telemetry.csv`).

The first lap learns the track; the map is saved in `maps/real_track.json` (`--map NAME` for
another track, `--relearn` to learn it again).

**Leaving the mat.** In the first seconds the program learns the color of the mat. If the surface in
front of the car turns into another color (the floor), the car is **off the track**: lines on the floor
(tile seams, cables) are ignored, and the car turns slowly toward where it last saw the middle line.
If it does not find the mat within 4 seconds it **stops** (`LANE LOST - STOPPED`). Put it back on the
mat and press **ENTER**. Change the time with `--give-up SECONDS` (`--give-up 0` = never stop).

### Video delay

Measure it once per car (and after changing video settings):
`python -m src.measure_latency --compare` - see [latency.md](latency.md). Measured: 188 ms
(was 629 ms before using one decoder thread).

Every frame the car drives on is as fresh as possible:
- the video is read with no buffering (FFmpeg low-delay options; UDP, falling back to TCP),
  in its own thread that keeps only the newest frame;
- a new Wheel / Speed command is sent **at once**, not at the next heartbeat (saves up to 50 ms).

The window shows `video .. FPS   longest gap .. ms   skipped ..`. Expected: ~25 FPS, gap under
~80 ms. A larger gap means WiFi trouble (move closer, avoid other networks on the same channel);
many skipped frames mean the laptop is too slow - close other programs, or run without `--record`.

## Safety

- The car moves only after ENTER (autonomous) or ↑ (manual).
- Commands are re-sent 20 times per second. If the program freezes, the link stops sending drive
  commands and sends stop instead (after 0.5 s). If the program closes, the car is stopped first.
- Start with a low speed limit (`--max-speed 25`) and raise it step by step.
- Off the mat for more than 4 seconds: the car stops by itself (see *Leaving the mat*).
- The recording files are closed even if the program stops with an error or Ctrl+C.

## Where the protocol comes from

The IP, port, video URL and the 16-byte command packet are taken from the course's starting point,
[naomital/my-car-control](https://github.com/naomital/my-car-control), built for the same car.
All values are in `CarLinkConfig` in `src/car_link.py`.

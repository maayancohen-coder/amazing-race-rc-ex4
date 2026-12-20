"""The race process started by the web app (Issue #17).

The control loop runs in its OWN process, so a crash or a freeze of the web server never stops the
loop, and a crash of the loop never leaves the car driving (NFR-11):
  - the web server only sends commands (arm, pause, faster, slower, reset, stop) and receives frames;
  - a browser that closes or freezes does not stop the loop; but on the REAL CAR it is the operator's
    dead-man: if no phone/browser has pinged for DEADMAN_S seconds, the car is paused (safety first);
  - if the web server itself is gone, the vehicle is stopped and the recording is saved;
  - the car also stops by itself if this process dies: CarLink's heartbeat stops (src/car_link.py).
"""

import queue
import time
import traceback

import cv2

DEADMAN_S = 0.6          # real car: pause when the operator's browser is silent this long
JPEG_QUALITY = 70
STREAM_FPS = 20.0        # frames sent to the browser per second (telemetry goes with every frame sent)


def _send(q, item, block=False):
    try:
        q.put(item, block=block, timeout=1.0 if block else None)
    except queue.Full:
        pass


def run_worker(argv, commands, events, frames, last_ping):
    """Entry point of the race process.

    argv        command-line options for src.drive (e.g. ["--vehicle", "sim", "--track", "oval"])
    commands    multiprocessing Connection: receives "arm", "pause", "faster", "slower", "reset", "stop"
    events      multiprocessing Queue: preflight / started / finished / error (never dropped)
    frames      multiprocessing Queue (small): (telemetry dict, jpeg bytes) - old ones are dropped
    last_ping   multiprocessing Value('d'): time.time() of the last ping from a browser
    """
    import multiprocessing
    from src.drive import build_race, build_vehicle, parse_args
    from src.vehicle import PreflightError

    race = None
    try:
        args = parse_args(argv)
        vehicle = build_vehicle(args)
    except SystemExit:
        _send(events, {"type": "error", "message": f"bad options: {' '.join(argv)}"}, block=True)
        return
    except Exception as error:          # e.g. ConnectionError: not on the car's WiFi
        _send(events, {"type": "error", "message": f"cannot start the {argv[1] if len(argv) > 1 else ''} "
                                                   f"vehicle: {error}"}, block=True)
        return

    with vehicle:
        try:
            checks = vehicle.check_ready()
        except PreflightError as error:
            _send(events, {"type": "preflight", "ok": False, "checks": [vars(c) for c in error.checks]}, block=True)
            return
        _send(events, {"type": "preflight", "ok": True, "checks": [vars(c) for c in checks]}, block=True)

        race = build_race(args, vehicle)
        _send(events, {"type": "started", "mode": race.mode, "armed": race.armed}, block=True)
        parent = multiprocessing.parent_process()
        dt = 1.0 / vehicle.nominal_fps
        last_sent, reason = 0.0, "finished"
        try:
            while not race.finished:
                loop_start = time.perf_counter()
                # ---- operator commands
                while commands.poll():
                    cmd = commands.recv()
                    if cmd == "stop":
                        reason = "stopped by the operator"
                        raise StopIteration
                    if cmd == "arm":
                        if race.mode == "real" and time.time() - last_ping.value > DEADMAN_S:
                            _send(events, {"type": "warning", "message": "no live connection - not starting"})
                        else:
                            race.arm()
                    elif cmd == "pause":
                        race.pause()
                    elif cmd in ("faster", "slower"):
                        race.change_speed(5 if cmd == "faster" else -5)
                    elif cmd == "reset" and race.mode == "sim":
                        race.reset()
                # ---- safety
                if parent is not None and not parent.is_alive():
                    # nobody can see or stop this race any more: stop the car and save the recording
                    reason = "web server gone - race stopped and saved"
                    raise StopIteration
                if race.mode == "real" and race.armed and time.time() - last_ping.value > DEADMAN_S:
                    race.pause()
                    _send(events, {"type": "warning", "message": "connection to the phone lost - car paused"})

                snapshot = race.step()
                if snapshot is None:
                    _send(events, {"type": "warning", "message": "no video for 2 s - car stopped"})
                    continue
                now = time.perf_counter()
                if now - last_sent >= 1.0 / STREAM_FPS:
                    last_sent = now
                    ok, jpeg = cv2.imencode(".jpg", snapshot.overlay, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    telemetry = {k: (round(v, 4) if isinstance(v, float) else v)
                                 for k, v in snapshot.telemetry.items()}
                    _send(frames, (telemetry, jpeg.tobytes() if ok else b""))
                if race.mode == "sim":           # the simulator runs in real time
                    time.sleep(max(0.0, dt - (time.perf_counter() - loop_start)))
        except StopIteration:
            pass
        except Exception as error:
            reason = f"error: {error}"
            traceback.print_exc()
        finally:
            out = race.recorder.dir if race.recorder is not None else None
            race.close()
            _send(events, {"type": "finished", "reason": reason, "dir": str(out) if out else None,
                           "summary": vehicle.summary_lines()}, block=True)

"""Autonomous driving - one program for the simulator and the real car (Issue #18).

    python -m src.drive --vehicle sim                            # choose a track from the menu
    python -m src.drive --vehicle sim --track class_mat          # the real class mat, like the real car
    python -m src.drive --vehicle sim --track oval --car ideal   # the simple car: no delay, exact steering
    python -m src.drive --vehicle sim --track wavy --style black --laps 3 --record
    python -m src.drive --vehicle sim --track chicane --headless --laps 2
    python -m src.drive --vehicle real                           # starts PAUSED - press ENTER to drive
    python -m src.drive --vehicle real --record --top-speed 50 --corner-speed 32

The detector, the controller, the overlay and the recording are the same for both vehicles; only the
vehicle changes (src/vehicle.py). Defaults per vehicle are in config/profiles.json; options override them.
(--mode stays the DRIVING mode: racing / center / road.)

REAL mode safety: a preflight checklist runs first (video arriving, video rate, delay measured) and the
car does not move until you press ENTER. The mode is always shown on screen: [SIM] or [REAL].

Keys (click the video window first):
    ENTER        start / continue driving
    SPACE        pause = emergency stop (ENTER to continue)
    Up / Down    faster / slower: top speed +-5 %, corner speed in proportion
    R            back to the start (simulator)
    Q / ESC      quit (the car is stopped first)

The old commands still work: python -m src.drive_sim ... = --vehicle sim, python -m src.drive_real ... = --vehicle real.
"""

import argparse
import sys


def parse_settings(items):
    """--set NAME=VALUE ... -> {name: value} (true/false, numbers, else text)."""
    out = {}
    for item in items or []:
        name, _, value = item.partition("=")
        low = value.strip().lower()
        if low in ("true", "false"):
            out[name.strip()] = low == "true"
        else:
            try:
                out[name.strip()] = int(value) if value.strip().lstrip("-").isdigit() else float(value)
            except ValueError:
                out[name.strip()] = value
    return out

import cv2
import numpy as np

from sim.track import STYLES, Track
from sim.ui_keys import ENTER, ESC, is_arrow, is_key
from src.drive_manual import add_link_args, link_config
from src.lane_detector import DetectorConfig
from src.driving_options import add_driving_args, controller_config, make_memory
from src.race import Race, load_profile
from src.vehicle import MODES, PreflightError, RealCarVehicle, RealOptions, SimOptions, SimVehicle

SIM_ONLY = ("car", "no_rescue", "track", "style", "obstacles", "laps", "fps", "headless", "sound", "seed")


def driving_profile(mode: str, car: str = "real") -> dict:
    """The defaults of one mode. The simulated REAL car is driven with the real car's own settings, so that
    whatever is tuned in the simulator is exactly what the real car gets."""
    profile = load_profile(mode)
    if mode == "sim" and car == "real":
        return {**load_profile("real"), "results_prefix": profile["results_prefix"]}
    return profile


def make_parser(mode: str, car: str = "real") -> argparse.ArgumentParser:
    """The options for one mode, with that mode's defaults from config/profiles.json."""
    profile = driving_profile(mode, car)
    parser = argparse.ArgumentParser(description="Autonomous driving: simulator or real car")
    parser.add_argument("--vehicle", choices=MODES, default=mode,
                        help="sim = simulator (default), real = the real car over WiFi")
    parser.add_argument("--record", action="store_true", help="save the race in results/")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="controller setting for this run, e.g. --set wall_guard=0 --set map_speed=true (A/B tests)")
    parser.add_argument("--latency", type=float, default=None,
                        help="video delay [ms]. sim: simulated camera delay (default: 188 for the real-like car, 0 for ideal); "
                             "real: override the measured delay (default results/latency.json)")
    parser.add_argument("--seconds", type=float, default=None,
                        help="end the race after this much driving time, e.g. 60 (default: no limit; "
                             "on the real car the clock starts when you press ENTER and pauses do not count)")
    comp = parser.add_mutually_exclusive_group()
    comp.add_argument("--compensate", dest="compensate", action="store_true", default=None,
                      help="compensate for the video delay (default: off on the real car and its simulation, on for the ideal car)")
    comp.add_argument("--no-compensation", dest="compensate", action="store_false",
                      help="do not compensate for the video delay")
    parser.add_argument("--hud", default="aviation", choices=["aviation", "classic"],
                        help="aviation = cockpit-style HUD (default), classic = the text panel (debugging)")
    add_driving_args(parser, top_speed=profile["top_speed"], corner_speed=profile["corner_speed"],
                     give_up=profile["give_up"], mode=profile.get("mode"))

    sim = parser.add_argument_group("simulator only")
    sim.add_argument("--car", choices=["real", "ideal"], default=None,
                     help="real (default) = moves and sees like the real car, driven with the real car's settings; "
                          "ideal = the simple car: no delay, exact steering")
    sim.add_argument("--no-rescue", action="store_true", default=None,
                     help="real-like car: do not put it back on the road after it left it")
    sim.add_argument("--track", choices=Track.available(), help="track name; without it a menu opens")
    sim.add_argument("--style", default=None, choices=sorted(STYLES), help="track colors (default: the colors of the track, or white)")
    sim.add_argument("--obstacles", action="store_true", default=None)
    sim.add_argument("--laps", type=int, default=None, help="stop after this many laps (0 = never)")
    sim.add_argument("--fps", type=float, default=None, help="simulation frame rate (default 30)")
    sim.add_argument("--seed", type=int, default=None, help="camera-noise seed: the same seed replays the same run")
    sim.add_argument("--headless", action="store_true", default=None, help="no window (needs --track)")
    sim.add_argument("--sound", action="store_true", default=None, help="beep when a violation happens")

    real = parser.add_argument_group("real car only")
    add_link_args(real, record=False, max_speed=profile["max_speed"])
    real.add_argument("--speed-scale", type=float, default=None,
                      help="car speed at Speed 100%% [m/s] (turns the delay into a distance)")
    return parser


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--vehicle", choices=MODES, default="sim")
    first.add_argument("--car", choices=["real", "ideal"], default="real")
    known, _ = first.parse_known_args(argv)
    parser = make_parser(known.vehicle, known.car)
    args = parser.parse_args(argv)
    if args.vehicle == "real":
        wrong = [f"--{name}" for name in SIM_ONLY if getattr(args, name) not in (None, False)]
        if wrong:
            parser.error(f"{', '.join(wrong)}: simulator only (you chose --vehicle real)")
    if args.seconds is not None and args.seconds < 0:
        parser.error("--seconds must be 0 or more")
    profile = driving_profile(args.vehicle, known.car)
    args.controller = {**profile.get("controller", {}), **parse_settings(args.set)}
    if args.compensate is None:
        args.compensate = bool(profile.get("compensate", args.vehicle == "sim" and known.car == "ideal"))
    args.detector = profile.get("detector", {})
    args.results_prefix = profile["results_prefix"]
    if args.vehicle == "sim":
        args.car, args.no_rescue = known.car, bool(args.no_rescue)
        if args.style is None:
            args.style = (Track.load(args.track).best_style if args.track else "class_mat") or "white"
        args.obstacles = bool(args.obstacles)
        args.laps, args.seconds, args.fps = args.laps or 0, args.seconds or 0.0, args.fps or 30.0
        args.headless, args.sound = bool(args.headless), bool(args.sound)
        if args.headless and args.track is None:
            parser.error("--headless needs --track")
    return args


def build_vehicle(args):
    """The vehicle for args.vehicle. The real car connects here (raises ConnectionError without it)."""
    if args.vehicle == "sim":
        return SimVehicle(SimOptions(track=args.track, style=args.style, obstacles=args.obstacles, fps=args.fps,
                                     latency_ms=args.latency or 0.0, compensate=args.compensate,
                                     laps=args.laps, seconds=args.seconds, sound=args.sound,
                                     seed=args.seed, car=args.car, rescue=not args.no_rescue))
    return RealCarVehicle(RealOptions(link=link_config(args), latency_ms=args.latency, compensate=args.compensate,
                                      speed_scale=args.speed_scale))


def build_race(args, vehicle) -> Race:
    default_map = args.track if args.vehicle == "sim" else "real_track"
    race = Race(vehicle, controller_config(args), memory=make_memory(args, default_name=default_map),
                max_speed=args.max_speed, record=args.record, results_prefix=_prefix(args), hud=args.hud,
                detector_cfg=DetectorConfig(**getattr(args, "detector", {})))
    if args.vehicle == "real" and args.seconds:
        race.time_limit = args.seconds
    if args.vehicle == "real" and args.speed_scale:
        race.controller.cfg.speed_scale = args.speed_scale
    return race


def _prefix(args):
    return f"{args.results_prefix}_{args.track}_{args.style}" if args.vehicle == "sim" else args.results_prefix


def run_window(race: Race, headless: bool = False):
    """Drive until the race ends or the operator quits. Returns normally; the caller closes the race."""
    title = f"Amazing Race - {'SIMULATOR' if race.mode == 'sim' else 'REAL CAR'} (click here for the keys)"
    while not race.finished:
        snapshot = race.step()
        if snapshot is None:
            print("No video for 2 seconds - the car is stopped and paused. Check the WiFi, then press ENTER to drive.")
            continue
        if headless:
            continue
        view = snapshot.overlay
        panel = race.vehicle.side_panel(race.fps, view.shape[0])
        if panel is not None:
            view = np.hstack([view, panel])
        cv2.imshow(title, view)
        # the simulator runs in real time; the real car is paced by its camera
        wait = max(1, int(1000 * race.vehicle.frame_seconds - snapshot.telemetry["process_ms"])) if race.mode == "sim" else 1
        key = cv2.waitKeyEx(wait)
        if key == ESC or is_key(key, "q"):
            break
        if key in ENTER:
            race.arm()
        elif key == ord(" "):
            if race.armed:
                race.pause()
            elif race.mode == "sim":
                race.arm()           # in the simulator SPACE toggles, like before
        elif is_arrow(key, "up") or is_arrow(key, "down"):
            race.change_speed(5 if is_arrow(key, "up") else -5)
            cfg = race.controller.cfg
            print(f"Speed: top {cfg.max_speed:.0f}%  corner {cfg.corner_speed:.0f}%")
        elif is_key(key, "r") and race.mode == "sim":
            race.reset()
    if not headless:
        cv2.destroyAllWindows()


def main(argv=None):
    args = parse_args(argv)
    if args.vehicle == "sim" and args.track is None:
        from sim.menu import choose_track
        choice = choose_track(args.style, args.obstacles)
        if choice is None:
            return
        args.track, args.style, args.obstacles = choice

    print(f"Mode: {args.vehicle.upper()}")
    if args.vehicle == "real":
        print(f"Connecting to the car: video {args.rtsp}, commands {args.ip}:{args.port} ...")
    try:
        vehicle = build_vehicle(args)
    except ConnectionError as error:
        print(f"Cannot connect to the car: {error}\nIs the laptop connected to the car's WiFi?")
        return 1
    with vehicle:
        try:
            checks = vehicle.check_ready()
        except PreflightError as error:
            for check in error.checks:
                print("  ", check)
            print("Not ready - the car will not be driven.")
            return 1
        print("Preflight:")
        for check in checks:
            print("  ", check)
        race = build_race(args, vehicle)
        if not race.armed:
            print("The car is PAUSED. Click the video window and press ENTER to start, SPACE to stop.")
        try:
            run_window(race, headless=args.vehicle == "sim" and args.headless)
        finally:
            race.close()     # always: stop the car and close the files (otherwise the videos cannot be played)
        for line in vehicle.summary_lines():
            print(line)
    print("Stopped. Bye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

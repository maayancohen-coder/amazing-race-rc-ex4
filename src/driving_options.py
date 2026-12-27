"""Command-line options shared by drive_sim and drive_real: driving mode, speeds, track memory."""

from src.controller import ControllerConfig
from src.track_memory import TrackMemory


def add_driving_args(parser, top_speed: float = None, corner_speed: float = None, give_up: float = None,
                     mode: str = None):
    """top_speed / corner_speed / give_up: defaults for this program (the real car needs other ones
    than the simulator)."""
    defaults = ControllerConfig()
    parser.add_argument("--give-up", type=float, default=give_up if give_up is not None else defaults.give_up_seconds,
                        help="stop after searching for the lost line this long [s] (0 = never stop)")
    parser.add_argument("--mode", default=mode or defaults.mode, choices=["racing", "center", "road"],
                        help="racing = wide arcs through curves (default), center = on the middle line, "
                             "road = right of the middle line")
    parser.add_argument("--top-speed", type=float, default=top_speed or defaults.max_speed,
                        help="speed on straights [%%]")
    parser.add_argument("--corner-speed", type=float, default=corner_speed or defaults.corner_speed,
                        help="speed in the sharpest curve [%%]")
    parser.add_argument("--map", help="name of the track map to use / save (default: the track name)")
    parser.add_argument("--relearn", action="store_true", help="ignore a saved map and learn the track again")
    parser.add_argument("--no-memory", action="store_true", help="do not learn or use a track map")
    parser.add_argument("--lost", default=defaults.lost_strategy, choices=["search", "reverse"],
                        help="what to do when the line is lost: search (keep turning toward it) or reverse")


def controller_config(args) -> ControllerConfig:
    """The driver's settings: the vehicle's profile, changed by the command line."""
    # per-vehicle controller settings from config/profiles.json ("controller": {...}); options above win
    extra = dict(getattr(args, "controller", None) or {})
    return ControllerConfig(**{**extra, "mode": args.mode, "max_speed": args.top_speed,
                               "corner_speed": args.corner_speed, "lost_strategy": args.lost,
                               "give_up_seconds": args.give_up})


def make_memory(args, default_name: str):
    """The saved map of this track, an empty one to learn, or None with --no-memory."""
    if args.no_memory:
        return None
    name = args.map or default_name
    memory = None if args.relearn else TrackMemory.load(name)
    if memory is not None:
        print(f"Loaded track map '{name}' ({memory.lap_length:.1f} m). Finding the car's position on it...")
        return memory
    print(f"No saved map '{name}' - the track will be learned during the first lap.")
    return TrackMemory(name)


def save_if_learned(memory):
    """Save the map if the track was learned in this race."""
    if memory is not None and memory.learned_now:
        path = memory.save()
        print(f"Track learned ({memory.lap_length:.1f} m) - saved in {path}")

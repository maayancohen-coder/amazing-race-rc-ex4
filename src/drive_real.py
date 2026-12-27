"""Autonomous driving on the real car = python -m src.drive --vehicle real (Issue #18).

Kept so the old commands keep working; all the options are described in src/drive.py.

Before running: turn the car on, connect the laptop to the car's WiFi, and put the car on the track.
FIRST TIME: lift the car (wheels off the ground) and check that the wheels turn the right way.

    python -m src.drive_real                       # starts PAUSED - press ENTER to drive
    python -m src.drive_real --record              # save the race in results/real_<time>/
    python -m src.drive_real --top-speed 50 --corner-speed 32   # faster (defaults in config/profiles.json)
    python -m src.drive_real --compensate          # compensate for the measured video delay (experimental)

VIDEO DELAY: the picture is old when it arrives (camera + WiFi + decoder). Measure it once with
python -m src.measure_latency; it is saved in results/latency.json. With --compensate the controller
steers and brakes for where the car is NOW, not where the picture shows it (Issue #10). It is OFF by
default: on the mat it did not help yet (results/real_20261214_205202 without, real_20261214_205234 with).

The real car is much faster than the camera at the same Speed %: above ~40 % it ran off the mat in
curves (results/real_20261214_151804). Start with the defaults and raise with the Up arrow.
"""

import sys

from src.drive import main as drive_main


def main(argv=None):
    """The same as `python -m src.drive --vehicle real`."""
    argv = list(sys.argv[1:] if argv is None else argv)
    return drive_main(["--vehicle", "real", *argv])


if __name__ == "__main__":
    sys.exit(main())

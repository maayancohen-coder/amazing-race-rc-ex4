"""Autonomous driving in the simulator = python -m src.drive --vehicle sim (Issue #18).

Kept so the old commands keep working; all the options are described in src/drive.py.

    python -m src.drive_sim                                   # choose a track from the menu
    python -m src.drive_sim --track wavy --style black --laps 3
    python -m src.drive_sim --track chicane --headless --laps 2 --record
"""

import sys

from src.drive import main as drive_main
from src.vehicle import write_violations  # noqa: F401  (kept for old imports)


def main(argv=None):
    """The same as `python -m src.drive --vehicle sim`."""
    argv = list(sys.argv[1:] if argv is None else argv)
    return drive_main(["--vehicle", "sim", *argv])


if __name__ == "__main__":
    sys.exit(main())

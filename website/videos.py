"""The recorded videos for the public site: results/<race>/overlay_360p.mp4 -> _site/videos/<race>.mp4.

The site is open to everyone and the camera sees the people in the lab, so the part of the picture above the floor
is blurred here. A video that cannot be blurred (no ffmpeg) is left out - never published as it is.

New drives: python -m website.videos      makes the small 360p copies for git out of the full videos on the laptop
                                          (already blurred), for every race in results/ that has none.
"""

import shutil
import subprocess
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
FLOOR = 176              # rows above this one (of 360) are blurred: the floor starts just below it
BLUR = (f"scale=640:360,split[a][b];[b]crop=640:{FLOOR}:0:0,format=gbrp,scale=32:10:flags=area,"
        f"scale=640:{FLOOR}:flags=bicubic[c];"
        "[a][c]overlay=0:0")


def blur(source: Path, target: Path) -> bool:
    """A blurred 640x360 H.264 copy (plays in every browser). False if there is no ffmpeg or the video is broken."""
    if not shutil.which("ffmpeg"):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.stem + ".part.mp4")
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source), "-an", "-filter_complex", BLUR,
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(part)], capture_output=True, text=True)
    if done.returncode or not part.exists() or part.stat().st_size < 1000:
        part.unlink(missing_ok=True)
        print(f"  no video for {source.parent.name}: {(done.stderr.strip().splitlines() or ['empty'])[-1]}")
        return False
    part.replace(target)
    return True


def make_small_copies(results: Path = RESULTS) -> list:
    """Make the blurred 360p copies that are missing; returns the new files."""
    made = []
    for race in sorted(p for p in results.iterdir() if (p / "telemetry.csv").exists() and not p.name.startswith("_")):
        for kind in ("original", "overlay"):
            full, small = race / f"{kind}.mp4", race / f"{kind}_360p.mp4"
            if full.exists() and not small.exists() and blur(full, small):
                made.append(small)
                print(f"  {small}")
    return made


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is missing. Windows: winget install Gyan.FFmpeg   then open a new terminal.")
    print(f"{len(make_small_copies())} small videos made. Next: git add results, commit, push.")

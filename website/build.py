"""Build the public project site (GitHub Pages): README, SRS and docs, and every recorded race.

Races: data/*.json for website/app.js (sortable list, real-car trend, interactive debrief with zoom /
events / notes, compare 2-4 drives, notes export/import). Notes stay in the visitor's browser.

    pip install markdown
    python -m website.build           # -> _site/index.html   (open it in a browser)

The site only shows data. Driving (simulator or real car) runs on the laptop: python -m web.
Published by .github/workflows/pages.yml on every push to main.
"""

import html
import json
import re
import shutil
import sys
import time
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src import analyze_run  # noqa: E402
from web import races  # noqa: E402
from website.report import drive_report  # noqa: E402
from website.videos import blur  # noqa: E402

OUT = ROOT / "_site"
FINAL = ROOT / "results" / "final_20261227_182033"
REPO = "https://github.com/maayancohen-coder/amazing-race-rc-ex4"
DOCS = [("README.md", "overview", "Overview"), ("docs/SRS.md", "srs", "SRS"),
        ("docs/web-app.md", "web-app", "Web app"), ("docs/real-car-setup.md", "real-car", "Real car setup"),
        ("docs/latency.md", "latency", "Latency"), ("docs/turns.md", "turns", "Turns"),
        ("docs/real-simulator.md", "real-simulator", "Realistic simulator"),
        ("docs/simulation-review.md", "simulation", "Simulator review"),
        ("docs/how-to-add-a-track.md", "tracks", "Add a track"),
        ("docs/testing-strategy.md", "testing", "Testing strategy"), ("docs/training.md", "training", "Training"),
        ("docs/results.md", "results", "Results")]
VERSION = str(int(time.time()))   # browsers keep old files for a while: a new build gets new names
MAX_POINTS = 3000         # telemetry points per race in the site data
NUM_COLUMNS = ["time", "wheel", "speed", "offset", "confidence", "delay_ms", "process_ms", "visible_m", "lap",
               "steer_byte", "throttle_byte"]

CSS = """
:root{--bg:#0b100d;--card:#121a15;--line:#23322a;--fg:#dfe9e2;--dim:#8fa197;--green:#5aff78;--amber:#ffbe00;--red:#ff4b4b;--cyan:#00dcff;--pink:#ff4bd8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif}
header{position:sticky;top:0;background:#0b100dee;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;z-index:2}
header b{color:var(--green);letter-spacing:.08em;margin-right:8px}header a{color:var(--dim);text-decoration:none}header a.on,header a:hover{color:var(--fg)}
main{max-width:1000px;margin:0 auto;padding:20px 16px 60px}a{color:var(--cyan)}
h1,h2,h3{line-height:1.25}h1{font-size:1.7em}h2{border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:1.8em}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}th{background:var(--card)}
code{background:var(--card);padding:1px 5px;border-radius:4px;font-size:.92em}pre{background:var(--card);padding:12px;border-radius:8px;overflow-x:auto}pre code{padding:0}
img{max-width:100%}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:700;color:#000}
.sim{background:var(--green)}.real{background:var(--red)}.manual{background:var(--amber)}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px}.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.tile .k{color:var(--dim);font-size:12px}.tile .v{font-size:18px;font-weight:600}
.cmd{display:flex;gap:8px;align-items:center;margin:6px 0}.cmd code{flex:1;padding:8px 10px}
.cmd button{background:var(--green);border:0;border-radius:6px;padding:8px 12px;font-weight:700;cursor:pointer}
svg{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:8px}.legend span{margin-right:14px}
"""

COPY_JS = """<script>document.querySelectorAll('.cmd button').forEach(b=>b.onclick=()=>{
navigator.clipboard.writeText(b.previousElementSibling.textContent);b.textContent='copied ✓';setTimeout(()=>b.textContent='copy',1500)})</script>"""


def page(title, body, active, depth=0):
    """A whole HTML page with the site's menu around `body`."""
    up = "../" * depth
    nav = [("index.html", "home", "Home"), ("final.html", "final", "Final run"), ("races.html", "races", "Races"), ("compare.html", "compare", "Compare"),
           ("notes.html", "notes", "Notes"), ("docs/index.html", "docs", "Docs"), ("run.html", "run", "Run it")]
    links = "".join(f'<a href="{up}{href}" class="{"on" if key == active else ""}">{name}</a>' for href, key, name in nav)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{html.escape(title)} – Amazing Race</title>'
            f'<link rel="stylesheet" href="{up}style.css?v={VERSION}"></head><body><header><b>AMAZING RACE</b>{links}'
            f'<a href="{REPO}">GitHub ↗</a></header><main>{body}</main>{COPY_JS}</body></html>')


def md(path: Path, depth: int) -> str:
    """A Markdown document as HTML, with its links changed to the site's pages."""
    text = path.read_text(encoding="utf-8")
    text = text.replace("](docs/images/", f"]({'../' * depth}images/").replace("](images/", f"]({'../' * depth}images/")
    for src, slug, _ in DOCS:                     # links between documents stay inside the site
        name = Path(src).name
        text = text.replace(f"]({src})", f"]({'../' * depth}docs/{slug}.html)").replace(f"]({name})", f"]({slug}.html)")
    here = path.parent                            # every other file of the repository: on GitHub

    def on_github(match):
        """`](file)` -> the same file on GitHub; links of the site and of other sites stay."""
        file = (here / match[1]).resolve()
        if "://" in match[1] or not file.exists() or not file.is_relative_to(ROOT):
            return match[0]
        name = file.relative_to(ROOT).as_posix()
        if file.suffix in (".gif", ".jpg", ".png"):
            return f"]({REPO.replace('github.com', 'raw.githubusercontent.com')}/main/{name})"
        return f"]({REPO}/{'tree' if file.is_dir() else 'blob'}/main/{name})"

    text = re.sub(r"\]\(([^)#\s]+)\)", on_github, text)
    return markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "sane_lists"])


def _num(v):
    """A number as short text for the tables."""
    try:
        return round(float(v), 3)
    except (TypeError, ValueError):
        return None


def race_data(path: Path) -> dict:
    """Telemetry (thinned to MAX_POINTS), events and summary of one race; missing summaries are computed."""
    rows = analyze_run.load(path) if (path / "telemetry.csv").exists() else []
    events = races.load_events(path)
    computed = analyze_run.find_events(rows) if rows else []
    if not events:
        events = computed
    summary = races._read_json(path / "summary.json") or (analyze_run.summarize(rows, computed) if rows else {})
    step = max(1, len(rows) // MAX_POINTS)
    thin = rows[::step]
    tel = {c: [_num(r.get(c)) for r in thin] for c in NUM_COLUMNS if rows and c in rows[0]}
    if rows and "state" in rows[0]:
        tel["state"] = [r.get("state", "") for r in thin]
    ev = [{"t": _num(e.get("time")), "event": e.get("event", ""), "detail": e.get("detail", "")} for e in events]
    return {"telemetry": tel, "events": ev, "summary": summary, "info": races._read_json(path / "race.json"), "_rows": rows}


def build_races():
    """The page and data of every recorded race; returns the list of races."""
    index, previous = [], {}
    for r in sorted(races.list_races(), key=lambda r: r["started"]):       # oldest first: "vs previous drive"
        d = race_data(races.race_dir(r["id"]))
        rows = d.pop("_rows")
        r = {k: r[k] for k in ("id", "mode", "started", "track", "style", "driving_mode")}
        r["summary"] = {k: v for k, v in d["summary"].items() if not isinstance(v, (dict, list))}
        rep = drive_report(rows, d["summary"], previous.get(r["mode"]))
        r["score"], r["verdict"] = rep["score"], rep["verdict"]
        if rows and "state" in rows[0]:
            previous[r["mode"]] = d["summary"]
        video = races.race_dir(r["id"]) / "overlay_360p.mp4"
        r["video"] = video.exists() and blur(video, OUT / "videos" / f"{r['id']}.mp4")
        d.update(r, report=rep)
        if r["video"]:                      # one video frame per telemetry row, played at 25 FPS: when was each frame?
            d["frame_times"] = [_num(row.get("time")) for row in rows]
        (OUT / "data" / f"{r['id']}.json").write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        index.append(r)
    index.reverse()                                                        # newest first in the list
    (OUT / "data" / "races.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    shell = '<div id="app"><p>Loading…</p></div><script src="app.js?v=' + VERSION + '"></script>'
    for name, title in (("races", "Races"), ("race", "Race debrief"), ("compare", "Compare"), ("notes", "Notes")):
        (OUT / f"{name}.html").write_text(page(title, shell, "races" if name == "race" else name), encoding="utf-8")
    return index


def build_final():
    """The page of the final run. Its video is shown as it is: the team chose not to blur this one."""
    video = FINAL / "split_screen.mp4"
    if not video.exists():
        return
    (OUT / "videos").mkdir(exist_ok=True)
    shutil.copy(video, OUT / "videos" / "final.mp4")
    shutil.copy(FINAL / "preview.jpg", OUT / "videos" / "final.jpg")
    body = ('<h1>Final run – 27 December 2026, 18:20</h1><p><b>4 laps of the class mat in 40.7 seconds</b>, driven by the car '
            'itself (10.0, 9.8, 10.2 and 10.6 s).</p><video style="width:100%" controls playsinline preload="metadata" '
            'poster="videos/final.jpg" src="videos/final.mp4"></video><p>Left: the track from above (straightened and '
            'stabilized). Right: the car\'s camera with the HUD, at the same moment.</p>'
            f'<p><a href="{REPO}/tree/main/results/{FINAL.name}">Times and data files</a></p>')
    (OUT / "final.html").write_text(page("Final run", body, "final"), encoding="utf-8")


def cmd(text):
    return f'<div class="cmd"><code>{html.escape(text)}</code><button>copy</button></div>'


def build_run():
    """The "Run it" page: how to install and start."""
    body = ("<h1>Run it</h1><div class=\"card\"><b>Driving needs the laptop.</b> The simulator and the real car run on the "
            "laptop (the real car over its own WiFi), so this public site cannot start a race. The web app on the laptop "
            "starts one with a single tap on <b>START</b>, from the laptop or a phone.</div>"
            "<h2>1. Once: get the code</h2>"
            + cmd(f"git clone {REPO}.git") + cmd("cd amazing-race-rc-ex4") + cmd("pip install -r requirements.txt")
            + "<h2>2. Start the web app</h2>" + cmd("python -m web")
            + "<p>It prints a link and a QR code. Open it on the laptop or scan it with a phone on the same WiFi, choose "
              "<b>SIMULATOR</b> or <b>REAL CAR</b>, and press <b>START</b>.</p>"
            + "<h2>Without the web app</h2>"
            + cmd("python -m src.drive --vehicle sim --track oval --laps 2")
            + cmd("python -m src.drive --vehicle real")
            + cmd("python -m pytest -q")
            + '<p>Details: <a href="docs/web-app.html">Web app</a> · <a href="docs/real-car.html">Real car setup</a></p>')
    (OUT / "run.html").write_text(page("Run it", body, "run"), encoding="utf-8")


def build():
    """Make the whole site in _site/."""
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "docs").mkdir(parents=True)
    shutil.copytree(ROOT / "docs" / "images", OUT / "images")
    (OUT / "data").mkdir()
    (OUT / "style.css").write_text(CSS + (HERE / "site.css").read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy(HERE / "app.js", OUT / "app.js")
    for src, slug, name in DOCS[1:]:
        if (ROOT / src).exists():
            (OUT / "docs" / f"{slug}.html").write_text(page(name, md(ROOT / src, 1), "docs", 1), encoding="utf-8")
    items = "".join(f'<li><a href="{slug}.html">{name}</a></li>' for src, slug, name in DOCS[1:] if (ROOT / src).exists())
    (OUT / "docs" / "index.html").write_text(page("Docs", f"<h1>Documents</h1><ul>{items}</ul>", "docs", 1),
                                             encoding="utf-8")
    all_races = build_races()
    build_run()
    build_final()
    counts = {m: sum(r["mode"] == m for r in all_races) for m in ("sim", "real", "manual")}
    intro = ('<div class="card"><b>Start here:</b> <a href="run.html">Run it</a> (one command, then START) · '
             f'<a href="races.html">{len(all_races)} recorded races</a> (debrief, trends) · <a href="compare.html">compare drives</a> · <a href="notes.html">my notes</a> ({counts["real"]} real car, {counts["sim"]} simulator, '
             f'{counts["manual"]} manual) · <a href="docs/srs.html">SRS</a> · <a href="{REPO}/issues?q=is%3Aissue">Issues</a></div>')
    (OUT / "index.html").write_text(page("Home", intro + md(ROOT / "README.md", 0), "home"), encoding="utf-8")
    (OUT / ".nojekyll").write_text("")
    print(f"site built: {OUT / 'index.html'}  ({len(all_races)} races, {sum(r['video'] for r in all_races)} with video)")


if __name__ == "__main__":
    build()

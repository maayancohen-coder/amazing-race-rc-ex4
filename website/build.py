"""Build the public project site (GitHub Pages): README, SRS and docs, and every recorded race.

    pip install markdown
    python -m website.build           # -> _site/index.html   (open it in a browser)

The site only shows data. Driving (simulator or real car) runs on the laptop: python -m web.
Published by .github/workflows/pages.yml on every push to main.
"""

import html
import json
import shutil
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from web import races  # noqa: E402

OUT = ROOT / "_site"
REPO = "https://github.com/maayancohen-coder/amazing-race-rc-ex4"
DOCS = [("README.md", "overview", "Overview"), ("docs/SRS.md", "srs", "SRS"),
        ("docs/web-app.md", "web-app", "Web app"), ("docs/real-car-setup.md", "real-car", "Real car setup"),
        ("docs/latency.md", "latency", "Latency"), ("docs/turns.md", "turns", "Turns"),
        ("docs/simulation-review.md", "simulation", "Simulator review"),
        ("docs/how-to-add-a-track.md", "tracks", "Add a track")]
MAX_POINTS = 600          # graph points per race page
MAX_EVENTS = 300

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
    up = "../" * depth
    nav = [("index.html", "home", "Home"), ("races.html", "races", "Races"), ("docs/index.html", "docs", "Docs"),
           ("run.html", "run", "Run it")]
    links = "".join(f'<a href="{up}{href}" class="{"on" if key == active else ""}">{name}</a>' for href, key, name in nav)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{html.escape(title)} – Amazing Race</title>'
            f'<link rel="stylesheet" href="{up}style.css"></head><body><header><b>AMAZING RACE</b>{links}'
            f'<a href="{REPO}">GitHub ↗</a></header><main>{body}</main>{COPY_JS}</body></html>')


def md(path: Path, depth: int) -> str:
    text = path.read_text(encoding="utf-8")
    text = text.replace("](docs/images/", f"]({'../' * depth}images/").replace("](images/", f"]({'../' * depth}images/")
    for src, slug, _ in DOCS:                     # links between documents stay inside the site
        name = Path(src).name
        text = text.replace(f"]({src})", f"]({'../' * depth}docs/{slug}.html)").replace(f"]({name})", f"]({slug}.html)")
    return markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "sane_lists"])


def tiles(pairs):
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="k">{html.escape(str(k))}</div><div class="v">{html.escape(str(v))}</div></div>'
        for k, v in pairs) + "</div>"


def graph(tel) -> str:
    """Wheel and speed (0..100 %) and line offset (-1..1 drawn as 0..100) over time, as inline SVG."""
    t = tel.get("time") or []
    if len(t) < 2:
        return '<p class="card">No telemetry graph for this race.</p>'
    step = max(1, len(t) // MAX_POINTS)
    idx = range(0, len(t), step)
    t0, t1 = t[0] or 0, max(t[-1] or 1, (t[0] or 0) + 1e-3)
    w, h = 1000, 260
    x = lambda v: 40 + (v - t0) / (t1 - t0) * (w - 50)
    y = lambda v: h - 20 - v / 100 * (h - 40)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="telemetry graph">']
    for v in (0, 50, 100):
        out.append(f'<line x1="40" x2="{w - 10}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#23322a"/>'
                   f'<text x="4" y="{y(v) + 4:.1f}" fill="#8fa197" font-size="12">{v}</text>')
    out.append(f'<text x="{w - 10}" y="{h - 4}" fill="#8fa197" font-size="12" text-anchor="end">{t1:.0f} s</text>')
    for key, color, conv in (("speed", "#00dcff", lambda v: v), ("wheel", "#5aff78", lambda v: v),
                             ("offset", "#ff4bd8", lambda v: 50 + v * 50)):
        vals = tel.get(key)
        if not vals:
            continue
        pts = [f"{x(t[i]):.1f},{y(max(0, min(100, conv(vals[i])))):.1f}" for i in idx
               if isinstance(vals[i], (int, float)) and isinstance(t[i], (int, float))]
        if pts:
            out.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{" ".join(pts)}"/>')
    out.append("</svg>")
    return ("".join(out) + '<p class="legend"><span style="color:#5aff78">■ wheel %</span>'
            '<span style="color:#00dcff">■ speed %</span><span style="color:#ff4bd8">■ line offset (−1..1)</span></p>')


def race_name(r):
    return f"{r['track']} · {r['style']}" if r.get("track") else r["id"]


def build_races():
    all_races = races.list_races()
    rows = []
    for r in all_races:
        s = r.get("summary") or {}
        rows.append(f'<tr><td><span class="tag {r["mode"]}">{r["mode"].upper()}</span></td>'
                    f'<td><a href="races/{r["id"]}.html">{html.escape(race_name(r))}</a></td>'
                    f'<td>{html.escape(str(r.get("started", ""))[:16].replace("T", " "))}</td>'
                    f'<td>{s.get("duration_s", "–")}</td><td>{s.get("laps", "–")}</td>'
                    f'<td>{s.get("violations", "–")}</td><td>{s.get("lost_percent", "–")}</td></tr>')
        d = races.details(r["id"])
        events = d.get("events") or []
        ev = "".join(f'<tr><td>{html.escape(str(e.get("time", "")))}</td><td>{html.escape(str(e.get("event", "")))}</td>'
                     f'<td>{html.escape(str(e.get("detail", "")))}</td></tr>' for e in events[:MAX_EVENTS])
        body = (f'<p><a href="../races.html">‹ all races</a></p><h1><span class="tag {r["mode"]}">{r["mode"].upper()}</span> '
                f'{html.escape(race_name(r))}</h1><p>{html.escape(r["id"])} · started {html.escape(str(r.get("started", "")))}</p>'
                + tiles([(k.replace("_", " "), v) for k, v in s.items() if not isinstance(v, (dict, list))])
                + "<h2>Telemetry</h2>" + graph(d.get("telemetry") or {})
                + f"<h2>Events ({len(events)})</h2>"
                + (f"<table><tr><th>time [s]</th><th>event</th><th>detail</th></tr>{ev}</table>" if ev else "<p>No events.</p>")
                + (f"<p>Showing the first {MAX_EVENTS}.</p>" if len(events) > MAX_EVENTS else "")
                + (f'<h2>Race settings</h2><pre><code>{html.escape(json.dumps(d["info"], indent=2))}</code></pre>' if d.get("info") else ""))
        (OUT / "races" / f"{r['id']}.html").write_text(page(race_name(r), body, "races", 1), encoding="utf-8")
    body = ("<h1>Recorded races</h1><p>Every race in <code>results/</code> of the repository: simulator, real car and "
            "manual drives. Videos are not in git, so only telemetry and events are shown here. "
            "The full debrief with video runs in the web app on the laptop.</p>"
            "<table><tr><th>vehicle</th><th>race</th><th>started</th><th>duration [s]</th><th>laps</th>"
            f"<th>violations</th><th>line lost %</th></tr>{''.join(rows)}</table>")
    (OUT / "races.html").write_text(page("Races", body, "races"), encoding="utf-8")
    return all_races


def cmd(text):
    return f'<div class="cmd"><code>{html.escape(text)}</code><button>copy</button></div>'


def build_run():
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
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "docs").mkdir(parents=True)
    (OUT / "races").mkdir()
    shutil.copytree(ROOT / "docs" / "images", OUT / "images")
    (OUT / "style.css").write_text(CSS, encoding="utf-8")
    for src, slug, name in DOCS[1:]:
        if (ROOT / src).exists():
            (OUT / "docs" / f"{slug}.html").write_text(page(name, md(ROOT / src, 1), "docs", 1), encoding="utf-8")
    items = "".join(f'<li><a href="{slug}.html">{name}</a></li>' for src, slug, name in DOCS[1:] if (ROOT / src).exists())
    (OUT / "docs" / "index.html").write_text(page("Docs", f"<h1>Documents</h1><ul>{items}</ul>", "docs", 1),
                                             encoding="utf-8")
    all_races = build_races()
    build_run()
    counts = {m: sum(r["mode"] == m for r in all_races) for m in ("sim", "real", "manual")}
    intro = ('<div class="card"><b>Start here:</b> <a href="run.html">Run it</a> (one command, then START) · '
             f'<a href="races.html">{len(all_races)} recorded races</a> ({counts["real"]} real car, {counts["sim"]} simulator, '
             f'{counts["manual"]} manual) · <a href="docs/srs.html">SRS</a> · <a href="{REPO}/issues?q=is%3Aissue">Issues</a></div>')
    (OUT / "index.html").write_text(page("Home", intro + md(ROOT / "README.md", 0), "home"), encoding="utf-8")
    (OUT / ".nojekyll").write_text("")
    print(f"site built: {OUT / 'index.html'}  ({len(all_races)} races)")


if __name__ == "__main__":
    build()

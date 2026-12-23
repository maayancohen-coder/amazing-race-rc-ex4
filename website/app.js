// Project site: races list, race debrief, compare, notes. Data comes from data/*.json (website/build.py).
// Notes are kept in this browser (localStorage) and can be exported / imported as a JSON file.
"use strict";

const REPO = "https://github.com/maayancohen-coder/amazing-race-rc-ex4";
const app = document.getElementById("app");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 1) => (v === null || v === undefined || v === "" || Number.isNaN(+v)) ? "–" : (+v).toFixed(d);
const json = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.json(); });
const params = new URLSearchParams(location.search);
const page = location.pathname.split("/").pop().replace(".html", "") || "races";
const name = (r) => (r.track ? `${r.track} · ${r.style}` : r.id);
const when = (r) => String(r.started || "").slice(0, 16).replace("T", " ");
const tag = (m) => `<span class="tag ${esc(m)}">${esc(String(m).toUpperCase())}</span>`;

// ------------------------------------------------------------------ notes (this browser)
const NOTE = "race-note:";
const getNote = (id) => JSON.parse(localStorage.getItem(NOTE + id) || "null");
const setNote = (id, note) => (note && (note.text || note.tags) ? localStorage.setItem(NOTE + id, JSON.stringify({ ...note, saved: new Date().toISOString() }))
                                                                 : localStorage.removeItem(NOTE + id));
const allNotes = () => Object.keys(localStorage).filter((k) => k.startsWith(NOTE)).map((k) => ({ id: k.slice(NOTE.length), ...JSON.parse(localStorage.getItem(k)) }));
function download(filename, data) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  a.download = filename; a.click();
}

// ------------------------------------------------------------------ chart: drag = zoom, double click = all, hover = values
const SERIES = {
  wheel: { color: "#5aff78", label: "wheel %", map: (v) => v },
  speed: { color: "#00dcff", label: "speed %", map: (v) => v },
  offset: { color: "#ff4bd8", label: "line offset", map: (v) => 50 + v * 50, unit: "" },
  confidence: { color: "#ffbe00", label: "confidence", map: (v) => v * 100 },
  delay_ms: { color: "#ff7b54", label: "delay ms (÷4)", map: (v) => v / 4 },
  steer_byte: { color: "#5aff78", label: "steer byte", map: (v) => (v / 255) * 100 },
  throttle_byte: { color: "#00dcff", label: "throttle byte", map: (v) => (v / 255) * 100 },
};
const STATE_COLORS = { drive: "#1f6b34", search: "#b08400", hold: "#b05a00", stop: "#8b2020", "e-stop": "#8b2020", reverse: "#6b3fa0" };

function chart(el, runs, opts = {}) {
  // runs: [{label, tel, events, dash}] - several runs = compare (same time axis from each start)
  el.innerHTML = `<div class="bar" data-k="series"></div><div class="chart"><canvas></canvas><div class="readout hidden"></div></div>
    <p class="hint">Drag across the graph to zoom in · double click to see everything · hover for the values. The colored strip at the bottom is the driver state (green drive, amber search/hold, red stop).</p>`;
  const canvas = el.querySelector("canvas"), readout = el.querySelector(".readout");
  const keys = Object.keys(SERIES).filter((k) => runs.some((r) => r.tel[k] && r.tel[k].some((v) => v !== null)));
  const main = keys.filter((k) => ["wheel", "speed", "offset"].includes(k));
  const shown = new Set(opts.series || (main.length ? main : keys));     // manual drives only have the bytes
  const t0s = runs.map((r) => (r.tel.time || [0])[0] || 0);
  const tmax = Math.max(...runs.map((r, i) => ((r.tel.time || [0]).slice(-1)[0] || 0) - t0s[i]), 1);
  let view = [0, tmax], drag = null, hover = null;
  const bar = el.querySelector("[data-k=series]");
  bar.innerHTML = keys.map((k) => `<button class="chip ${shown.has(k) ? "on" : ""}" data-s="${k}" style="color:${SERIES[k].color}">${SERIES[k].label}</button>`).join("")
    + (runs.length > 1 ? runs.map((r, i) => `<span class="hint">${i ? "dashed" : "solid"}: ${esc(r.label)}</span>`).join(" ") : "");
  bar.querySelectorAll("button").forEach((b) => b.onclick = () => { shown.has(b.dataset.s) ? shown.delete(b.dataset.s) : shown.add(b.dataset.s); b.classList.toggle("on"); draw(); });

  function draw() {
    const dpr = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const g = canvas.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const L = 34, R = 8, T = 8, B = 34, band = 10;
    const x = (t) => L + ((t - view[0]) / (view[1] - view[0])) * (w - L - R);
    const y = (v) => T + (1 - Math.max(0, Math.min(100, v)) / 100) * (h - T - B);
    g.font = "11px system-ui"; g.fillStyle = "#8fa197"; g.strokeStyle = "#23322a";
    [0, 25, 50, 75, 100].forEach((v) => { g.beginPath(); g.moveTo(L, y(v)); g.lineTo(w - R, y(v)); g.stroke(); g.fillText(v, 4, y(v) + 4); });
    const span = view[1] - view[0], stepT = [0.5, 1, 2, 5, 10, 20, 30, 60, 120].find((s) => span / s <= 10) || 300;
    for (let t = Math.ceil(view[0] / stepT) * stepT; t <= view[1]; t += stepT) g.fillText(`${+t.toFixed(1)}s`, x(t) - 8, h - 4);
    runs.forEach((run, ri) => {
      const tt = (run.tel.time || []).map((t) => t - t0s[ri]);
      if (run.tel.state && runs.length === 1) {          // state strip
        for (let i = 0; i < tt.length - 1; i++) {
          if (tt[i + 1] < view[0] || tt[i] > view[1]) continue;
          g.fillStyle = STATE_COLORS[run.tel.state[i]] || "#333";
          g.fillRect(x(tt[i]), h - B + 4, Math.max(1, x(tt[i + 1]) - x(tt[i])), band);
        }
      }
      (run.events || []).forEach((e) => {
        const t = e.t - t0s[ri];
        if (t < view[0] || t > view[1] || runs.length > 1) return;
        g.strokeStyle = e.event === "violation" ? "rgba(255,75,75,.8)" : e.event === "line_lost" ? "rgba(255,190,0,.45)" : "rgba(143,161,151,.25)";
        g.beginPath(); g.moveTo(x(t), T); g.lineTo(x(t), h - B); g.stroke();
      });
      g.setLineDash(ri ? [5, 4] : []);
      shown.forEach((k) => {
        const vals = run.tel[k]; if (!vals) return;
        g.strokeStyle = SERIES[k].color; g.lineWidth = 1.4; g.beginPath();
        let on = false;
        vals.forEach((v, i) => {
          if (v === null || tt[i] < view[0] - span * 0.02 || tt[i] > view[1] + span * 0.02) { on = false; return; }
          const px = x(tt[i]), py = y(SERIES[k].map(v));
          on ? g.lineTo(px, py) : g.moveTo(px, py); on = true;
        });
        g.stroke();
      });
      g.setLineDash([]);
    });
    if (drag && drag.x1 !== undefined) { g.fillStyle = "rgba(90,255,120,.12)"; g.fillRect(Math.min(drag.x0, drag.x1), T, Math.abs(drag.x1 - drag.x0), h - T - B); }
    if (hover !== null) {
      g.strokeStyle = "#fff"; g.beginPath(); g.moveTo(x(hover), T); g.lineTo(x(hover), h - B); g.stroke();
      const lines = [`t = ${hover.toFixed(2)} s`];
      runs.forEach((run, ri) => {
        const tt = run.tel.time || []; if (!tt.length) return;
        let i = 0, best = Infinity;
        tt.forEach((t, j) => { const d = Math.abs(t - t0s[ri] - hover); if (d < best) { best = d; i = j; } });
        if (runs.length > 1) lines.push(`— ${run.label}`);
        keys.forEach((k) => run.tel[k] && lines.push(`${SERIES[k].label.padEnd(14)} ${fmt(run.tel[k][i], k === "offset" || k === "confidence" ? 2 : 0)}`));
        if (run.tel.state) lines.push(`${"state".padEnd(14)} ${run.tel.state[i] || "–"}`);
      });
      readout.textContent = lines.join("\n"); readout.classList.remove("hidden");
    } else readout.classList.add("hidden");
    canvas._x = x; canvas._inv = (px) => view[0] + ((px - L) / (w - L - R)) * (view[1] - view[0]);
  }
  const px = (e) => e.clientX - canvas.getBoundingClientRect().left;
  canvas.onmousedown = (e) => (drag = { x0: px(e) });
  canvas.onmousemove = (e) => { hover = canvas._inv(px(e)); if (drag) drag.x1 = px(e); draw(); };
  canvas.onmouseleave = () => { hover = null; draw(); };
  canvas.onmouseup = (e) => {
    if (drag && drag.x1 !== undefined && Math.abs(drag.x1 - drag.x0) > 8) {
      const a = canvas._inv(Math.min(drag.x0, drag.x1)), b = canvas._inv(Math.max(drag.x0, drag.x1));
      view = [Math.max(0, a), Math.min(tmax, b)];
    }
    drag = null; draw();
  };
  canvas.ondblclick = () => { view = [0, tmax]; draw(); };
  addEventListener("resize", draw);
  draw();
  return { cursor: (t) => { hover = t; if (t < view[0] || t > view[1]) view = [0, tmax]; draw(); }, onpick: (f) => canvas.addEventListener("click", (e) => f(canvas._inv(px(e)))),
    zoom: (t) => { view = [Math.max(0, t - 3), Math.min(tmax, t + 3)]; hover = t; draw(); canvas.scrollIntoView({ block: "center", behavior: "smooth" }); } };
}

// ------------------------------------------------------------------ races list
const COLS = [["video", "video"], ["mode", "vehicle"], ["name", "race"], ["started", "started"], ["score", "score"], ["duration_s", "duration s"], ["mean_speed", "mean speed"],
  ["lost_percent", "line lost %"], ["longest_loss_s", "longest loss s"], ["mean_delay_ms", "delay ms"], ["wheel_full_lock", "full lock"],
  ["violations", "violations"], ["laps", "laps"]];

async function racesPage() {
  const all = await json("data/races.json");
  let filter = "all", query = "", sortKey = "started", dir = -1;
  const picked = new Set();
  app.innerHTML = `<h1>Races</h1>
    <p class="hint">Every recorded drive in <code>results/</code>. Click a row for the debrief. Tick 2–4 rows to compare them.</p>
    <div class="bar"><span id="chips"></span><input type="search" id="q" placeholder="search (id, track, note…)">
      <button class="btn" id="cmp" disabled>Compare selected</button></div>
    <table id="tbl"></table>
    <h2>Trend: real car</h2><p class="hint">Are we getting better? Line lost % and video delay of the real-car drives, oldest to newest.</p>
    <div id="trend"></div>`;
  const chips = document.getElementById("chips");
  chips.innerHTML = ["all", "real", "sim", "manual"].map((m) => `<button class="chip ${m === filter ? "on" : ""}" data-m="${m}">${m.toUpperCase()} (${m === "all" ? all.length : all.filter((r) => r.mode === m).length})</button>`).join("");
  chips.querySelectorAll("button").forEach((b) => b.onclick = () => { filter = b.dataset.m; chips.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); render(); });
  document.getElementById("q").oninput = (e) => { query = e.target.value.toLowerCase(); render(); };
  const cmp = document.getElementById("cmp");
  cmp.onclick = () => (location.href = `compare.html?ids=${[...picked].join(",")}`);
  const val = (r, k) => (k === "name" ? name(r) : ["mode", "started", "score", "video"].includes(k) ? r[k] ?? undefined : r.summary[k]);
  function render() {
    const rows = all.filter((r) => (filter === "all" || r.mode === filter)
      && (!query || `${r.id} ${name(r)} ${(getNote(r.id) || {}).text || ""} ${(getNote(r.id) || {}).tags || ""}`.toLowerCase().includes(query)))
      .sort((a, b) => { const x = val(a, sortKey), y = val(b, sortKey); return (x === undefined) - (y === undefined) || (x > y ? 1 : x < y ? -1 : 0) * dir; });
    const tbl = document.getElementById("tbl");
    tbl.innerHTML = `<tr><th></th>${COLS.map(([k, l]) => `<th class="sort" data-k="${k}">${l}</th>`).join("")}<th>note</th></tr>`
      + rows.map((r) => `<tr class="click" data-id="${esc(r.id)}"><td><input type="checkbox" ${picked.has(r.id) ? "checked" : ""}></td>${COLS.map(([k]) =>
        `<td>${k === "mode" ? tag(r.mode) : k === "started" ? esc(when(r)) : k === "name" ? esc(name(r)) : k === "video" ? (r.video ? "▶" : "") : esc(fmt(val(r, k), k === "duration_s" ? 1 : 0))}</td>`).join("")}
        <td>${getNote(r.id) ? "📝" : ""}</td></tr>`).join("");
    tbl.querySelectorAll("th.sort").forEach((th) => th.onclick = () => { dir = sortKey === th.dataset.k ? -dir : -1; sortKey = th.dataset.k; render(); });
    tbl.querySelectorAll("tr.click").forEach((tr) => tr.onclick = (e) => {
      if (e.target.type === "checkbox") { e.target.checked ? picked.add(tr.dataset.id) : picked.delete(tr.dataset.id); cmp.disabled = picked.size < 2 || picked.size > 4; return; }
      location.href = `race.html?id=${encodeURIComponent(tr.dataset.id)}`;
    });
  }
  render();
  const real = all.filter((r) => r.mode === "real" && r.summary.lost_percent !== undefined).sort((a, b) => (a.started > b.started ? 1 : -1));
  const trend = document.getElementById("trend");
  if (real.length < 2) { trend.innerHTML = `<p class="hint">Needs at least two real-car drives with detection data.</p>`; return; }
  const W = 1000, H = 220, X = (i) => 50 + (i / (real.length - 1)) * (W - 80), Y = (v, max) => H - 30 - (v / max) * (H - 50);
  const maxD = Math.max(200, ...real.map((r) => r.summary.mean_delay_ms || 0));
  const ok = (v) => typeof v === "number";                // a drive without the value leaves a gap, not a zero
  const line = (vals, max, color) => `<polyline fill="none" stroke="${color}" stroke-width="2" points="${vals.map((v, i) => (ok(v) ? `${X(i)},${Y(v, max)}` : "")).filter(Boolean).join(" ")}"/>`
    + vals.map((v, i) => (ok(v) ? `<circle cx="${X(i)}" cy="${Y(v, max)}" r="4" fill="${color}"><title>${esc(real[i].id)}: ${v}</title></circle>` : "")).join("");
  trend.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    <line x1="50" x2="${W - 30}" y1="${Y(150, maxD)}" y2="${Y(150, maxD)}" stroke="#ff7b54" stroke-dasharray="4 4"/><text x="${W - 30}" y="${Y(150, maxD) - 4}" fill="#ff7b54" font-size="11" text-anchor="end">150 ms target</text>
    ${line(real.map((r) => r.summary.lost_percent), 100, "#ffbe00")}${line(real.map((r) => r.summary.mean_delay_ms), maxD, "#ff7b54")}
    ${real.map((r, i) => `<text x="${X(i)}" y="${H - 8}" fill="#8fa197" font-size="11" text-anchor="middle">${esc(when(r).slice(5))}</text>`).join("")}</svg>
    <p class="legend"><span style="color:#ffbe00">■ line lost %</span><span style="color:#ff7b54">■ mean delay ms</span></p>`;
}

// ------------------------------------------------------------------ drive report (website/report.py)
function reportHtml(r) {
  if (!r) return "";
  const list = (items, cls) => items.length ? `<ul class="ins">${items.map((t) => `<li class="${cls}">${esc(t)}</li>`).join("")}</ul>` : `<p class="hint">–</p>`;
  return `<div class="card report"><div class="bar" style="justify-content:space-between"><h2 style="margin:0;border:0">Drive report</h2>
      <button class="btn ghost" id="print">Print / save as PDF</button></div>
    <p class="verdict ${r.level}">${r.score !== null ? `<b>${r.score}/100</b> · ` : ""}${esc(r.verdict)}</p>
    <div class="grid2"><div><h3>✅ What went well</h3>${list(r.good, "good")}</div><div><h3>⚠️ Lessons</h3>${list(r.lessons, "warn")}</div></div>
    ${r.moments.length ? `<h3>Hardest moments <span class="hint">(click to see it in the graph)</span></h3><ul class="ins">${r.moments.map((m) =>
      `<li class="bad click" data-moment="${m.t}">${fmt(m.t, 1)} s – ${esc(m.text)}</li>`).join("")}</ul>` : ""}
    ${r.vs_previous.length ? `<h3>Compared with the previous drive</h3><ul class="ins">${r.vs_previous.map((v) => `<li class="${v.level}">${esc(v.text)}</li>`).join("")}</ul>` : ""}
    ${r.next.length ? `<h3>🎯 Try next time</h3>${list(r.next, "")}` : ""}
    <p class="hint">Written automatically from the telemetry (website/report.py). Add your own conclusions in “My notes”.</p></div>`;
}

// ------------------------------------------------------------------ race debrief
async function racePage() {
  const id = params.get("id");
  const [race, all] = await Promise.all([json(`data/${encodeURIComponent(id)}.json`), json("data/races.json")]);
  const s = race.summary || {}, note = getNote(id) || { text: "", tags: "" };
  const kinds = [...new Set(race.events.map((e) => e.event))];
  app.innerHTML = `<p><a href="races.html">‹ all races</a></p>
    <h1>${tag(race.mode)} ${esc(name(race))}</h1><p class="hint">${esc(race.id)} · ${esc(when(race))}</p>
    <div class="tiles">${Object.entries(s).map(([k, v]) => `<div class="tile"><div class="k">${esc(k.replace(/_/g, " "))}</div><div class="v">${esc(v)}</div></div>`).join("")}</div>
    ${race.video ? `<h2 id="watch">Video and telemetry</h2><video id="video" class="race-video" controls playsinline muted preload="metadata" src="videos/${encodeURIComponent(id)}.mp4"></video>
      <p class="vread" id="vread"></p><p class="hint">What the car's camera saw. The upper part is blurred to keep the people in the room private. Click the graph below, an event or a hard moment to jump there.</p>` : `<h2 id="watch">Telemetry</h2><p class="hint">No video of this drive.</p>`}
<div id="chart"></div>
    <div class="bar"><label class="hint">Compare with</label><select id="other"><option value="">– another drive –</option>
      ${all.filter((r) => r.id !== id).map((r) => `<option value="${esc(r.id)}">${esc(r.mode.toUpperCase())} · ${esc(name(r))} · ${esc(when(r))}</option>`).join("")}</select></div>
    ${reportHtml(race.report)}
    <div class="grid2"><div><h2>Events (${race.events.length})</h2>
      <div class="bar">${kinds.map((k) => `<button class="chip on" data-e="${esc(k)}">${esc(k)} (${race.events.filter((e) => e.event === k).length})</button>`).join("")}</div>
      <table class="ev" id="events"></table><p class="hint">Click an event to zoom the graph to it.</p></div>
    <div><h2>My notes</h2><p class="hint">What happened, what to try next. Saved in this browser; export them on the Notes page.</p>
      <input id="tags" placeholder="tags, e.g. mat, curve, latency" style="width:100%;margin-bottom:6px" value="${esc(note.tags)}">
      <textarea id="note" placeholder="e.g. lost the line in the second U-turn at 41 s, wheel at full lock - try corner speed 22%">${esc(note.text)}</textarea>
      <p class="hint" id="saved">${note.saved ? `saved ${esc(note.saved.slice(0, 16).replace("T", " "))}` : ""}</p>
      <h2>Data</h2><div class="bar">
        <a class="btn ghost" href="data/${encodeURIComponent(id)}.json" download>Download JSON</a>
        <a class="btn ghost" href="${REPO}/blob/main/results/${encodeURIComponent(id)}/telemetry.csv">Raw telemetry.csv</a>
        <a class="btn ghost" href="${REPO}/tree/main/results/${encodeURIComponent(id)}">All files on GitHub</a></div>
      ${race.info && Object.keys(race.info).length ? `<details><summary>Race settings</summary><pre><code>${esc(JSON.stringify(race.info, null, 2))}</code></pre></details>` : ""}</div></div>`;
  const t0 = (race.telemetry.time || [0])[0] || 0, video = document.getElementById("video"), ft = race.frame_times || [];
  // the video has one frame per telemetry row at 25 FPS; the drive itself was slower or faster than that
  const nearest = (list, t) => { let lo = 0, hi = list.length - 1; while (lo < hi) { const m = (lo + hi) >> 1; list[m] < t ? lo = m + 1 : hi = m; } return lo; };
  const seek = (t) => { if (video) video.currentTime = (nearest(ft, t + t0) + 0.5) / 25; };
  const goto = (t) => { ch.zoom(t); seek(t); document.getElementById("watch").scrollIntoView({ block: "start", behavior: "smooth" }); };
  if (video) {
    const show = () => {
      const t = ft[Math.min(ft.length - 1, Math.floor(video.currentTime * 25))]; if (t === undefined || t === null) return;
      const tel = race.telemetry, i = nearest(tel.time || [], t), v = (k, u) => (tel[k] ? `${k.replace("_", " ")} <b>${fmt(tel[k][i], 0)}${u}</b>` : "");
      document.getElementById("vread").innerHTML = [`<b>${fmt(t - t0, 1)} s</b>`, v("wheel", "%"), v("speed", "%"), v("steer_byte", ""), v("throttle_byte", ""), tel.state ? `state <b>${esc(tel.state[i])}</b>` : ""].filter(Boolean).join(" · ");
      ch.cursor(t - t0);
    };
    const tick = () => { show(); if (!video.paused && !video.ended) requestAnimationFrame(tick); };
    video.onplay = tick; video.onseeked = show; video.onloadedmetadata = show;
  }
  document.querySelectorAll("[data-moment]").forEach((li) => li.onclick = () => goto(+li.dataset.moment - t0));
  const pr = document.getElementById("print"); if (pr) pr.onclick = () => print();
  let ch = chart(document.getElementById("chart"), [{ label: name(race), tel: race.telemetry, events: race.events }]);
  ch.onpick(seek);
  const on = new Set(kinds);
  function renderEvents() {
    const evs = race.events.filter((e) => on.has(e.event));
    document.getElementById("events").innerHTML = `<tr><th>time s</th><th>event</th><th>detail</th></tr>`
      + evs.map((e) => `<tr class="click" data-t="${e.t}"><td>${fmt(e.t, 2)}</td><td>${esc(e.event)}</td><td>${esc(e.detail)}</td></tr>`).join("");
    document.querySelectorAll("#events tr.click").forEach((tr) => tr.onclick = () => goto(+tr.dataset.t - t0));
  }
  document.querySelectorAll("[data-e]").forEach((b) => b.onclick = () => { on.has(b.dataset.e) ? on.delete(b.dataset.e) : on.add(b.dataset.e); b.classList.toggle("on"); renderEvents(); });
  renderEvents();
  const save = () => { setNote(id, { text: document.getElementById("note").value, tags: document.getElementById("tags").value }); document.getElementById("saved").textContent = "saved ✓"; };
  document.getElementById("note").oninput = save; document.getElementById("tags").oninput = save;
  document.getElementById("other").onchange = async (e) => {
    const runs = [{ label: name(race), tel: race.telemetry, events: race.events }];
    if (e.target.value) { const o = await json(`data/${encodeURIComponent(e.target.value)}.json`); runs.push({ label: `${name(o)} ${when(o)}`, tel: o.telemetry, events: o.events }); }
    ch = chart(document.getElementById("chart"), runs);
    ch.onpick(seek);
  };
}

// ------------------------------------------------------------------ compare 2-4 drives
const BETTER = { lost_percent: -1, longest_loss_s: -1, mean_delay_ms: -1, wheel_full_lock: -1, violations: -1, low_confidence_percent: -1,
                 line_lost: -1, stops: -1, mean_speed: 1, fps: 1, laps: 1, mean_process_ms: -1 };
async function comparePage() {
  const all = await json("data/races.json");
  const ids = (params.get("ids") || "").split(",").filter(Boolean);
  app.innerHTML = `<h1>Compare drives</h1><p class="hint">Pick 2–4 drives (or tick them on the Races page). Green = best, red = worst for that number.</p>
    <div class="bar"><select id="add"><option value="">+ add a drive</option>${all.map((r) => `<option value="${esc(r.id)}">${esc(r.mode.toUpperCase())} · ${esc(name(r))} · ${esc(when(r))}</option>`).join("")}</select>
    <button class="btn ghost" id="clear">clear</button></div><div id="out"></div>`;
  document.getElementById("add").onchange = (e) => { if (e.target.value && !ids.includes(e.target.value) && ids.length < 4) location.search = `?ids=${[...ids, e.target.value].join(",")}`; };
  document.getElementById("clear").onclick = () => (location.search = "");
  if (ids.length < 1) return;
  const races = await Promise.all(ids.map((id) => json(`data/${encodeURIComponent(id)}.json`)));
  const keys = [...new Set(races.flatMap((r) => Object.keys(r.summary || {}).filter((k) => typeof r.summary[k] === "number")))];
  const cell = (k, v, vals) => {
    const d = Number.isInteger(v) ? 0 : 1;
    if (typeof v !== "number" || !BETTER[k] || vals.length < 2) return esc(fmt(v, d));
    const best = BETTER[k] > 0 ? Math.max(...vals) : Math.min(...vals), worst = BETTER[k] > 0 ? Math.min(...vals) : Math.max(...vals);
    return `<span class="${v === best ? "best" : v === worst ? "worst" : ""}">${esc(fmt(v, d))}</span>`;
  };
  document.getElementById("out").innerHTML = `<table><tr><th></th>${races.map((r) => `<th>${tag(r.mode)} <a href="race.html?id=${encodeURIComponent(r.id)}">${esc(name(r))}</a><br><span class="hint">${esc(when(r))}</span></th>`).join("")}</tr>
    ${keys.map((k) => { const vals = races.map((r) => r.summary[k]).filter((v) => typeof v === "number");
      return `<tr><td>${esc(k.replace(/_/g, " "))}</td>${races.map((r) => `<td>${cell(k, r.summary[k], vals)}</td>`).join("")}</tr>`; }).join("")}</table>
    <h2>Telemetry, aligned at the start</h2><div id="chart"></div>`;
  if (races.length <= 2) chart(document.getElementById("chart"), races.map((r) => ({ label: `${name(r)} ${when(r)}`, tel: r.telemetry, events: r.events })));
  else document.getElementById("chart").innerHTML = `<p class="hint">The overlay graph shows two drives at a time: remove one to see it.</p>`;
}

// ------------------------------------------------------------------ notes
async function notesPage() {
  const all = await json("data/races.json"), byId = Object.fromEntries(all.map((r) => [r.id, r]));
  const render = () => {
    const notes = allNotes().sort((a, b) => (a.id < b.id ? 1 : -1));
    app.innerHTML = `<h1>Notes</h1><p class="hint">Your notes on the drives. They live in this browser only: export them to keep them,
      share them with the team or move them to another computer (Import). Commit the exported file to the repo to keep it for good.</p>
      <div class="bar"><button class="btn" id="exp" ${notes.length ? "" : "disabled"}>Export all (JSON)</button>
      <label class="btn ghost">Import<input type="file" id="imp" accept=".json" hidden></label></div>
      ${notes.length ? `<table><tr><th>race</th><th>tags</th><th>note</th><th>saved</th></tr>${notes.map((n) => `<tr class="click" data-id="${esc(n.id)}">
        <td>${byId[n.id] ? tag(byId[n.id].mode) + " " + esc(name(byId[n.id])) : esc(n.id)}<br><span class="hint">${esc(n.id)}</span></td>
        <td>${esc(n.tags)}</td><td>${esc(n.text).replace(/\n/g, "<br>")}</td><td class="hint">${esc(String(n.saved || "").slice(0, 16).replace("T", " "))}</td></tr>`).join("")}</table>`
      : `<p class="card">No notes yet. Open a race and write what you learned in “My notes”.</p>`}`;
    document.getElementById("exp").onclick = () => download(`race-notes-${new Date().toISOString().slice(0, 10)}.json`, allNotes());
    document.getElementById("imp").onchange = async (e) => {
      const list = JSON.parse(await e.target.files[0].text());
      list.forEach((n) => n.id && localStorage.setItem(NOTE + n.id, JSON.stringify({ text: n.text || "", tags: n.tags || "", saved: n.saved || new Date().toISOString() })));
      render();
    };
    document.querySelectorAll("tr.click").forEach((tr) => tr.onclick = () => (location.href = `race.html?id=${encodeURIComponent(tr.dataset.id)}`));
  };
  render();
}

({ races: racesPage, race: racePage, compare: comparePage, notes: notesPage }[page] || racesPage)()
  .catch((err) => (app.innerHTML = `<p class="card">Could not load the data (${esc(err.message)}).</p>`));

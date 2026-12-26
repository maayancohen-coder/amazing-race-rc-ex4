// Amazing Race web app (Issue #17) - plain JavaScript, no libraries: works offline on the car's WiFi.
"use strict";

const $ = (id) => document.getElementById(id);
const api = async (path, options = {}) => {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
};
const fmt = (v, d = 1) => (v === null || v === undefined || v === "" || Number.isNaN(+v)) ? "–" : (+v).toFixed(d);

const state = { vehicle: "sim", style: "class_mat", car: "real", mode: "racing", options: null, status: {}, telemetry: null,
                history: [], ws: null };

// ------------------------------------------------------------------------------------------- tabs
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (name === "races") loadRaces();
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

// ------------------------------------------------------------------------------------------- Race tab
function chips(el, values, current, onPick) {
  el.innerHTML = "";
  values.forEach((v) => {
    const b = document.createElement("button");
    b.textContent = v.replace("_", " ");
    b.classList.toggle("active", v === current);
    b.addEventListener("click", () => { el.querySelectorAll("button").forEach((x) => x.classList.remove("active"));
                                        b.classList.add("active"); onPick(v); });
    el.appendChild(b);
  });
}

function applyProfile() {
  // the simulated real car is driven with the real car's own settings
  const p = state.options.profiles[state.vehicle === "sim" && state.car === "real" ? "real" : state.vehicle];
  state.mode = p.mode || "racing";
  chips($("mode"), state.options.driving_modes, state.mode, (v) => (state.mode = v));
  $("top_speed").value = p.top_speed; $("corner_speed").value = p.corner_speed;
  $("top_speed").max = $("corner_speed").max = p.max_speed;
  $("sim-options").classList.toggle("hidden", state.vehicle !== "sim");
  $("vehicle-hint").textContent = state.vehicle === "sim"
    ? "Simulator: safe, starts driving at once."
    : `REAL CAR: preflight checklist first; the car stays PAUSED until you press DRIVE. Safe defaults: top ${p.top_speed}%, corner ${p.corner_speed}%.`;
  document.querySelectorAll("#vehicle button").forEach((b) => b.classList.toggle("active", b.dataset.value === state.vehicle));
}

function setVehicle(v) {
  if (state.status.running) return;
  state.vehicle = v;
  $("real-confirm").classList.add("hidden");
  applyProfile();
}

$("vehicle").addEventListener("click", (e) => {
  const v = e.target.dataset.value;
  if (!v || state.status.running) return;
  if (v === "real" && state.vehicle !== "real") $("real-confirm").classList.remove("hidden");   // needs a hold
  else setVehicle(v);
});
$("cancel-real").addEventListener("click", () => $("real-confirm").classList.add("hidden"));

// hold-to-confirm: switching to the real car takes a deliberate 1-second press
(function holdButton() {
  const btn = $("hold-real"), fill = btn.querySelector(".fill");
  let start = null, raf = null;
  const tick = (t) => {
    const p = Math.min(1, (t - start) / 1000);
    fill.style.width = `${p * 100}%`;
    if (p >= 1) { stop(); setVehicle("real"); if (navigator.vibrate) navigator.vibrate(60); return; }
    raf = requestAnimationFrame(tick);
  };
  const begin = (e) => { e.preventDefault(); start = performance.now(); raf = requestAnimationFrame(tick); };
  const stop = () => { cancelAnimationFrame(raf); fill.style.width = "0"; start = null; };
  ["pointerdown"].forEach((ev) => btn.addEventListener(ev, begin));
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) => btn.addEventListener(ev, stop));
})();

$("start").addEventListener("click", async () => {
  const body = { vehicle: state.vehicle, mode: state.mode, record: $("record").checked,
                 top_speed: $("top_speed").value, corner_speed: $("corner_speed").value,
                 seconds: $("seconds").value };
  if (state.vehicle === "sim") Object.assign(body, { track: $("track").value, style: state.style, car: state.car,
                                                     obstacles: $("obstacles").checked, laps: $("laps").value });
  try {
    $("start").disabled = true;
    state.history = []; state.telemetry = null; $("tiles").innerHTML = "";
    await api("/api/race/start", { method: "POST", body: JSON.stringify(body) });
    showTab("live");
  } catch (err) { $("start-hint").textContent = err.message; }
  finally { $("start").disabled = false; }
});

// ------------------------------------------------------------------------------------------- Live tab
const command = (name) => api(`/api/race/${name}`, { method: "POST" }).catch((e) => addLocalMessage(e.message));
// two buttons, never one toggle: a tap meant as PAUSE must never arm the car because the telemetry was stale.
// DRIVE goes over the live connection: this page then is the real car's dead-man (its pings keep it driving).
$("arm").addEventListener("click", () => {
  if (state.ws && state.ws.readyState === 1) state.ws.send("drive");
  else addLocalMessage("no live connection – cannot DRIVE");
});
$("pause").addEventListener("click", () => command("pause"));
$("faster").addEventListener("click", () => command("faster"));
$("slower").addEventListener("click", () => command("slower"));
$("reset").addEventListener("click", () => command("reset"));
$("end").addEventListener("click", () => { if (confirm("End the race? The car stops and the recording is saved.")) command("stop"); });
$("estop").addEventListener("click", () => {
  // two paths at once: the live connection and a normal request
  if (state.ws && state.ws.readyState === 1) state.ws.send("estop");
  command("pause");
  if (navigator.vibrate) navigator.vibrate([80, 40, 80]);
});

let localMessages = [];
function addLocalMessage(text) { localMessages = [...localMessages, { level: "error", text }].slice(-3); renderMessages(); }

function renderMessages() {
  const all = [...(state.status.messages || []).slice(-4), ...localMessages];
  $("messages").innerHTML = all.map((m) => `<div class="${m.level}">${escapeHtml(m.text)}</div>`).join("");
}
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function renderStatus() {
  const s = state.status, running = !!s.running;
  const badge = $("badge");
  badge.className = `badge ${running ? s.mode : "idle"}`;
  badge.textContent = running ? (s.mode === "real" ? "REAL CAR" : "SIMULATOR") : "IDLE";
  $("estop-bar").classList.toggle("hidden", !running);
  $("no-video").classList.toggle("hidden", running && !!state.telemetry);
  $("start").disabled = running;
  $("start-hint").textContent = running ? "A race is running – end it before starting another (or switching vehicle)." : "";
  document.querySelectorAll("#vehicle button").forEach((b) => (b.disabled = running));
  ["arm", "pause", "faster", "slower", "reset", "end"].forEach((id) => ($(id).disabled = !running));
  document.querySelectorAll(".sim-only").forEach((el) => el.classList.toggle("hidden", s.mode !== "sim"));
  const checks = s.preflight || [];
  $("preflight").classList.toggle("hidden", !checks.length || s.mode !== "real");
  $("checks").innerHTML = checks.map((c) =>
    `<li class="${c.ok ? "ok" : c.critical ? "fail" : "warn"}">${escapeHtml(c.name)}: ${escapeHtml(c.detail)}</li>`).join("");
  renderMessages();
}

function tile(k, v, cls = "") { return `<div class="tile ${cls}"><div class="k">${k}</div><div class="v">${escapeHtml(v)}</div></div>`; }

function renderTelemetry(t) {
  const armed = !!t.armed;
  $("arm").classList.toggle("current", armed);
  $("pause").classList.toggle("current", !armed);
  const lost = ["search", "hold", "reverse"].includes(t.state), stopped = ["stop", "e-stop"].includes(t.state);
  const html = [
    tile("State", (t.state || "–").toUpperCase(), stopped ? "red" : lost ? "amber" : ""),
    tile("Wheel", `${fmt(t.wheel, 0)}%`, Math.abs(t.wheel - 50) >= 45 ? "red" : ""),
    tile("Speed", `${fmt(t.speed, 0)}%`),
    tile("Top / corner", `${fmt(t.top_speed, 0)}/${fmt(t.corner_speed, 0)}`),
    tile("Line offset", fmt(t.offset, 2), Math.abs(t.offset) > 0.5 ? "amber" : ""),
    tile("Confidence", fmt(t.confidence, 2), t.confidence < 0.4 ? "amber" : ""),
    tile("FPS", fmt(t.fps, 1)),
    tile("Delay", `${fmt(t.delay_ms, 0)} ms`, t.delay_ms > 250 ? "amber" : ""),
    tile("Sees ahead", `${fmt(t.visible_m, 2)} m`),
  ];
  if (t.lap !== undefined && t.lap !== "") {
    html.push(tile("Lap", `${t.lap}`), tile("Lap time", `${fmt(t.lap_time, 2)} s`),
              tile("Best lap", t.best_lap === "" ? "–" : `${fmt(t.best_lap, 2)} s`),
              tile("Departures", t.departures, t.departures ? "amber" : ""),
              tile("Collisions", t.collisions, t.collisions ? "red" : ""));
  } else {
    html.push(tile("Race time", `${fmt(t.race_time, 1)} s`), tile("Steer / thr.", `${t.steer_byte ?? "–"} / ${t.throttle_byte ?? "–"}`));
  }
  $("tiles").innerHTML = html.join("");
  state.history.push({ t: t.race_time, wheel: t.wheel, speed: t.speed, offset: t.offset });
  const cutoff = t.race_time - 10;
  while (state.history.length && state.history[0].t < cutoff) state.history.shift();
  drawGraph($("graph"), state.history.map((h) => h.t), {
    wheel: state.history.map((h) => h.wheel), speed: state.history.map((h) => h.speed),
    offset: state.history.map((h) => h.offset) });
}

// one graph for live and debrief: wheel / speed in %, offset (-1..1) scaled to the same axis
function drawGraph(canvas, times, series, cursor = null, events = []) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight || 160;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  if (!times.length) return;
  const t0 = times[0], t1 = Math.max(times[times.length - 1], t0 + 1e-3);
  const x = (t) => ((t - t0) / (t1 - t0)) * (w - 8) + 4;
  const y = (v) => h - 6 - ((v + 0) / 100) * (h - 12);
  g.strokeStyle = "#1f2b24"; g.lineWidth = 1;
  [0, 50, 100].forEach((v) => { g.beginPath(); g.moveTo(0, y(v)); g.lineTo(w, y(v)); g.stroke(); });
  g.fillStyle = "#7d8f84"; g.font = "10px system-ui";
  g.fillText("100", 4, y(100) + 10); g.fillText("50", 4, y(50) - 2);
  events.forEach((e) => { g.strokeStyle = "rgba(255,190,0,.55)"; g.beginPath(); g.moveTo(x(e.t), 0); g.lineTo(x(e.t), h); g.stroke(); });
  const line = (vals, color, map = (v) => v) => {
    g.strokeStyle = color; g.lineWidth = 1.6; g.beginPath();
    let started = false;
    vals.forEach((v, i) => { if (v === null || v === "" || Number.isNaN(+v)) return;
      const px = x(times[i]), py = y(map(+v));
      if (!started) { g.moveTo(px, py); started = true; } else g.lineTo(px, py); });
    g.stroke();
  };
  line(series.speed, "#00dcff");
  line(series.wheel, "#5aff78");
  line(series.offset, "#ff4bd8", (v) => 50 + v * 50);
  if (cursor !== null) { g.strokeStyle = "#fff"; g.lineWidth = 1; g.beginPath(); g.moveTo(x(cursor), 0); g.lineTo(x(cursor), h); g.stroke(); }
}

// ------------------------------------------------------------------------------------------- live connection
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  state.ws = ws;
  let pinger = null;
  // pings only while the page is on screen: a locked phone or a hidden tab lets the dead-man pause the car
  const ping = () => ws.readyState === 1 && document.visibilityState === "visible" && ws.send("ping");
  ws.onopen = () => { pinger = setInterval(ping, (state.options && state.options.ping_ms) || 100); };
  ws.onmessage = (msg) => {
    const data = JSON.parse(msg.data);
    const wasRunning = state.status.running;
    state.status = data.status;
    if (data.telemetry) { state.telemetry = data.telemetry; renderTelemetry(data.telemetry); }
    if (state.status.running && !wasRunning) { state.history = []; $("tiles").innerHTML = ""; startVideo(); }
    if (!state.status.running) state.telemetry = null;
    renderStatus();
  };
  ws.onclose = () => { clearInterval(pinger); setTimeout(connect, 800); };
}

// MJPEG stream; if the browser stops it, fall back to single frames
function startVideo() {
  const img = $("video");
  img.onerror = () => { img.onerror = null; pollFrames(); };
  img.src = `/video.mjpg?t=${Date.now()}`;
}
function pollFrames() {
  if (!state.status.running) return;
  const img = $("video");
  img.onload = img.onerror = () => setTimeout(pollFrames, 60);
  img.src = `/api/live.jpg?t=${Date.now()}`;
}

// ------------------------------------------------------------------------------------------- Races + Debrief
async function loadRaces() {
  $("debrief").classList.add("hidden"); $("race-list").classList.remove("hidden");
  const races = await api("/api/races").catch(() => []);
  $("race-list").innerHTML = races.length ? "" : `<p class="hint">No recorded races yet. Turn on “Record the race” before Start.</p>`;
  races.forEach((r) => {
    const s = r.summary || {};
    const b = document.createElement("button");
    b.className = "race card";
    const name = r.track ? `${r.track} · ${r.style}` : r.id;
    const when = new Date(r.started).toLocaleString([], { dateStyle: "short", timeStyle: "short" });
    const mode = escapeHtml(String(r.mode || ""));
    b.innerHTML = `<span class="m ${mode}">${mode.toUpperCase()}</span><span class="name">${escapeHtml(name)}</span>
      <span class="cloud">${r.synced ? "☁ synced" : ""}</span>
      <span class="meta">${escapeHtml(when)} · ${fmt(s.duration_s, 0)} s${s.laps !== undefined ? ` · ${escapeHtml(s.laps)} laps` : ""} · ${escapeHtml(s.violations ?? 0)} viol. · lost ${fmt(s.lost_percent, 0)}%</span>`;
    b.addEventListener("click", () => openDebrief(r.id));
    $("race-list").appendChild(b);
  });
}

const debrief = { race: null, frame: 0, playing: false, timer: null };

async function openDebrief(id) {
  const race = await api(`/api/races/${encodeURIComponent(id)}`);
  Object.assign(debrief, { race, frame: 0 });
  $("race-list").classList.add("hidden"); $("debrief").classList.remove("hidden");
  $("d-title").textContent = `${String(race.mode || "").toUpperCase()} · ${race.track ? race.track + " · " + race.style : race.id}`;
  const n = (race.telemetry.frame || []).length;
  $("d-seek").max = Math.max(0, n - 1);
  $("d-frame").classList.toggle("hidden", !race.has_video);
  const events = race.events || [];
  $("d-events").innerHTML = events.length ? events.map((e, i) =>
    `<li data-frame="${e.frame}"><b>${escapeHtml(e.event)}</b> ${fmt(e.time, 2)} s · ${escapeHtml(e.detail || "")}</li>`).join("")
    : `<li class="hint">No events.</li>`;
  $("d-events").querySelectorAll("li[data-frame]").forEach((li) => li.addEventListener("click", () => seek(+li.dataset.frame)));
  const s = race.summary || {};
  const keys = ["duration_s", "fps", "laps", "mean_speed", "violations", "line_lost", "lost_percent", "longest_loss_s",
                "wheel_full_lock", "stops", "mean_process_ms", "mean_delay_ms"];
  $("d-summary").innerHTML = keys.filter((k) => s[k] !== undefined).map((k) => `<dt>${k.replace(/_/g, " ")}</dt><dd>${escapeHtml(s[k])}</dd>`).join("");
  $("d-sync").disabled = !state.options.cloud.enabled;
  $("d-sync-state").textContent = race.synced ? "already in the cloud" : (state.options.cloud.enabled ? "" : state.options.cloud.error);
  seek(0);
}

function seek(i) {
  const tel = debrief.race.telemetry, n = (tel.frame || []).length;
  debrief.frame = Math.max(0, Math.min(n - 1, i));
  $("d-seek").value = debrief.frame;
  if (debrief.race.has_video) $("d-frame").src = `/api/races/${encodeURIComponent(debrief.race.id)}/frame/${debrief.frame}.jpg`;
  const at = (k) => (tel[k] ? tel[k][debrief.frame] : undefined);
  const tiles = [tile("Time", `${fmt(at("time"), 2)} s`), tile("Frame", debrief.frame), tile("State", String(at("state") || "–").toUpperCase()),
                 tile("Wheel", `${fmt(at("wheel"), 0)}%`), tile("Speed", `${fmt(at("speed"), 0)}%`),
                 tile("Offset", fmt(at("offset"), 2)), tile("Confidence", fmt(at("confidence"), 2))];
  if (tel.delay_ms) tiles.push(tile("Delay", `${fmt(at("delay_ms"), 0)} ms`));
  if (tel.lap && at("lap") !== null && at("lap") !== undefined) tiles.push(tile("Lap", at("lap")));
  if (at("violation")) tiles.push(tile("Violation", at("violation"), "red"));
  $("d-tiles").innerHTML = tiles.join("");
  drawGraph($("d-graph"), tel.time || [], tel, at("time"),
            (debrief.race.events || []).map((e) => ({ t: +e.time })));
}

$("d-seek").addEventListener("input", (e) => { pause(); seek(+e.target.value); });
$("d-prev").addEventListener("click", () => { pause(); seek(debrief.frame - 1); });
$("d-next").addEventListener("click", () => { pause(); seek(debrief.frame + 1); });
$("back").addEventListener("click", () => { pause(); loadRaces(); });
$("d-play").addEventListener("click", () => (debrief.playing ? pause() : play()));
function play() {
  debrief.playing = true; $("d-play").textContent = "PAUSE";
  const step = () => {
    if (!debrief.playing) return;
    const tel = debrief.race.telemetry, i = debrief.frame;
    if (i >= tel.frame.length - 1) return pause();
    const dt = ((tel.time[i + 1] - tel.time[i]) || 0.04) * 1000 / +$("d-speed").value;
    const img = $("d-frame"), started = performance.now();
    const next = () => { debrief.timer = setTimeout(step, Math.max(0, dt - (performance.now() - started))); };
    seek(i + 1);
    if (debrief.race.has_video) { img.onload = next; img.onerror = next; } else next();
  };
  step();
}
function pause() { debrief.playing = false; clearTimeout(debrief.timer); $("d-play").textContent = "PLAY"; }

$("d-sync").addEventListener("click", async () => {
  $("d-sync-state").textContent = "copying…";
  try { await api(`/api/races/${encodeURIComponent(debrief.race.id)}/sync`, { method: "POST" });
        $("d-sync-state").textContent = "copied to the cloud ✓"; }
  catch (err) { $("d-sync-state").textContent = err.message; }
});

// ------------------------------------------------------------------------------------------- start
(async function init() {
  state.options = await api("/api/options");
  $("track").innerHTML = state.options.tracks.map((t) => `<option>${t}</option>`).join("");
  if (state.options.tracks.includes("class_mat")) $("track").value = "class_mat";
  chips($("car"), ["real", "ideal"], state.car, (v) => { state.car = v; applyProfile(); });
  chips($("style"), state.options.styles, state.style, (v) => (state.style = v));
  applyProfile();
  connect();
})();

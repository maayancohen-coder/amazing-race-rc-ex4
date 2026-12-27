"""Web app: run the simulator and the real car from a phone, with live telemetry and race history (Issue #17).

    python -m web                 # prints the address + a QR code; open it on a phone on the same network

Screens (SRS 5.2): Race (vehicle, track, mode -> Start), Live (video + HUD, telemetry, graphs, STOP),
Races (all recorded races -> Debrief). The race itself runs in its own process (web/worker.py).

Security: anyone on the same WiFi could open the page and drive the car, so every request needs the
session key that is printed (and put in the QR code) when the server starts. The key is kept in a
cookie after the first visit. The key travels in clear text (plain HTTP), so it keeps out other
phones on the WiFi, not someone who sniffs it - see docs/web-app.md.

Dead-man (real car): only the browser that pressed DRIVE (over its live connection) keeps the car
driving. Its pings count, nobody else's; if it disconnects the car is paused at once, if it goes
silent for deadman_s the race process pauses the car.
"""

import asyncio
import json
import multiprocessing as mp
import queue
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from sim.track import STYLES, Track
from src.race import load_profile
from web import races
from web.cloud import CloudSync
from web.worker import run_worker

STATIC = Path(__file__).resolve().parent / "static"
COOKIE = "race_key"
DRIVING_MODES = ["racing", "center", "road"]
COMMANDS = {"arm", "pause", "faster", "slower", "reset", "stop"}
CONFIG = Path(__file__).resolve().parent.parent / "config" / "web.json"
DEFAULTS = {"deadman_s": 0.35, "ping_ms": 100, "telemetry_hz": 15,     # telemetry >= 10 per second (NFR-4)
            "stream_fps": 20, "jpeg_quality": 70, "key_bytes": 16}


def load_settings(path: Path = CONFIG) -> dict:
    """config/web.json over the defaults (NFR-13)."""
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        loaded = {}
    return {**DEFAULTS, **{k: v for k, v in loaded.items() if not k.startswith("_")}}


def race_argv(options: dict) -> list:
    """Turn the form on the phone into src.drive options. Only known values pass (no free text)."""
    if not isinstance(options, dict):
        raise ValueError("the race options must be a JSON object")
    for name in ("vehicle", "mode", "track", "style", "car"):
        if options.get(name) is not None and not isinstance(options[name], str):
            raise ValueError(f"{name} must be text")
    vehicle = options.get("vehicle", "sim")
    if vehicle not in ("sim", "real"):
        raise ValueError("vehicle must be sim or real")
    argv = ["--vehicle", vehicle]
    mode = options.get("mode", "racing")
    if mode not in DRIVING_MODES:
        raise ValueError(f"unknown driving mode {mode}")
    argv += ["--mode", mode]
    if options.get("record", True):
        argv.append("--record")
    profile = load_profile("real" if vehicle == "sim" and options.get("car", "real") != "ideal" else vehicle)
    for key, flag in (("top_speed", "--top-speed"), ("corner_speed", "--corner-speed")):
        if options.get(key) not in (None, ""):
            value = _number(options[key], key)
            if not 5 <= value <= profile["max_speed"]:
                raise ValueError(f"{key} must be 5..{profile['max_speed']:.0f}")
            argv += [flag, f"{value:g}"]
    seconds = _number(options.get("seconds") or 0, "seconds")
    if not 0 <= seconds <= 600:
        raise ValueError("seconds must be 0..600")
    if seconds:
        argv += ["--seconds", f"{seconds:g}"]
    if vehicle == "sim":
        track = options.get("track") or "oval"
        if track not in Track.available():
            raise ValueError(f"unknown track {track}")
        style = options.get("style") or "white"
        if style not in STYLES:
            raise ValueError(f"unknown style {style}")
        argv += ["--track", track, "--style", style, "--headless"]
        car = options.get("car") or "real"
        if car not in ("real", "ideal"):
            raise ValueError("car must be real or ideal")
        argv += ["--car", car]
        if options.get("obstacles"):
            argv.append("--obstacles")
        laps = _number(options.get("laps") or 0, "laps")
        if laps != int(laps):
            raise ValueError("laps must be a whole number")
        laps = int(laps)
        if not 0 <= laps <= 50:
            raise ValueError("laps must be 0..50")
        if laps:
            argv += ["--laps", str(laps)]
    return argv


def _number(value, name) -> float:
    """`value` as a number, or ValueError with a message for the user."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number")
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a number")
    return number


class RaceManager:
    """Starts / stops the race process and keeps its newest frame, telemetry and messages."""

    def __init__(self, cloud: CloudSync = None, auto_sync: bool = True, settings: dict = None):
        """No race is running yet."""
        self.settings = settings or dict(DEFAULTS)
        self.controller = None       # the live connection that pressed DRIVE: the real car's dead-man
        self.ctx = mp.get_context("spawn")          # same behaviour on Windows and Linux
        self.cloud = cloud
        self.auto_sync = auto_sync
        self.proc = None
        self.last_ping = self.ctx.Value("d", 0.0)
        self.lock = threading.Lock()
        self.seq = 0
        self.telemetry, self.jpeg = None, None
        self.status = {"running": False, "mode": None, "phase": "idle", "preflight": None, "messages": [],
                       "last": None}

    # ------------------------------------------------------------------ control
    def start(self, options: dict):
        """Start a race in a process of its own. Only one race can run at a time."""
        argv = race_argv(options)
        with self.lock:
            if self.running:
                raise RuntimeError("a race is already running - stop it first (the vehicle cannot be switched "
                                   "during a race)")
            self.events, self.frames = self.ctx.Queue(), self.ctx.Queue(maxsize=2)
            self.commands, child = self.ctx.Pipe()
            self.last_ping.value = time.time()
            self.proc = self.ctx.Process(target=run_worker, args=(argv, child, self.events, self.frames,
                                                                    self.last_ping, self.settings), daemon=False)
            self.proc.start()
            self.telemetry, self.jpeg, self.controller = None, None, None
            # nothing of the previous race may be shown next to this one
            self.status.update(running=True, mode=argv[1], phase="preflight", preflight=None, messages=[], last=None)
        threading.Thread(target=self._pump, args=(self.proc, self.events, self.frames), daemon=True).start()
        return argv

    def command(self, name: str):
        """Send one of COMMANDS (drive, pause, faster, slower, reset, stop) to the running race."""
        if name not in COMMANDS:
            raise ValueError(name)
        if not self.running:
            raise RuntimeError("no race is running")
        self.commands.send(name)

    def emergency_stop(self):
        """Pause the car (the browser also sends a normal pause request: two paths at once)."""
        if self.running:
            self.commands.send("pause")

    def drive(self, client):
        """DRIVE pressed on a live connection: that connection becomes the dead-man."""
        if not self.running:
            raise RuntimeError("no race is running")
        with self.lock:
            self.controller = client
            self.last_ping.value = time.time()
        self.commands.send("arm")

    def ping(self, client):
        """The phone that pressed DRIVE is still there: the real car may go on."""
        if client is not None and client is self.controller:
            self.last_ping.value = time.time()

    def disconnected(self, client):
        """The operator's live connection closed: pause the real car at once."""
        with self.lock:
            if client is None or client is not self.controller:
                return
            self.controller = None
            self.last_ping.value = 0.0
        if self.running and self.status.get("mode") == "real":
            self.commands.send("pause")

    @property
    def running(self):
        """Is a race running now?"""
        return self.proc is not None and self.proc.is_alive()

    def snapshot(self):
        """(number, telemetry, picture) of the newest frame."""
        return self.seq, self.telemetry, self.jpeg

    # ------------------------------------------------------------------ messages from the race process
    def _message(self, text, level="info"):
        """Add a message for the app's list."""
        self.status["messages"] = (self.status["messages"] + [{"t": time.time(), "level": level, "text": text}])[-20:]

    def _pump(self, proc, events, frames):
        """Thread: take pictures, telemetry and events out of the race's process."""
        while True:
            try:
                telemetry, jpeg = frames.get(timeout=0.05)
                self.telemetry, self.jpeg = telemetry, jpeg
                self.seq += 1
            except queue.Empty:
                pass
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    break
                self._event(event)
            if not proc.is_alive() and events.empty():
                if self.status["phase"] not in ("finished", "error", "refused"):
                    self.status["phase"] = "finished"
                    self._message("race process ended", "warning")
                self.status["running"] = False
                return

    def _event(self, event):
        """Update the status by one event of the race."""
        kind = event.get("type")
        if kind == "preflight":
            self.status["preflight"] = event["checks"]
            if not event["ok"]:
                self.status["phase"] = "refused"
                self._message("preflight failed - the car will not be driven", "error")
        elif kind == "started":
            self.status["phase"] = "running"
            self._message(f"{event['mode'].upper()} race started" + ("" if event["armed"] else " - PAUSED, press START"))
        elif kind in ("warning", "error"):
            if kind == "error":
                self.status["phase"] = "error"
            self._message(event["message"], kind)
        elif kind == "finished":
            self.status["phase"] = "finished"
            self.status["last"] = {"dir": event.get("dir"), "reason": event.get("reason"),
                                   "summary": event.get("summary", [])}
            self._message(f"race ended: {event.get('reason')}")
            if event.get("dir") and self.cloud is not None and self.cloud.enabled and self.auto_sync:
                threading.Thread(target=self._sync, args=(Path(event["dir"]).name,), daemon=True).start()

    def _sync(self, race_id):
        """Copy a finished race to the cloud."""
        try:
            self.cloud.upload(race_id)
            self._message(f"{race_id} copied to the cloud")
        except Exception as error:
            self._message(f"cloud copy failed: {error}", "warning")

    def shutdown(self):
        """The server stops: stop the race first, so the car does not drive on."""
        if self.running:
            self.commands.send("stop")
            self.proc.join(timeout=5)
            if self.proc.is_alive():
                self.proc.terminate()


# ---------------------------------------------------------------------------------------------- app
def create_app(key: str = None, cloud: CloudSync = None, auto_sync: bool = True, settings: dict = None) -> FastAPI:
    """key=None makes a random session key; key="" turns the key check off (tests only)."""
    settings = load_settings() if settings is None else {**DEFAULTS, **settings}
    key = secrets.token_urlsafe(int(settings["key_bytes"])) if key is None else key
    manager = RaceManager(cloud, auto_sync, settings)
    frames = races.FrameReader()
    @asynccontextmanager
    async def lifespan(_app):
        yield
        manager.shutdown()           # Ctrl+C: a running race is stopped and saved first

    # no /docs, /redoc, /openapi.json: they would describe the API to anyone on the WiFi without the key
    app = FastAPI(title="Amazing Race", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.key, app.state.manager, app.state.cloud = key, manager, cloud

    def allowed(request) -> bool:
        """Did this phone open the link with the right key?"""
        if not key:
            return True
        given = request.cookies.get(COOKIE) or request.query_params.get("key") or request.headers.get("x-race-key")
        return given is not None and secrets.compare_digest(given, key)

    @app.middleware("http")
    async def check_key(request: Request, call_next):
        """Every request to the API or the video needs the key of this session."""
        path = request.url.path
        if path.startswith(("/api", "/video")) and not allowed(request):
            return JSONResponse({"detail": "open the link or QR code shown on the laptop"}, status_code=401)
        return await call_next(request)

    @app.get("/")
    def index(request: Request):
        """The app. The first visit brings the key in the link; it is moved into a cookie."""
        given = request.query_params.get("key")
        if given is not None:
            if key and not secrets.compare_digest(given, key):
                return HTMLResponse("<h2>Wrong key - scan the QR code on the laptop again.</h2>", status_code=401)
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(COOKIE, given, httponly=True, samesite="strict")
            return response
        if not allowed(request):
            return HTMLResponse((STATIC / "locked.html").read_text(encoding="utf-8"), status_code=401)
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # ---------------------------------------------------------------- race control
    @app.get("/api/options")
    def options():
        """What the user can choose from: tracks, colors, driving modes and the speed limits."""
        return {"tracks": Track.available(), "styles": sorted(STYLES), "driving_modes": DRIVING_MODES,
                "profiles": {m: load_profile(m) for m in ("sim", "real")},
                "cloud": {"enabled": bool(cloud and cloud.enabled), "error": cloud.error if cloud else "off"},
                "ping_ms": settings["ping_ms"]}

    @app.post("/api/race/start")
    async def start(request: Request):
        """Start a race with the choices of the app."""
        try:
            options = await request.json()
        except ValueError:
            raise HTTPException(400, "the race options must be JSON")
        try:
            argv = manager.start(options)
        except ValueError as error:
            raise HTTPException(400, str(error))
        except RuntimeError as error:
            raise HTTPException(409, str(error))
        return {"ok": True, "argv": argv}

    @app.post("/api/race/{name}")
    def command(name: str):
        """Pause, speed, reset or stop the running race."""
        if name == "arm" and manager.running and manager.status.get("mode") == "real":
            # the real car is armed only over a live connection, which then is its dead-man
            raise HTTPException(409, "press DRIVE on the Live screen (needs the live connection)")
        try:
            manager.command(name)
        except ValueError:
            raise HTTPException(404, f"unknown command {name}")
        except RuntimeError as error:
            raise HTTPException(409, str(error))
        return {"ok": True}

    @app.get("/api/race/status")
    def status():
        return {**manager.status, "running": manager.running}

    @app.websocket("/ws")
    async def live(ws: WebSocket):
        """Telemetry to the phone (telemetry_hz); DRIVE, pings and E-STOP from the phone."""
        given = ws.cookies.get(COOKIE) or ws.query_params.get("key") or ws.headers.get("x-race-key")
        if key and not (given and secrets.compare_digest(given, key)):
            await ws.close(code=4401)
            return
        await ws.accept()
        client = object()            # identifies this connection (the dead-man is one connection)

        async def receive():
            while True:
                message = await ws.receive_text()
                if message == "ping":
                    manager.ping(client)
                elif message == "estop":
                    manager.emergency_stop()
                elif message == "drive":
                    try:
                        manager.drive(client)
                    except RuntimeError:
                        pass

        receiver = asyncio.create_task(receive())
        last = -1
        try:
            while not receiver.done():
                seq, telemetry, _ = manager.snapshot()
                payload = {"status": {**manager.status, "running": manager.running}}
                if seq != last and telemetry is not None:
                    payload["telemetry"], last = telemetry, seq
                await ws.send_text(json.dumps(payload, default=str))
                await asyncio.sleep(1 / settings["telemetry_hz"])
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            receiver.cancel()
            manager.disconnected(client)

    @app.get("/video.mjpg")
    async def video(request: Request):
        async def stream():
            last = -1
            while not await request.is_disconnected():
                seq, _, jpeg = manager.snapshot()
                if seq != last and jpeg:
                    last = seq
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n"
                await asyncio.sleep(0.02)
        return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/live.jpg")
    def live_frame():
        _, _, jpeg = manager.snapshot()
        if not jpeg:
            raise HTTPException(404, "no frame yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ---------------------------------------------------------------- races / debrief
    @app.get("/api/races")
    def race_list():
        return races.list_races()

    def _race(call, *args):
        try:
            return call(*args)
        except ValueError:
            raise HTTPException(400, "bad race id")
        except FileNotFoundError:
            raise HTTPException(404, "race not found")

    @app.get("/api/races/{race_id}")
    def race_details(race_id: str):
        return _race(races.details, race_id)

    @app.get("/api/races/{race_id}/frame/{index}.jpg")
    def race_frame(race_id: str, index: int):
        return Response(_race(frames.jpeg, race_id, index), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/races/{race_id}/sync")
    def race_sync(race_id: str):
        if not (cloud and cloud.enabled):
            raise HTTPException(409, cloud.error if cloud else "cloud copy is off")
        try:
            return _race(cloud.upload, race_id)
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(502, f"cloud copy failed: {error}")

    return app

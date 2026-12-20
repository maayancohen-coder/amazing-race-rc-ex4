# Web App – run the simulator and the real car from a phone (Issue #17)

## Start

```bash
pip install -r requirements.txt
python -m web
```

The laptop prints an address and a QR code, for example `http://192.168.1.20:8000/?key=Ab3xY9`.
Scan it with a phone on the **same network** as the laptop. On the real car this means: the laptop
and the phone both join the car's WiFi. The page needs no internet, so it also works on the car's WiFi.

The `key` in the link is a new random key every time the server starts. Without it the page does not
open: anyone else on the same WiFi could otherwise drive the car. After the first visit the phone
keeps the key in a cookie. (`python -m web --no-key` turns this off – only on a private network.)

## Screens

| Screen | What you do there |
|---|---|
| **Race** | Choose **SIMULATOR** or **REAL CAR**, the track, colors, obstacles, laps, driving mode, speeds, recording → **START** (1 tap with the defaults). |
| **Live** | Video with the HUD, telemetry tiles, graphs of the last 10 s, DRIVE / PAUSE, ±5 % speed, RESET (simulator), END RACE. The red **EMERGENCY STOP** bar is always at the bottom while a race runs. |
| **Races** | Every recorded race in `results/` (simulator and real car, also the ones driven from the command line). Tap one for the **Debrief**: frame-by-frame replay synchronized with the telemetry graph, events on the timeline and in a list (tap to jump), summary, **Copy to cloud**. |

## Simulator or real car

- **SIMULATOR** is the default and starts driving at once.
- **REAL CAR** must be held for one second to select (no accidental taps). The race then runs a
  **preflight checklist** (video arriving, video rate, camera delay measured) and refuses to start if a
  critical check fails. The car stays **PAUSED** until you press **DRIVE**.
- The vehicle cannot be changed while a race is running: end the race first.
- The badge at the top always shows **SIMULATOR** (green) or **REAL CAR** (red).

## Safety (NFR-11)

The race runs in its own process (`web/worker.py`), not in the web server:

| What happens | Result |
|---|---|
| The phone's page closes, freezes or loses WiFi | Simulator: keeps driving. **Real car: paused within 0.6 s** (the page sends a "ping" every 0.15 s – a dead-man switch). DRIVE does not work without a live connection. |
| EMERGENCY STOP | Sent on two paths at once (the live connection and a normal request); the car stops at once. |
| The web server is stopped (Ctrl+C) or crashes | The race process stops the vehicle and saves the recording. |
| The race process crashes | The car stops by itself: it gets no more commands (`CarLink` heartbeat, 0.5 s). |

## Cloud copy (Firebase, optional)

`results/` on the laptop is the source of truth – everything works without the cloud. The cloud copy
keeps the small part of each race (race info, summary, events, telemetry reduced to at most 600 rows)
in **Firestore**, so races can be compared from anywhere. Videos stay on the laptop.

Turn it on once:

1. Open <https://console.firebase.google.com> → **Create a project** (Google Analytics is not needed).
2. In the left menu: **Build → Firestore Database → Create database**. Choose a location in Europe and
   **production mode** (nobody can read or write from outside; the laptop uses an admin key).
3. **Project settings** (gear icon) → **Service accounts** → **Generate new private key** → a JSON file downloads.
4. Rename it to `firebase-key.json` and move it to the `config/` folder of this repository.
   **Never commit it** – it gives full access to the project and the repository is public.
   It is already in `.gitignore`; check with `git status` that it does not appear.
5. `pip install firebase-admin`
6. Restart `python -m web`. The laptop prints `Cloud copy: ON (Firebase)`.

Every recorded race is then copied automatically when it ends (`config/web.json` → `"auto_sync"`),
and older races can be copied from their Debrief with **Copy to cloud**. A copied race shows
"☁ synced" in the list. In the Firebase console: **Firestore Database → races**.

The key file can also be somewhere else: set the environment variable `FIREBASE_CREDENTIALS` to its path.

## For developers

| File | Role |
|---|---|
| `web/server.py` | FastAPI app: pages, REST API, `/ws` (telemetry 15×/s + pings), `/video.mjpg` |
| `web/worker.py` | the race process: `src.drive` vehicle + `src.race.Race`, commands in, frames out |
| `web/races.py` | recorded races: list, details, frames of `overlay.mp4` for the replay |
| `web/cloud.py` | optional Firestore copy |
| `web/static/` | the page (plain HTML/CSS/JavaScript – no libraries, works offline) |

API: `GET /api/options`, `POST /api/race/start` (JSON form), `POST /api/race/{arm|pause|faster|slower|reset|stop}`,
`GET /api/race/status`, `GET /api/races`, `GET /api/races/{id}`, `GET /api/races/{id}/frame/{n}.jpg`,
`POST /api/races/{id}/sync`. Every request needs the key (cookie `race_key`, header `X-Race-Key`, or `?key=`).

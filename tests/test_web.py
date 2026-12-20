"""Tests for the web app (Issue #17): access key, race control, races list, debrief, cloud copy."""

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from web import races
from web.cloud import CloudSync
from web.server import create_app, race_argv

KEY = "test-key"


@pytest.fixture()
def client():
    app = create_app(key=KEY)
    with TestClient(app) as c:
        c.headers["x-race-key"] = KEY
        yield c
    app.state.manager.shutdown()


@pytest.fixture()
def recorded(tmp_path):
    """One short recorded simulator race in a temporary results folder."""
    from src.controller import ControllerConfig
    from src.race import Race
    from src.vehicle import SimOptions, SimVehicle
    race = Race(SimVehicle(SimOptions(track="oval")), ControllerConfig(), record=True, results_dir=tmp_path,
                results_prefix="sim_oval_white")
    for _ in range(40):
        race.step()
    race.close()
    return tmp_path, next(tmp_path.iterdir()).name


def test_every_request_needs_the_key():
    with TestClient(create_app(key=KEY)) as c:
        assert c.get("/api/options").status_code == 401
        assert c.get("/api/options", headers={"x-race-key": "wrong"}).status_code == 401
        assert c.get("/").status_code == 401                       # the "scan the QR code" page
        r = c.get(f"/?key={KEY}", follow_redirects=False)          # the QR link sets the cookie
        assert r.status_code == 303 and "race_key" in r.headers["set-cookie"]
        assert c.get("/api/options").status_code == 200            # the cookie now opens the API


def test_options(client):
    data = client.get("/api/options").json()
    assert "oval" in data["tracks"] and data["profiles"]["real"]["starts_armed"] is False


def test_form_values_are_checked():
    assert race_argv({"vehicle": "sim", "track": "oval"})[:2] == ["--vehicle", "sim"]
    assert "--track" not in race_argv({"vehicle": "real"})                # simulator options never go to the car
    for bad in ({"vehicle": "tank"}, {"vehicle": "sim", "track": "../../x"}, {"vehicle": "sim", "style": "rm -rf"},
                {"vehicle": "real", "top_speed": 500}, {"vehicle": "sim", "laps": 999}, {"mode": "crazy"}):
        with pytest.raises(ValueError):
            race_argv(bad)


def test_simulator_race_from_start_to_end(client):
    r = client.post("/api/race/start", json={"vehicle": "sim", "track": "oval", "record": False})
    assert r.status_code == 200
    # the vehicle cannot be switched while a race runs
    assert client.post("/api/race/start", json={"vehicle": "real"}).status_code == 409
    deadline = time.time() + 30
    while time.time() < deadline and client.app.state.manager.telemetry is None:
        time.sleep(0.1)
    telemetry = client.app.state.manager.telemetry
    assert telemetry is not None and telemetry["mode"] == "sim"
    assert client.get("/api/live.jpg").headers["content-type"] == "image/jpeg"
    assert client.post("/api/race/pause").status_code == 200
    assert client.post("/api/race/stop").status_code == 200
    deadline = time.time() + 15
    while time.time() < deadline and client.app.state.manager.running:
        time.sleep(0.1)
    status = client.get("/api/race/status").json()
    assert not status["running"] and status["phase"] == "finished"


def test_websocket_sends_telemetry_at_least_10_times_a_second(client):
    client.post("/api/race/start", json={"vehicle": "sim", "track": "oval", "record": False})
    with client.websocket_connect("/ws") as ws:
        ws.send_text("ping")
        start, count = time.time(), 0
        while time.time() - start < 1.5:
            ws.receive_json()
            count += 1
    assert count / 1.5 >= 10
    client.post("/api/race/stop")


def test_commands_without_a_race(client):
    assert client.post("/api/race/arm").status_code == 409
    assert client.post("/api/race/selfdestruct").status_code == 404


def test_races_list_and_debrief(recorded, monkeypatch):
    root, race_id = recorded
    monkeypatch.setattr(races, "RESULTS", root)
    with TestClient(create_app(key="")) as c:
        listed = c.get("/api/races").json()
        assert listed[0]["id"] == race_id and listed[0]["mode"] == "sim" and listed[0]["track"] == "oval"
        details = c.get(f"/api/races/{race_id}").json()
        assert len(details["telemetry"]["wheel"]) == 40
        frame = c.get(f"/api/races/{race_id}/frame/10.jpg")
        assert frame.status_code == 200 and frame.content[:2] == b"\xff\xd8"
        assert c.get("/api/races/nope").status_code == 404


def test_race_ids_cannot_leave_the_results_folder(recorded):
    root, _ = recorded
    for bad in ("..", "../etc", "a/b", "", "x;rm"):
        with pytest.raises((ValueError, FileNotFoundError)):
            races.race_dir(bad, root)


class FakeFirestore:
    def __init__(self):
        self.saved = {}

    def collection(self, name):
        store = self

        class Collection:
            def document(self, doc_id):
                class Doc:
                    def set(self, data):
                        json.dumps(data)                      # must be plain JSON-like data
                        store.saved[(name, doc_id)] = data
                return Doc()
        return Collection()


def test_cloud_copy(recorded):
    root, race_id = recorded
    fake = FakeFirestore()
    cloud = CloudSync(client=fake)
    receipt = cloud.upload(race_id, root)
    doc = fake.saved[("races", race_id)]
    assert doc["info"]["mode"] == "sim" and doc["summary"]["frames"] == 40
    assert len(doc["telemetry"]["wheel"]) <= 600
    assert len(json.dumps(doc)) < 1_000_000                   # one Firestore document is at most 1 MB
    assert (root / race_id / "cloud.json").exists() and receipt["collection"] == "races"


def test_cloud_is_off_without_a_key(tmp_path):
    cloud = CloudSync(credentials=str(tmp_path / "missing.json"))
    assert not cloud.enabled and "no key file" in cloud.error
    with pytest.raises(RuntimeError):
        cloud.upload("anything")

"""Tests for track validation, saving, the track editor and the track menu."""

import json

import cv2
import numpy as np
import pytest

import sim.track as track_module
from sim.menu import NEW_TRACK, TrackMenu
from sim.track import Track
from sim.track_editor import PPM, TrackEditor, to_px


@pytest.mark.parametrize("name", Track.available())
def test_every_track_in_the_folder_is_valid(name):
    track = Track.load(name)
    if track.photo:
        return                        # a real mat, copied from a photo: the design rules are for new tracks
    assert Track.validate_points(track.points, track.width) == []


def test_validation_explains_problems():
    assert "at least" in Track.validate_points([[0, 0], [1, 0], [1, 1]])[0]
    problems = Track.validate_points([[0, 0], [0.5, 0], [0.5, 0.3], [0, 0.3]])
    assert any("tight" in p for p in problems)
    assert any("too close" in p for p in problems)


def test_save_and_load(tmp_path, monkeypatch):
    points = Track.load("oval").points
    monkeypatch.setattr(track_module, "TRACKS_DIR", tmp_path)
    Track("mine", 0.30, points).save(points=points, obstacles=[{"at": 0.5, "offset": 0.05, "size": 0.04}])
    data = json.loads((tmp_path / "mine.json").read_text(encoding="utf-8"))
    assert data["name"] == "mine" and len(data["points"]) == len(points)
    loaded = Track.load(str(tmp_path / "mine.json"))
    assert len(loaded.obstacles) == 1


def click(editor, x, y, event=cv2.EVENT_LBUTTONDOWN):
    u, v = to_px(x, y)
    editor.on_mouse(event, u, v, 0, None)
    if event == cv2.EVENT_LBUTTONDOWN:
        editor.on_mouse(cv2.EVENT_LBUTTONUP, u, v, 0, None)


def test_editor_builds_a_valid_track_by_clicking():
    editor = TrackEditor("test")
    for x, y in Track.load("oval").points:
        click(editor, x + 0.8, y + 0.8)
    assert len(editor.points) == len(Track.load("oval").points)
    assert Track.validate_points(editor.points) == []
    assert editor.draw().shape[2] == 3


def test_editor_drag_delete_and_undo():
    editor = TrackEditor("test", [[1, 1], [2, 1], [2, 2], [1, 2]])
    u, v = to_px(2, 2)
    editor.on_mouse(cv2.EVENT_LBUTTONDOWN, u, v, 0, None)            # grab point 3
    editor.on_mouse(cv2.EVENT_MOUSEMOVE, u + PPM // 2, v, 0, None)   # move it 0.5 m right
    editor.on_mouse(cv2.EVENT_LBUTTONUP, u + PPM // 2, v, 0, None)
    assert editor.points[2] == pytest.approx([2.5, 2.0], abs=0.01)
    click(editor, 1, 2, cv2.EVENT_RBUTTONDOWN)                       # delete point 4
    assert len(editor.points) == 3
    editor.on_key(ord("z"))                                          # undo last point
    assert len(editor.points) == 2


def test_editor_refuses_to_save_an_invalid_track():
    editor = TrackEditor("bad", [[1, 1], [1.4, 1], [1.4, 1.3], [1, 1.3]])
    editor.on_key(ord("s"))
    assert not editor.typing_name and "Cannot save" in editor.message


def test_editor_saves_with_typed_name(tmp_path, monkeypatch):
    editor = TrackEditor("", [[x + 0.8, y + 0.8] for x, y in Track.load("oval").points])
    monkeypatch.setattr(track_module, "TRACKS_DIR", tmp_path)
    editor.on_key(ord("s"))
    assert editor.typing_name
    for ch in "loop2":
        editor.on_key(ord(ch))
    assert editor.on_key(13) is False             # ENTER saves and closes
    assert (tmp_path / "loop2.json").exists()


def test_editor_adds_obstacles_on_the_track_only():
    editor = TrackEditor("test", Track.load("oval").points)
    editor.on_key(ord("o"))                       # obstacles mode
    x, y = Track.load("oval").centerline[100]
    click(editor, x, y)
    click(editor, 3.9, 2.7)                       # far from the track
    assert len(editor.obstacles) == 1


def test_menu_lists_tracks_and_changes_settings():
    menu = TrackMenu("white", False)
    assert set(Track.available()) <= set(menu.items) and menu.items[-1] == NEW_TRACK
    img = menu.draw()
    assert img.shape[0] > 100 and img.mean() > 100
    menu.selected = 1
    menu._on_mouse(cv2.EVENT_LBUTTONDOWN, *np.add(menu._tile_rect(0)[:2], 5), 0, None)
    assert menu.selected == 0

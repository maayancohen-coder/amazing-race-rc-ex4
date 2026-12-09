# How to Add Your Own Track

There are two ways to add a track to the simulator:

1. **Draw it with the mouse** in the track editor (recommended)
2. **Write a JSON file** by hand

Either way, the track is saved in `sim/tracks/<name>.json` and appears in the
track menu automatically.

---

## 1. Drawing a track in the editor

Open the editor in one of these ways:

```bash
python -m sim.track_editor                 # a new, empty track
python -m sim.track_editor --edit oval     # start from an existing track
```

or open the menu (`python -m sim.run_sim`) and press **N** (new track) or **E** (edit the selected track).

### Steps

1. **Click points along the middle (dashed) line of your track, in driving order.**
   The grid squares are 50 × 50 cm; the track is 30 cm wide.
2. **Don't close the loop yourself** – the track connects the last point back to the first one.
3. **Point 1 is the start line.** The car starts there, driving toward point 2 (shown by the arrow).
4. **Watch the colors:**
   - **green** – the track is valid
   - **red** – something is wrong; the message at the bottom says what, and a red circle marks the tightest curve
5. **Fix problems:** drag a point to move it, right-click a point to delete it, **Z** to undo the last point, **C** to clear.
6. **Optional – obstacles:** press **O** to switch to obstacles mode, click on the track to add an obstacle,
   right-click to remove one. Press **O** again to go back to points mode.
7. **Save:** press **S**, type a name (English letters, digits, `_` or `-`), and press **ENTER**.

### Editor keys

| Key / mouse | Action |
|---|---|
| Left click on empty space | Add a point at the end |
| Left click + drag a point | Move the point |
| Right click on a point | Delete the point |
| O | Switch points / obstacles mode |
| Z | Undo the last point |
| C | Clear everything |
| S | Save |
| H | Show / hide help |
| Q / ESC | Quit without saving |

---

## 2. Writing a JSON file

Create `sim/tracks/<name>.json`:

```json
{
  "name": "my_loop",
  "width": 0.30,
  "points": [[0, 0], [1, 0], [1.6, 0.1], [1.85, 0.5], [1.6, 0.9], [1, 1],
             [0, 1], [-0.6, 0.9], [-0.85, 0.5], [-0.6, 0.1]],
  "obstacles": [
    {"at": 0.25, "offset": 0.07, "size": 0.04}
  ]
}
```

| Field | Meaning |
|---|---|
| `name` | Must match the file name (without `.json`) |
| `width` | Track width in meters (the course tracks are 0.30) |
| `points` | `[x, y]` in meters, along the middle line, in driving order. The first point is the start line |
| `obstacles` (optional) | `at`: position along the track, 0 = start line, 0.5 = half way. `offset`: meters to the left (+) or right (−) of the middle line. `size`: box size in meters |

---

## Rules every track must follow

The editor checks these automatically; a JSON file that breaks them fails the tests (`python -m pytest`).

| Rule | Why |
|---|---|
| At least 4 points | Fewer points cannot make a closed loop |
| Track at least 2 m long | Shorter is not a meaningful lap |
| No curve tighter than 20 cm radius | Tighter, and the inner line folds over itself; the car cannot turn that sharply |
| Different parts of the track at least 45 cm apart (middle line to middle line) | Closer, and the lines of neighboring parts touch or the track crosses itself |

**Tips**

- Place points about 10–30 cm apart. In curves, use more points, evenly spaced.
- For a U-turn, the two straight parts must be at least 60 cm apart (two radii of 30 cm).
- Very uneven point spacing (a long gap next to short ones) makes the curve bulge – add a point in the long gap.

---

## Running your track

```bash
python -m sim.run_sim --track my_loop                  # drive it yourself
python -m src.drive_sim --track my_loop --style black  # let the car drive itself
```

or just pick it in the menu. Styles: `white`, `black`, `pink`, `pink_lines`.

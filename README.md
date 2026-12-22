# Air Canvas Pro ✋🎨

A gesture-controlled virtual whiteboard that turns your webcam and bare hand
into a drawing tool — no marker, no mouse, no color-coded prop required.

Built on top of a working color-blob prototype, rewritten around real hand
skeleton tracking, a small but expressive gesture vocabulary, undo/redo
history, and an "AI Shape Assist" that cleans up shaky freehand shapes.

## Two ways to run it

| | `main.py` | `main_classic.py` |
|---|---|---|
| Tracking | MediaPipe hand skeleton (bare finger) | Pure-OpenCV color marker |
| Python support | Needs a MediaPipe wheel for your version | **Any** Python version |
| Input | Bare hand, 5-finger gestures | A solid-colored object (marker cap, colored tape, etc.) + click-to-calibrate |
| Everything else (undo/redo, AI Shape Assist, animated toolbar, save) | ✅ | ✅ |

MediaPipe doesn't publish wheels for brand-new Python releases right
away (e.g. 3.14 at the time of writing) — if `pip install mediapipe`
fails or `main.py` errors on import, use `main_classic.py`. It shares
every other module (`canvas_manager`, `ui`, `effects`, `shape_ai`) and
only swaps the tracking layer, so you lose the multi-finger gesture
vocabulary but keep everything else, and it needs nothing beyond
`opencv-python` + `numpy`.

`main_classic.py` controls: left-click on the camera window on top of
your colored object first to calibrate tracking to it, then hold it
below the toolbar row to draw, or inside the toolbar row to hover-select
a color/tool. Hover on CLEAR for ~1.2s to wipe the canvas. Brush size is
`[` / `]` instead of a pinch gesture, since there's no hand skeleton to
read a pinch distance from.

If you do want the full MediaPipe version and don't mind a second
Python install: MediaPipe currently supports **3.9–3.12**. You can
install 3.12 alongside your current Python (via
[pyenv](https://github.com/pyenv/pyenv),
the [official installer](https://www.python.org/downloads/), or your
OS package manager) and create a dedicated virtual environment for
this project without touching your default Python:

```bash
# example with pyenv
pyenv install 3.12.7
pyenv exec python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Features

- **Real hand tracking (MediaPipe Hands)**, not color-blob detection — works
  in normal lighting, with any hand, no need to wave a blue object around.
- **Gesture vocabulary**
  - ☝️ Index finger only → draw
  - ✌️ Index + middle → move the cursor / hover-select toolbar items without
    drawing
  - 🤏 Thumb + index pinch → live brush-size control (pinch distance maps to
    stroke width, shown as a live preview circle)
  - 🖐️ Open palm, held ~1.2s → clear the canvas, with an animated countdown
    ring so it's never accidental
- **AI Shape Assist** (`a` key) — analyzes the last stroke of the active
  color with contour + polygon approximation, classifies it as a line,
  triangle, rectangle, or circle, and redraws a crisp, perfectly-formed
  version in its place. Same idea as "ink to shape" in OneNote/PowerPoint.
- **Undo / redo history** (`z` / `y`) with a bounded checkpoint stack.
- **Save to PNG** (`s`), including a transparent-background export option in
  `CanvasManager.save(transparent=True)`.
- **Animated glassmorphism toolbar** — buttons glow and expand on hover
  instead of just being static rectangles, plus a translucent panel behind
  the color swatches and a fading particle trail behind the cursor.
- **Live FPS + brush-size HUD**, toggleable gesture-guide overlay (`h`).

## Why this version is resume-worthy

The original prototype tracked a blue object via HSV color thresholding —
fine as a proof of concept, but it breaks under different lighting, needs a
physical color prop, and can't express more than "draw" or "don't draw."
This rewrite replaces that with:

1. **A real perception pipeline** (MediaPipe hand landmarks) instead of a
   fragile color heuristic — the kind of upgrade an interviewer will ask
   about directly ("why hand landmarks over color tracking?").
2. **A small deliberate gesture-design problem** — mapping 5 fingers x
   up/down states to unambiguous actions is a genuine UX/HCI exercise, not
   just OpenCV plumbing.
3. **A lightweight "AI" feature** (contour-based shape classification) that's
   explainable end-to-end in an interview — you can walk through exactly why
   `approxPolyDP` + circularity gives you shape classification without a
   trained model.
4. **Software structure**: the project is split into `hand_tracker`,
   `canvas_manager`, `ui`, `effects`, and `shape_ai` modules instead of one
   monolithic script — worth pointing to as evidence you can organize a
   real (if small) codebase.

## Project structure

```
air_canvas_pro/
├── main.py                  # MediaPipe hand-gesture app loop
├── main_classic.py          # color-marker app loop (no MediaPipe / any Python version)
├── modules/
│   ├── hand_tracker.py      # MediaPipe wrapper: landmarks, fingers_up(), distance()
│   ├── marker_tracker.py    # pure-OpenCV color blob tracker + click-to-calibrate
│   ├── canvas_manager.py    # drawing surface + undo/redo + save
│   ├── ui.py                # animated buttons, glass panel, HUD text
│   ├── effects.py           # cursor particle trail, glow-brush blend
│   └── shape_ai.py          # contour-based shape recognition/auto-fit
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Two windows open: **Camera** (your live feed with the toolbar + cursor +
help overlay) and **Board** (the actual canvas). Press `q` in either window
to quit.

> **Note:** `fingers_up()` assumes a mirrored/selfie-view frame (the app
> flips the frame for you) and works for either hand. If gestures feel
> reversed, double check the frame is still being flipped in `main.py`.

## Ideas for round two (good "future work" bullets on a resume/README)

- Two-hand support: one hand draws, the other controls a radial color wheel.
- Swap the classical shape-fit for a tiny on-device CNN (quick-draw style)
  to recognize a larger shape/icon vocabulary.
- Ship as a web app via `streamlit-webrtc` or a WASM/TF.js port so it runs
  without a Python install — much easier to demo live in an interview.
- Multiplayer canvas over WebSockets for a shared whiteboard.
- Voice commands ("red", "clear", "save") layered on top of gestures for
  accessibility.

"""
Air Canvas Pro - Classic (no MediaPipe)
========================================
Same app, same features (undo/redo, AI Shape Assist, animated
toolbar, save/export) as main.py, but the cursor comes from a
color-marker tracker instead of MediaPipe hand landmarks. Pure
OpenCV + NumPy -- no compiled ML dependency, so it runs on any
Python version, including ones MediaPipe hasn't published wheels
for yet (e.g. 3.14 at the time of writing).

Point with a solid-colored object (a marker cap, a sticky note on
your fingertip, a piece of colored tape) instead of a bare finger.

CONTROLS
--------
  Hold the marker below the toolbar row -> Draw
  Hold the marker inside the toolbar row -> Hover-select a color/tool
  Hover over CLEAR for ~1.2s              -> Clear canvas (animated ring)
  Left-click on the camera window         -> Calibrate tracking to
                                              whatever color is under
                                              the click (do this first!)

KEYBOARD
--------
  [ / ]   Shrink / grow brush     z  Undo        y  Redo
  s       Save PNG                c  Clear       a  AI Shape Assist
  h       Toggle help overlay     q  Quit
"""

import time
import cv2
import numpy as np

from modules.marker_tracker import MarkerTracker, EMASmoother
from modules.canvas_manager import CanvasManager
from modules.ui import Button, draw_glass_panel, draw_hud_text
from modules.effects import ParticleTrail
from modules.shape_ai import recognize_and_fit

WIDTH, HEIGHT = 640, 480
TOOLBAR_HEIGHT = 65
CLEAR_HOLD_SECONDS = 1.2

PALETTE = [
    ("RED", (0, 0, 255)),
    ("BLUE", (255, 0, 0)),
    ("GREEN", (0, 255, 0)),
    ("YELLOW", (0, 255, 255)),
    ("WHITE", (255, 255, 255)),
]

_last_frame = None  # populated each loop so the mouse callback can sample it


def build_toolbar():
    buttons = []
    color_lookup = {}

    x = 10
    for name, color in PALETTE:
        text_color = (0, 0, 0) if name == "WHITE" else (255, 255, 255)
        btn = Button(x, 10, x + 70, 55, color, label="", text_color=text_color)
        buttons.append(btn)
        color_lookup[id(btn)] = color
        x += 80

    erase_btn = Button(x + 15, 10, x + 130, 55, (45, 45, 45), "ERASE")
    buttons.append(erase_btn)
    color_lookup[id(erase_btn)] = (0, 0, 0)
    x += 150

    clear_btn = Button(x + 15, 10, x + 130, 55, (45, 45, 45), "CLEAR")
    buttons.append(clear_btn)
    color_lookup[id(clear_btn)] = None

    return buttons, color_lookup, clear_btn


def make_mouse_callback(tracker):
    def _on_mouse(event, x, y, flags, userdata):
        global _last_frame
        if event == cv2.EVENT_LBUTTONDOWN and _last_frame is not None:
            tracker.calibrate(_last_frame, x, y)
            print(f"[Air Canvas Pro] Calibrated tracking color at ({x}, {y})")
    return _on_mouse


def main():
    global _last_frame

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions / index 0.")
        return

    tracker = MarkerTracker()
    smoother = EMASmoother(alpha=0.4)
    canvas_mgr = CanvasManager(WIDTH, HEIGHT)
    trail = ParticleTrail(max_len=12)
    buttons, color_lookup, clear_btn = build_toolbar()

    cam_window = "Air Canvas Pro - Camera"
    board_window = "Air Canvas Pro - Board"
    cv2.namedWindow(cam_window)
    cv2.setMouseCallback(cam_window, make_mouse_callback(tracker))

    current_color = (255, 255, 255)
    brush_size = 6
    prev_point = None
    drawing = False
    show_help = True
    clear_hover_start = None
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        _last_frame = frame

        raw_point = tracker.update(frame)
        point = smoother.update(raw_point)

        draw_glass_panel(frame, 0, 0, buttons[-1].x2 + 15, TOOLBAR_HEIGHT)

        if point:
            x, y = point

            if y < TOOLBAR_HEIGHT:
                # ---- HOVER / SELECT ----
                prev_point = None
                trail.add(None)
                if drawing:
                    canvas_mgr.commit()
                    drawing = False

                hovering_clear = False
                for btn in buttons:
                    hovering = btn.contains(x, y)
                    btn.update_hover(hovering)
                    if hovering:
                        if btn is clear_btn:
                            hovering_clear = True
                        else:
                            current_color = color_lookup[id(btn)]

                if hovering_clear:
                    if clear_hover_start is None:
                        clear_hover_start = time.time()
                    progress = min((time.time() - clear_hover_start) / CLEAR_HOLD_SECONDS, 1.0)
                    cv2.ellipse(frame, (x, y), (30, 30), -90, 0, int(360 * progress), (0, 0, 255), 4)
                    if progress >= 1.0:
                        canvas_mgr.clear()
                        clear_hover_start = None
                else:
                    clear_hover_start = None
            else:
                # ---- DRAW ----
                clear_hover_start = None
                if prev_point is None:
                    prev_point = (x, y)
                cv2.line(canvas_mgr.canvas, prev_point, (x, y), current_color, brush_size, cv2.LINE_AA)
                trail.add((x, y))
                prev_point = (x, y)
                drawing = True

            cv2.circle(frame, (x, y), 6, current_color, -1)
            cv2.circle(frame, (x, y), 8, (255, 255, 255), 1)
        else:
            prev_point = None
            trail.add(None)
            clear_hover_start = None
            if drawing:
                canvas_mgr.commit()
                drawing = False

        # ---- compose camera view ----
        display = frame.copy()
        for btn in buttons:
            btn.draw(display)
        trail.draw(display, current_color)

        now = time.time()
        fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
        prev_time = now

        draw_hud_text(display, f"FPS: {int(fps)}", (WIDTH - 110, HEIGHT - 15), (0, 255, 0))
        draw_hud_text(display, f"Brush: {brush_size}px", (10, HEIGHT - 15), current_color)
        if raw_point is None:
            draw_hud_text(display, "No marker detected - click the object to calibrate",
                           (10, HEIGHT - 40), (0, 165, 255), 0.5)

        if show_help:
            for i, line in enumerate([
                "Click the marker color to calibrate. Below toolbar = draw, inside = select.",
                "Keys: [ ] brush size  z=Undo y=Redo s=Save c=Clear a=AI-Fit h=Help q=Quit",
            ]):
                draw_hud_text(display, line, (10, 85 + i * 20), (210, 210, 210), 0.5)

        # ---- compose board view ----
        board = canvas_mgr.canvas.copy()
        for btn in buttons:
            btn.draw(board)

        cv2.imshow(cam_window, display)
        cv2.imshow(board_window, board)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas_mgr.clear()
        elif key == ord('z'):
            canvas_mgr.undo()
        elif key == ord('y'):
            canvas_mgr.redo()
        elif key == ord('s'):
            path = canvas_mgr.save()
            print(f"[Air Canvas Pro] Saved -> {path}")
        elif key == ord('h'):
            show_help = not show_help
        elif key == ord('['):
            brush_size = max(2, brush_size - 2)
        elif key == ord(']'):
            brush_size = min(40, brush_size + 2)
        elif key == ord('a'):
            fitted, shape = recognize_and_fit(canvas_mgr.canvas, current_color)
            if shape:
                canvas_mgr.canvas = fitted
                canvas_mgr.commit()
                print(f"[Air Canvas Pro] AI Shape Assist -> detected a {shape}")
            else:
                print("[Air Canvas Pro] AI Shape Assist -> no clear shape found")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

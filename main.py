"""
Air Canvas Pro
==============
A gesture-controlled virtual whiteboard. Uses MediaPipe for real
hand-skeleton tracking (instead of color-blob tracking) so it works
in normal lighting with any object/hand, recognizes a small gesture
vocabulary for drawing/selecting/resizing, and includes an "AI Shape
Assist" that turns a shaky freehand scribble into a clean shape.

GESTURES
--------
  ☝  Index only            -> Draw
  ✌  Index + Middle        -> Move / hover the toolbar (pen up)
  🤏 Thumb + Index (pinch)  -> Live brush-size control
  🖐  Open palm, hold ~1.2s -> Clear canvas (animated countdown ring)

KEYBOARD
--------
  z  Undo        y  Redo         s  Save PNG
  c  Clear        a  AI Shape Assist on current color
  h  Toggle help overlay          q  Quit

Run:  python main.py
"""

import time
import cv2
import numpy as np

from modules.hand_tracker import HandTracker
from modules.canvas_manager import CanvasManager
from modules.ui import Button, draw_glass_panel, draw_hud_text
from modules.effects import ParticleTrail
from modules.shape_ai import recognize_and_fit

WIDTH, HEIGHT = 640, 480
CLEAR_HOLD_SECONDS = 1.2

PALETTE = [
    ("RED", (0, 0, 255)),
    ("BLUE", (255, 0, 0)),
    ("GREEN", (0, 255, 0)),
    ("YELLOW", (0, 255, 255)),
    ("WHITE", (255, 255, 255)),
]


def build_toolbar():
    """Lays out color swatches + Erase + Clear buttons and returns
    (buttons, color_lookup) where color_lookup maps button -> BGR
    color (or None for the special buttons)."""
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
    color_lookup[id(clear_btn)] = None  # special: clears canvas instead of picking color

    return buttons, color_lookup, clear_btn


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions / index 0.")
        return

    tracker = HandTracker(max_hands=1)
    canvas_mgr = CanvasManager(WIDTH, HEIGHT)
    trail = ParticleTrail(max_len=12)
    buttons, color_lookup, clear_btn = build_toolbar()

    current_color = (255, 255, 255)
    brush_size = 6
    prev_point = None
    drawing = False
    show_help = True
    open_palm_start = None
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame = tracker.find_hands(frame, draw=False)
        fingers = tracker.fingers_up()
        index_tip = tracker.get_landmark(8)

        toolbar_panel_width = buttons[-1].x2 + 15
        draw_glass_panel(frame, 0, 0, toolbar_panel_width, 65)

        if index_tip and fingers:
            x, y = index_tip

            if fingers == [0, 1, 0, 0, 0]:
                # ---- DRAW ----
                if prev_point is None:
                    prev_point = (x, y)
                cv2.line(canvas_mgr.canvas, prev_point, (x, y), current_color, brush_size, cv2.LINE_AA)
                trail.add((x, y))
                prev_point = (x, y)
                drawing = True
                open_palm_start = None

            elif fingers == [0, 1, 1, 0, 0]:
                # ---- MOVE / SELECT ----
                prev_point = None
                trail.add(None)
                if drawing:
                    canvas_mgr.commit()
                    drawing = False
                open_palm_start = None

                for btn in buttons:
                    hovering = btn.contains(x, y)
                    btn.update_hover(hovering)
                    if hovering:
                        picked = color_lookup[id(btn)]
                        if btn is clear_btn:
                            canvas_mgr.clear()
                        else:
                            current_color = picked

            elif fingers == [1, 1, 0, 0, 0]:
                # ---- PINCH: BRUSH SIZE ----
                prev_point = None
                open_palm_start = None
                dist = tracker.distance(4, 8)
                brush_size = int(np.clip(np.interp(dist, [20, 200], [2, 40]), 2, 40))
                cv2.circle(frame, (x, y), brush_size, current_color, -1)
                cv2.circle(frame, (x, y), brush_size, (255, 255, 255), 1)

            elif fingers == [1, 1, 1, 1, 1]:
                # ---- HOLD OPEN PALM: CLEAR ----
                prev_point = None
                if open_palm_start is None:
                    open_palm_start = time.time()
                progress = min((time.time() - open_palm_start) / CLEAR_HOLD_SECONDS, 1.0)
                cv2.ellipse(frame, (x, y), (36, 36), -90, 0, int(360 * progress), (0, 0, 255), 5)
                if progress >= 1.0:
                    canvas_mgr.clear()
                    open_palm_start = None

            else:
                prev_point = None
                trail.add(None)
                open_palm_start = None
                if drawing:
                    canvas_mgr.commit()
                    drawing = False

            cv2.circle(frame, (x, y), 6, current_color, -1)
            cv2.circle(frame, (x, y), 8, (255, 255, 255), 1)
        else:
            prev_point = None
            open_palm_start = None
            if drawing:
                canvas_mgr.commit()
                drawing = False

        # ---- compose the camera view ----
        display = frame.copy()
        for btn in buttons:
            btn.draw(display)
        trail.draw(display, current_color)

        now = time.time()
        fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
        prev_time = now

        draw_hud_text(display, f"FPS: {int(fps)}", (WIDTH - 110, HEIGHT - 15), (0, 255, 0))
        draw_hud_text(display, f"Brush: {brush_size}px", (10, HEIGHT - 15), current_color)

        if show_help:
            for i, line in enumerate([
                "INDEX: Draw   INDEX+MIDDLE: Move/Select   PINCH: Brush size",
                "OPEN PALM (hold): Clear   Keys: z=Undo y=Redo s=Save a=AI-Fit h=Help q=Quit",
            ]):
                draw_hud_text(display, line, (10, 85 + i * 20), (210, 210, 210), 0.5)

        # ---- compose the whiteboard view ----
        board = canvas_mgr.canvas.copy()
        for btn in buttons:
            btn.draw(board)

        cv2.imshow("Air Canvas Pro - Camera", display)
        cv2.imshow("Air Canvas Pro - Board", board)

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

"""
canvas_manager.py
------------------
Owns the drawing surface plus an undo/redo history stack and
save-to-disk logic. Kept separate from the gesture/UI code so it
can be unit-tested or reused (e.g. swapped for a networked/shared
canvas later) without touching anything else.
"""

import os
import time
import cv2
import numpy as np


class CanvasManager:
    def __init__(self, width=640, height=480, max_history=25):
        self.width = width
        self.height = height
        self.max_history = max_history

        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.history = [self.canvas.copy()]
        self.redo_stack = []

    def commit(self):
        """Call once a stroke is finished to create an undo checkpoint."""
        self.history.append(self.canvas.copy())
        if len(self.history) > self.max_history:
            self.history.pop(0)
        self.redo_stack.clear()

    def undo(self):
        if len(self.history) > 1:
            self.redo_stack.append(self.history.pop())
            self.canvas = self.history[-1].copy()

    def redo(self):
        if self.redo_stack:
            state = self.redo_stack.pop()
            self.history.append(state)
            self.canvas = state.copy()

    def clear(self):
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.commit()

    def save(self, folder="saved_art", transparent=False):
        os.makedirs(folder, exist_ok=True)
        filename = os.path.join(folder, f"air_canvas_{int(time.time())}.png")

        if transparent:
            gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            alpha = np.where(gray > 5, 255, 0).astype(np.uint8)
            bgra = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = alpha
            cv2.imwrite(filename, bgra)
        else:
            cv2.imwrite(filename, self.canvas)

        return filename

"""
effects.py
----------
Purely cosmetic layer: a fading particle trail behind the fingertip
cursor, and a neon "glow" brush blend mode. None of this touches
the permanent canvas except apply_glow, which is opt-in per stroke.
"""

from collections import deque
import cv2


class ParticleTrail:
    """Keeps the last N cursor positions and renders them as a
    tapering, fading line so the fingertip feels alive even outside
    of draw mode. `add(None)` breaks the trail (e.g. hand lost)."""

    def __init__(self, max_len=14):
        self.points = deque(maxlen=max_len)

    def add(self, point):
        self.points.append(point)

    def draw(self, frame, color):
        pts = list(self.points)
        n = len(pts)
        for i in range(1, n):
            if pts[i - 1] is None or pts[i] is None:
                continue
            thickness = max(1, int(6 * (i / n)))
            alpha = i / n
            overlay = frame.copy()
            cv2.line(overlay, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha * 0.5, frame, 1 - alpha * 0.5, 0, frame)


def apply_glow(canvas, glow_layer, blur_ksize=21, strength=0.6):
    """Blurs a same-size layer that only contains the current stroke
    and blends it back for a soft neon glow around the ink."""
    blurred = cv2.GaussianBlur(glow_layer, (blur_ksize, blur_ksize), 0)
    return cv2.addWeighted(canvas, 1.0, blurred, strength, 0)

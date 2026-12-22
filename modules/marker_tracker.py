"""
marker_tracker.py
------------------
A dependency-free alternative to hand_tracker.py. Instead of a hand
skeleton model (mediapipe), this locates the largest blob of a given
HSV color range each frame -- the same technique the very first
prototype used, but cleaned up and with **click-to-calibrate** so
it isn't hard-locked to one exact shade of blue under one exact
light.

Trade-off vs. MediaPipe hand tracking: you point with a colored
object/glove-tip/cap instead of a bare finger, and there's no
multi-finger gesture vocabulary -- just "marker visible" or not.
In exchange, it's pure OpenCV + NumPy, so it runs on literally any
Python version, including ones a compiled ML dependency hasn't
shipped wheels for yet.
"""

import cv2
import numpy as np


class MarkerTracker:
    DEFAULT_LOWER = (100, 120, 50)   # a fairly generic "blue" range
    DEFAULT_UPPER = (140, 255, 255)

    def __init__(self, lower_hsv=DEFAULT_LOWER, upper_hsv=DEFAULT_UPPER, min_area=700):
        self.lower = np.array(lower_hsv, dtype=np.int16)
        self.upper = np.array(upper_hsv, dtype=np.int16)
        self.min_area = min_area
        self._kernel = np.ones((5, 5), np.uint8)

    def calibrate(self, frame_bgr, cx, cy, patch=12, h_tol=12, s_tol=70, v_tol=70):
        """Samples a small patch around (cx, cy) in `frame_bgr` and sets
        the HSV range around its median color. Call this from a mouse
        click handler pointed at whatever object you want to track."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        x1, y1 = max(cx - patch, 0), max(cy - patch, 0)
        x2, y2 = min(cx + patch, w), min(cy + patch, h)
        region = hsv[y1:y2, x1:x2].reshape(-1, 3)
        if region.size == 0:
            return
        med = np.median(region, axis=0)
        self.lower = np.array(
            [max(med[0] - h_tol, 0), max(med[1] - s_tol, 0), max(med[2] - v_tol, 0)]
        )
        self.upper = np.array(
            [min(med[0] + h_tol, 179), min(med[1] + s_tol, 255), min(med[2] + v_tol, 255)]
        )

    def update(self, frame_bgr):
        """Returns the (x, y) centroid of the largest matching blob,
        or None if nothing big enough was found this frame."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower.astype(np.uint8), self.upper.astype(np.uint8))
        mask = cv2.GaussianBlur(mask, (7, 7), 0)
        mask = cv2.erode(mask, self._kernel, iterations=1)
        mask = cv2.dilate(mask, self._kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.min_area:
            return None

        M = cv2.moments(largest)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)


class EMASmoother:
    """Simple exponential-moving-average smoother for a 2D point, so the
    cursor doesn't jitter frame to frame."""

    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.value = None

    def update(self, point):
        if point is None:
            self.value = None
            return None
        if self.value is None:
            self.value = point
        else:
            x = self.alpha * point[0] + (1 - self.alpha) * self.value[0]
            y = self.alpha * point[1] + (1 - self.alpha) * self.value[1]
            self.value = (int(x), int(y))
        return self.value

"""
shape_ai.py
-----------
"AI Shape Assist": looks at the most recent freehand stroke of a
given color, classifies its rough geometry (line / triangle /
rectangle / circle) using contour analysis, and redraws a clean,
perfectly-formed version in its place. This is the headline
"smart" feature — it turns shaky freehand scribbles into crisp
shapes, similar to the "ink to shape" feature in OneNote/PowerPoint.

It's intentionally classical CV (contours + polygon approximation +
circularity), not a neural net — that keeps it fast enough to run
every frame on a laptop CPU with zero extra dependencies, while
still being a legitimate, explainable "AI-assist" feature to talk
about in an interview.
"""

import cv2
import numpy as np


def recognize_and_fit(canvas, target_color, min_area=1500, poly_tolerance=0.02):
    """
    Finds the largest blob of `target_color` on `canvas`, classifies
    it, and draws a clean replacement shape directly onto `canvas`.

    Returns (canvas, shape_name). shape_name is None if nothing was
    found or the region below `min_area` pixels.
    """
    target = np.array(target_color, dtype=np.int16)
    diff = np.abs(canvas.astype(np.int16) - target).sum(axis=2)
    mask = (diff < 45).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return canvas, None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < min_area:
        return canvas, None

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, poly_tolerance * peri, True)
    x, y, w, h = cv2.boundingRect(largest)
    color = tuple(int(c) for c in target_color)

    if len(approx) == 3:
        pts = approx.reshape(-1, 2)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=4, lineType=cv2.LINE_AA)
        return canvas, "triangle"

    if len(approx) == 4:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 4, cv2.LINE_AA)
        return canvas, "rectangle"

    circularity = 4 * np.pi * area / (peri * peri + 1e-6)
    if circularity > 0.7:
        (cx, cy), radius = cv2.minEnclosingCircle(largest)
        cv2.circle(canvas, (int(cx), int(cy)), int(radius), color, 4, cv2.LINE_AA)
        return canvas, "circle"

    # fall back to a straight best-fit line for long, thin, open strokes
    vx, vy, x0, y0 = cv2.fitLine(largest, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    width = canvas.shape[1]
    if abs(vx) > 1e-6:
        left_y = int((-x0 * vy / vx) + y0)
        right_y = int(((width - x0) * vy / vx) + y0)
        cv2.line(canvas, (width - 1, right_y), (0, left_y), color, 4, cv2.LINE_AA)
        return canvas, "line"

    return canvas, None

"""
ui.py
-----
Small "premium feel" UI kit: animated buttons that glow/expand on
hover, a translucent glassmorphism panel, and a HUD text helper.
Nothing here depends on MediaPipe or drawing logic, so it's easy
to reskin later.
"""

import cv2


class Button:
    def __init__(self, x1, y1, x2, y2, color, label="", text_color=(255, 255, 255)):
        self.x1, self.y1, self.x2, self.y2 = x1, y1, x2, y2
        self.color = color
        self.label = label
        self.text_color = text_color
        self.hover_progress = 0.0  # animates 0 -> 1 -> 0 as the hand enters/leaves

    def contains(self, x, y):
        return self.x1 < x < self.x2 and self.y1 < y < self.y2

    def update_hover(self, is_hovering, speed=0.3):
        target = 1.0 if is_hovering else 0.0
        self.hover_progress += (target - self.hover_progress) * speed

    def draw(self, img):
        pad = int(6 * self.hover_progress)
        x1, y1 = self.x1 - pad, self.y1 - pad
        x2, y2 = self.x2 + pad, self.y2 + pad

        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), self.color, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

        border_thickness = 1 + int(2 * self.hover_progress)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), border_thickness)

        if self.label:
            cv2.putText(
                img, self.label, (x1 + 8, (y1 + y2) // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.text_color, 2, cv2.LINE_AA
            )


def draw_glass_panel(img, x1, y1, x2, y2, alpha=0.35, color=(30, 30, 30)):
    """Frosted-glass style backing panel behind the toolbar."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 90), 1)


def draw_hud_text(img, text, pos, color=(255, 255, 255), scale=0.55):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

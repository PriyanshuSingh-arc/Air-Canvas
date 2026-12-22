"""
hand_tracker.py
----------------
Thin wrapper around MediaPipe Hands that exposes the few things
Air Canvas actually needs: landmark positions, a "which fingers
are up" vector, and distance between any two landmarks (used for
the pinch-to-resize-brush gesture).
"""

import math
import cv2
import mediapipe as mp


class HandTracker:
    # MediaPipe landmark ids for the tip of each finger
    TIP_IDS = [4, 8, 12, 16, 20]

    def __init__(self, max_hands=1, detection_conf=0.75, tracking_conf=0.75):
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "This mediapipe install doesn't expose `mediapipe.solutions` "
                "(the legacy Hands API this project uses). This usually means "
                "a stripped-down/incompatible build. Fix with:\n"
                "    pip uninstall mediapipe -y\n"
                "    pip install mediapipe==0.10.14\n"
                "on a standard desktop Python (3.9-3.12, Windows/macOS/Linux x86_64)."
            )
        self._mp_hands = mp.solutions.hands
        self.hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self._mp_draw = mp.solutions.drawing_utils
        self.landmarks = []  # list of (id, x_px, y_px) for the most recent frame

    def find_hands(self, frame, draw=False):
        """Runs detection on `frame` (BGR) and caches landmarks. Optionally
        draws the MediaPipe hand skeleton for debugging."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        self.landmarks = []

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            h, w = frame.shape[:2]
            for lm_id, lm in enumerate(hand.landmark):
                self.landmarks.append((lm_id, int(lm.x * w), int(lm.y * h)))
            if draw:
                self._mp_draw.draw_landmarks(
                    frame, hand, self._mp_hands.HAND_CONNECTIONS
                )
        return frame

    def fingers_up(self):
        """Returns a 5-length list [thumb, index, middle, ring, pinky],
        1 if extended, 0 if folded. Empty list if no hand is visible.
        Assumes a mirrored (selfie-view) frame, right or left hand."""
        if not self.landmarks:
            return []

        fingers = []

        # Thumb: compare x-coordinates (thumb moves sideways, not up/down)
        thumb_tip = self.landmarks[self.TIP_IDS[0]]
        thumb_joint = self.landmarks[self.TIP_IDS[0] - 1]
        fingers.append(1 if thumb_tip[1] > thumb_joint[1] else 0)

        # Other four fingers: tip above the pip joint (smaller y) = extended
        for i in range(1, 5):
            tip = self.landmarks[self.TIP_IDS[i]]
            pip = self.landmarks[self.TIP_IDS[i] - 2]
            fingers.append(1 if tip[2] < pip[2] else 0)

        return fingers

    def get_landmark(self, landmark_id):
        for lm in self.landmarks:
            if lm[0] == landmark_id:
                return lm[1], lm[2]
        return None

    def distance(self, id1, id2):
        p1, p2 = self.get_landmark(id1), self.get_landmark(id2)
        if p1 and p2:
            return math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        return 0.0

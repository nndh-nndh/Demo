"""Camera and MediaPipe Hands tracking utilities.

This module encapsulates:
- Opening the webcam and reading frames.
- Running MediaPipe Hands to obtain hand landmarks.
- Helper functions to extract landmarks in pixels, compute hand center, and
  determine finger extension states.

All functions are documented with clear usage and assumptions.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np

from .config import MP, VIDEO, THR

# Initialize MediaPipe outside of the loop to avoid re-allocation costs
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class HandTracker:
    """Wrapper around MediaPipe Hands with convenience helpers."""

    def __init__(self) -> None:
        self.hands = mp_hands.Hands(
            max_num_hands=MP.max_num_hands,
            min_detection_confidence=MP.min_detection_confidence,
            min_tracking_confidence=MP.min_tracking_confidence,
            model_complexity=MP.model_complexity,
        )
        # Internal traces per detected index (0/1). Each is a list of (x_px, y_px)
        self.traces: Dict[int, List[Tuple[int, int]]] = {0: [], 1: []}

    def open_camera(self) -> cv2.VideoCapture:
        """Open the default camera and return the capture object."""
        cap = cv2.VideoCapture(VIDEO.camera_index)
        return cap

    def process(self, frame_bgr):
        """Run MediaPipe on a BGR frame and return detection result.

        MediaPipe expects RGB, so we convert. The result contains
        `multi_hand_landmarks` if any hands are detected.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        return self.hands.process(rgb)

    @staticmethod
    def draw_landmarks(frame_bgr, hand_landmarks) -> None:
        """Draw hand skeleton on the given frame (for visualization)."""
        mp_draw.draw_landmarks(frame_bgr, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    @staticmethod
    def landmark_to_px(landmark, frame_shape) -> Tuple[int, int]:
        """Convert a normalized landmark (x,y in [0..1]) to pixel coordinates."""
        h, w, _ = frame_shape
        return int(landmark.x * w), int(landmark.y * h)

    def hand_center(self, hand_landmarks, frame_shape) -> Tuple[int, int]:
        """Approximate a hand center using wrist and MCP landmarks."""
        idxs = [0, 5, 9, 13, 17]
        xs, ys = [], []
        for i in idxs:
            x, y = self.landmark_to_px(hand_landmarks.landmark[i], frame_shape)
            xs.append(x)
            ys.append(y)
        return int(np.mean(xs)), int(np.mean(ys))

    def finger_statuses(self, hand_landmarks, frame_shape) -> List[int]:
        """Return extension statuses for fingers: [index, middle, ring, pinky, thumb].

        - For index/middle/ring/pinky: tip.y < pip.y indicates extension.
        - For thumb: we approximate extension using horizontal spread relative
          to MCP joint (landmarks 2,3,4).
        """
        lm = hand_landmarks.landmark
        status: List[int] = []
        pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
        for tip, pip in pairs:
            status.append(1 if lm[tip].y < lm[pip].y else 0)
        thumb_extended = 1 if abs(lm[4].x - lm[2].x) > abs(lm[3].x - lm[2].x) else 0
        status.append(thumb_extended)
        return status

    @staticmethod
    def distance_norm(p1_xy: Tuple[int, int], p2_xy: Tuple[int, int], frame_shape) -> float:
        """Compute normalized distance (relative to frame width/height)."""
        h, w, _ = frame_shape
        dx = (p1_xy[0] - p2_xy[0]) / float(w)
        dy = (p1_xy[1] - p2_xy[1]) / float(h)
        return float((dx * dx + dy * dy) ** 0.5)

    def update_trace(self, hand_index: int, center_xy: Tuple[int, int]) -> None:
        """Append a center point into the per-hand trace buffer with a capped size."""
        if hand_index not in self.traces:
            self.traces[hand_index] = []
        self.traces[hand_index].append(center_xy)
        if len(self.traces[hand_index]) > THR.swipe_window:
            self.traces[hand_index].pop(0)

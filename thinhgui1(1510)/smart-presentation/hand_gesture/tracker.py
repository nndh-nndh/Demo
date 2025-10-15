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
import math

# Lấy HAND_CONNECTIONS qua mp.solutions (ổn định trên nhiều bản Mediapipe)
try:
    HAND_CONNECTIONS = mp.solutions.hands.HAND_CONNECTIONS
except Exception:
    # Fallback thủ công nếu môi trường không expose mp.solutions (hiếm gặp)
    HAND_CONNECTIONS = frozenset({
        (0,1),(1,2),(2,3),(3,4),            # thumb
        (0,5),(5,6),(6,7),(7,8),            # index
        (5,9),(9,10),(10,11),(11,12),       # middle
        (9,13),(13,14),(14,15),(15,16),     # ring
        (13,17),(17,18),(18,19),(19,20),    # pinky
        (0,17)                               # wrist to pinky base
    })
    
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
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        return self.hands.process(rgb)
    
    @staticmethod
    def draw_landmarks(frame_bgr, hand_landmarks) -> None:
        h, w = frame_bgr.shape[:2]
        pts = [(int(l.x * w), int(l.y * h)) for l in hand_landmarks.landmark]

        # 1) Vẽ các đường nối TRẮNG trước
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)

        # 2) Vẽ 21 chấm XANH DƯƠNG (filled)
        for (x, y) in pts:
            cv2.circle(frame_bgr, (x, y), 4, (255, 0, 0), -1, lineType=cv2.LINE_AA)  # BGR: (255,0,0)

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
        lm = hand_landmarks.landmark
        h, w, _ = frame_shape

        def to_px(i):
            return (lm[i].x * w, lm[i].y * h)

        def dist(a, b):
            dx = a[0] - b[0]; dy = a[1] - b[1]
            return float(math.hypot(dx, dy))

        def angle_deg(a, b, c):
            """Góc ABC (độ)."""
            v1 = (a[0] - b[0], a[1] - b[1])
            v2 = (c[0] - b[0], c[1] - b[1])
            n1 = math.hypot(v1[0], v1[1]); n2 = math.hypot(v2[0], v2[1])
            if n1 == 0.0 or n2 == 0.0:
                return 0.0
            cosv = (v1[0]*v2[0] + v1[1]*v2[1]) / (n1*n2)
            cosv = max(-1.0, min(1.0, cosv))
            return math.degrees(math.acos(cosv))

        # ===== 4 ngón: tip vs pip (cộng chút margin chống nhiễu) =====
        MARGIN = 0.01
        status: List[int] = []
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            status.append(1 if lm[tip].y < lm[pip].y - MARGIN else 0)

        # ===== Thumb ổn định =====
        p0 = to_px(0)   # wrist
        p1 = to_px(1); p2 = to_px(2); p3 = to_px(3); p4 = to_px(4)   # thumb: CMC/MCP/IP/TIP
        p5 = to_px(5); p9 = to_px(9); p13 = to_px(13); p17 = to_px(17)  # MCPs để tính palm
        p8 = to_px(8)   # index tip để kiểm tra pinch

        # Tâm lòng bàn tay (xấp xỉ) + thước chuẩn theo bề ngang lòng (5↔17)
        palm_c = ((p0[0]+p1[0]+p5[0]+p9[0]+p13[0]+p17[0]) / 6.0,(p0[1]+p1[1]+p5[1]+p9[1]+p13[1]+p17[1]) / 6.0)
        palm_w = max(1.0, dist(p5, p17))
        
        # --- Palm axis (5->17) & hướng ngón cái (2->4) để xét "thẳng hàng" ---
        ax = (p5[0] - p17[0], p5[1] - p17[1])      # trục bề ngang lòng bàn tay
        tx = (p4[0] - p2[0],  p4[1] - p2[1])       # hướng ngón cái (MCP->TIP)
        na = math.hypot(ax[0], ax[1]); nt = math.hypot(tx[0], tx[1])
        cos_align = 0.0 if (na == 0.0 or nt == 0.0) else abs((ax[0]*tx[0] + ax[1]*tx[1]) / (na*nt))
        # cos_align ~ 1: ngón cái chạy dọc trục lòng (đúng khi duỗi); ~0: cắt ngang lòng (thường là gập)
        # Thêm gờ theo độ sâu nếu có (Mediapipe: z âm là gần camera)
        z_tip = getattr(lm[4], "z", 0.0)
        z_ref = (getattr(lm[0], "z", 0.0) + getattr(lm[5], "z", 0.0) + getattr(lm[17], "z", 0.0)) / 3.0
        z_delta = z_tip - z_ref  # >0: tip "lùi" vào trong so với lòng (hay gặp lúc gập và quay lưng)
        
                # --- Trục hướng các ngón tay (từ cổ tay -> trung bình 4 đầu ngón) ---
        f_dir = (((p8[0] + to_px(12)[0] + to_px(16)[0] + to_px(20)[0]) / 4.0) - p0[0],
                ((p8[1] + to_px(12)[1] + to_px(16)[1] + to_px(20)[1]) / 4.0) - p0[1])
        nf = math.hypot(f_dir[0], f_dir[1])
        # Cos giữa hướng ngón cái (MCP->TIP) và hướng "ra phía các ngón"
        cos_to_fingers = 0.0 if (nt == 0.0 or nf == 0.0) else ((tx[0]*f_dir[0] + tx[1]*f_dir[1]) / (nt*nf))
        # Khi gập chéo vào lòng, ngón cái thường "chỉ" về phía các ngón -> cos_to_fingers DƯƠNG & khá lớn

        # --- OCCLUSION GUARD cho INDEX: ghi đè status[0] bằng kiểm tra góc + khoảng cách ---
        # Dùng cùng MARGIN đã định ở trên
        p5_i = to_px(5); p6_i = to_px(6); p7_i = to_px(7); p8_i = to_px(8)
        ang_pip_i = angle_deg(p5_i, p6_i, p7_i)   # góc tại PIP
        ang_dip_i = angle_deg(p6_i, p7_i, p8_i)   # góc tại DIP
        d_tip_palm_i = dist(p8_i, palm_c) / palm_w

        # Y-order nhất quán: tip & DIP phải thật sự ở "trên" PIP (trên ảnh)
        y_ok_i = (lm[8].y < lm[6].y - MARGIN) and (lm[7].y < lm[6].y - MARGIN)

        # Chỉ coi là UP khi cả hai khớp gần thẳng + tip đủ xa lòng + y-order hợp lý
        index_up_strict = (ang_pip_i > 158.0 and ang_dip_i > 158.0 and
                        d_tip_palm_i > 0.33 and y_ok_i)

        # Ghi đè kết quả cho ngón trỏ
        status[0] = 1 if index_up_strict else 0

        # Hình học ngón cái
        ang_ip   = angle_deg(p2, p3, p4)                 # gập ở IP -> góc nhỏ
        ang_mcp  = angle_deg(p1, p2, p3)                 # tham khảo thêm
        d_tip_palm  = dist(p4, palm_c) / palm_w          # tip cách lòng
        d_tip_wrist = dist(p4, p0) / palm_w              # tip cách cổ tay
        len_ratio   = dist(p4, p2) / (dist(p3, p2) + 1e-6)  # mức “vươn” khỏi MCP
        pinch       = dist(p4, p8) / palm_w < 0.28       # gần index tip = pinch

        # --- Quyết định ---
        # Tiêu chí DOWN mạnh (ưu tiên): gập IP hoặc tip nằm trong lòng hoặc đang pinch
        # ép DOWN rõ ràng khi hướng ngón cái cắt ngang trục lòng (cos thấp) hoặc tip "lùi" sâu khi xoay tay
        # Nếu hướng ngón cái "chỉ" về phía các ngón (cos_to_fingers cao) -> coi như DOWN (gập chéo vào lòng)
        is_down_strong = ((ang_ip < 140.0) or
            (d_tip_palm < 0.28) or
            pinch or
            ((cos_align < 0.33) and (d_tip_palm < 0.36)) or   # cắt ngang + gần lòng
            ((cos_to_fingers > 0.55) and (d_tip_palm < 0.40)) or  # chỉ về các ngón & sát lòng
            (z_delta > 0.030)
        )

        if is_down_strong:
            thumb_up = False
        else:
            # UP thật sự: thẳng + xa + không pinch + song song trục lòng + KHÔNG chỉ về phía các ngón
            thumb_up = (
                (ang_ip > 154.0 or ang_mcp > 152.0) and  # thẳng vừa đủ
                (len_ratio > 1.03) and
                (d_tip_palm > 0.31) and
                (d_tip_wrist > 0.42) and
                (cos_align > 0.48))                       # song song trục lòng vừa đủ

        status.append(1 if thumb_up else 0)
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

    def draw_hand_overlay(self, frame_bgr, hand_landmarks, frame_shape, finger_status):
        h, w, _ = frame_shape
        lm = hand_landmarks.landmark

        # ===== Bounding box xanh lá =====
        xs = [int(p.x * w) for p in lm]
        ys = [int(p.y * h) for p in lm]
        x_min, x_max = max(0, min(xs)), min(w - 1, max(xs))
        y_min, y_max = max(0, min(ys)), min(h - 1, max(ys))
        pad = 12
        x_min = max(0, x_min - pad); y_min = max(0, y_min - pad)
        x_max = min(w - 1, x_max + pad); y_max = min(h - 1, y_max + pad)
        cv2.rectangle(frame_bgr, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        # ===== 5 đầu ngón: UP=green, DOWN=red (đè lên màu xanh dương mặc định) =====
        tip_ids = [8, 12, 16, 20, 4]  # index, middle, ring, pinky, thumb
        safe_status = [0, 0, 0, 0, 0]
        if finger_status and len(finger_status) >= 5:
            safe_status = [1 if finger_status[i] else 0 for i in range(5)]
        status_map = {8: safe_status[0], 12: safe_status[1], 16: safe_status[2], 20: safe_status[3], 4: safe_status[4]}

        for tid in tip_ids:
            x = int(lm[tid].x * w); y = int(lm[tid].y * h)
            up = bool(status_map.get(tid, 0))
            color = (0, 255, 0) if up else (0, 0, 255)   # GREEN / RED
            cv2.circle(frame_bgr, (x, y), 7, color, -1, lineType=cv2.LINE_AA)
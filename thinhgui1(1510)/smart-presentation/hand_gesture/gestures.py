from __future__ import annotations

import time
import numpy as np
import cv2

from .config import THR, TIM, PTR, VIDEO
from .pointer import _CursorKalman, _CursorEMA

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class HandInfo:
    """Simple container representing a tracked hand in a single frame."""
    lm: any  # MediaPipe landmarks object (kept generic to avoid direct import)
    center: Tuple[int, int]
    status: List[int]  # [index, middle, ring, pinky, thumb], 1=extended, 0=folded

class GestureDetector:

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        self.screen_w, self.screen_h = screen_size
        # Internal timestamps for debouncing/cooldowns
        self.last_left_click_ts = 0.0
        self.last_right_click_ts = 0.0
        self._right_arm_ts = 0.0     # thời điểm vừa vào tư thế “chuẩn bị right click”
        self._idx_down_ts = 0.0      # thời điểm index chuyển 1->0
        self._mid_down_ts = 0.0      # thời điểm middle chuyển 1->0
        
        self.last_double_click_ts = 0.0
       
        self.last_hotkey_ts = 0.0
        self.last_scroll_ts = 0.0
        self.last_zoom_ts = 0.0
        # Freeze movement around click moments
        self._freeze_until_ts: float = 0.0
        # For mouse smoothing (Kalman filter with fallback to EMA)
        try:
            self.cursor_filter = _CursorKalman()
        except Exception:
            # Fall back to simple EMA-based smoother if Kalman is unavailable
            self.cursor_filter = _CursorEMA(alpha=max(0.05, min(0.9, THR.move_smoothing)))
        # Last screen position to compute relative deltas
        self._prev_screen_xy: Tuple[int, int] | None = None
        # Movement grace to avoid interruptions caused by brief misclassification
        self._move_grace_left: int = 0
        # Previous finger state (for click transition detection)
        self._prev_st0: List[int] | None = None
        # Timestamp of the last left-tap for double-click detection
        self._last_left_tap_ts: float = 0.0
        # Hold counter for screenshot thumbs-up gesture
        
        # Previous depth metric for two-hand zoom (average z of both hands' tips)
        self._prev_zoom_depth: float | None = None
        # Two-hand zoom pose hold counter (frames)
        self._zoom_pose_frames: int = 0
        # Laser state: latched mode to prevent confusion with normal movement
        self._laser_pose_frames: int = 0  # frames accumulated in laser pose
        self._laser_latched: bool = False  # true when laser mode is active
        self._laser_just_latched: bool = False  # one-shot flag this frame
        self._laser_cancel_frames: int = 0  # frames accumulated in cancel pose
        # Velocity smoothing (EMA on relative deltas) and fractional accumulator
        self._vel_ema = np.array([0.0, 0.0], dtype=float)
        self._frac_acc = np.array([0.0, 0.0], dtype=float)
        # Absolute mode additional EMA state
        self._abs_ema_xy: Tuple[float, float] | None = None
        # Swipe gesture tracking for next/prev slide
        self._swipe_in_progress: bool = False
        self._swipe_start_pos: Tuple[int, int] | None = None
        self._swipe_direction: str | None = None  # 'right' or 'left'
        self._swipe_frames: int = 0
        self._swipe_total_dx: float = 0.0
        
        self._swipe_cooldown_until = 0.0  # timestamp chặn swipe kế tiếp
        self._swipe_post_lock_until = 0.0     # khóa chiều NGƯỢC 0.35s sau khi đã bắn
        
        self._last_raw_scr_xy: Tuple[int, int] | None = None
        self._still_frames: int = 0
        
        self._action_lock_until: float = 0.0  # khóa tạm thời để không bắn 2 hành động cùng lúc
        
        self._thumb_up_frames = 0
        self._thumb_prefreeze_until = 0.0
        
        self._pose_break_needed = False
        self._pose_break_frames = 0

    # ---------------- Low-level helpers ----------------
    @staticmethod
    def _landmark_to_px(landmark, frame_shape) -> Tuple[int, int]:
        h, w, _ = frame_shape
        return int(landmark.x * w), int(landmark.y * h)

    @staticmethod
    def _distance_norm(p1_xy: Tuple[int, int], p2_xy: Tuple[int, int], frame_shape) -> float:
        h, w, _ = frame_shape
        dx = (p1_xy[0] - p2_xy[0]) / float(w)
        dy = (p1_xy[1] - p2_xy[1]) / float(h)
        return float((dx * dx + dy * dy) ** 0.5)

    @staticmethod
    def _is_five_fingers(status: List[int]) -> bool:
        # Require all 5 fingers extended (including thumb)
        return bool(status[0] and status[1] and status[2] and status[3] and status[4])

    def _is_hand_spread_naturally(self, lm, frame_shape, status: List[int]) -> bool:
        """Check if hand has 5 fingers extended with natural spacing between them.
        
        This ensures fingers are spread out, not just extended but close together.
        """
        # First check all 5 fingers are extended
        if not self._is_five_fingers(status):
            return False
        
        # Get fingertip positions
        h, w, _ = frame_shape
        tips = [
            self._landmark_to_px(lm.landmark[4], frame_shape),   # thumb
            self._landmark_to_px(lm.landmark[8], frame_shape),   # index
            self._landmark_to_px(lm.landmark[12], frame_shape),  # middle
            self._landmark_to_px(lm.landmark[16], frame_shape),  # ring
            self._landmark_to_px(lm.landmark[20], frame_shape),  # pinky
        ]
        
        # Check minimum spacing between adjacent fingers (normalized by frame width)
        # Adjacent fingers should have reasonable distance indicating natural spread
        min_spacing_norm = 0.025  # ~2.5% of frame width minimum
        for i in range(len(tips) - 1):
            dist = self._distance_norm(tips[i], tips[i+1], frame_shape)
            if dist < min_spacing_norm:
                return False
        
        # Check that fingertips form a reasonably wide span
        # Distance from thumb to pinky should be significant
        thumb_to_pinky = self._distance_norm(tips[0], tips[4], frame_shape)
        min_hand_span = 0.15  # minimum 15% of frame diagonal
        if thumb_to_pinky < min_hand_span:
            return False
        
        return True

    def _is_pinch(self, lm, frame_shape) -> bool:
        p8 = self._landmark_to_px(lm.landmark[8], frame_shape)  # index tip
        p4 = self._landmark_to_px(lm.landmark[4], frame_shape)  # thumb tip
        dist = self._distance_norm(p8, p4, frame_shape)
        return dist < THR.pinch_norm_thresh

    def _is_ok_sign(self, lm, frame_shape, status: List[int]) -> bool:
        """Return True if hand forms OK sign:
        - Thumb and index finger pinched together (forming circle)
        - Middle, ring, and pinky fingers extended and separated
        """
        # First check if thumb and index are pinched
        if not self._is_pinch(lm, frame_shape):
            return False
        
        # Check that middle, ring, and pinky are extended
        # status: [index, middle, ring, pinky, thumb]
        middle_ext = status[1] == 1
        ring_ext = status[2] == 1
        pinky_ext = status[3] == 1
        
        if not (middle_ext and ring_ext and pinky_ext):
            return False
        
        # Additional check: ensure these 3 fingers are reasonably separated
        tip_12 = self._landmark_to_px(lm.landmark[12], frame_shape)  # middle tip
        tip_16 = self._landmark_to_px(lm.landmark[16], frame_shape)  # ring tip
        tip_20 = self._landmark_to_px(lm.landmark[20], frame_shape)  # pinky tip
        
        # Check spacing between adjacent extended fingers
        dist_12_16 = self._distance_norm(tip_12, tip_16, frame_shape)
        dist_16_20 = self._distance_norm(tip_16, tip_20, frame_shape)
        
        # Minimum spacing to ensure fingers are separated, not bunched together
        min_spacing = 0.020  # 2% of frame diagonal
        
        return (dist_12_16 >= min_spacing and dist_16_20 >= min_spacing)
    
    # ---------------- Detection entrypoint ----------------
    def detect(
        self,
        frame_shape,
        hand_infos: List[HandInfo],
        traces: Dict[int, List[Tuple[int, int]]],
    ) -> List[dict]:
        """Return a list of action dicts like {"type": "left_click"}.

        Known action types:
        - move_mouse {x, y}
        - left_click, right_click, double_click, screenshot
        - next_slide, prev_slide, laser_pointer, start_slideshow
        - zoom_in, zoom_out, scroll_up, scroll_down
        """
        actions: List[dict] = []
        now = time.time()
        # Nếu đang bị khóa bởi 1 hành động trước đó, chỉ cho vẽ info/mode; chặn click/screenshot
        lock_active = (now < self._action_lock_until)

        # We'll collect movement as a candidate and only emit it if no other
        # higher-priority action is chosen in this frame.
        move_act: dict | None = None
        prev_tracking = (self._move_grace_left > 0)
        movement_just_started = False

        # ---------------- GLOBAL ----------------
        if len(hand_infos) >= 1:
            h0 = hand_infos[0]
            lm0 = h0.lm
            st0 = h0.status
            
            # Move mouse:
            # - Allow movement when only index is extended among non-thumb fingers
            # - Not in pinch (index-thumb touching)
            # - IGNORE thumb state to prevent interruptions from natural thumb movements
            pinch_now = self._is_pinch(lm0, frame_shape)
                
            self._thumb_up_frames = self._thumb_up_frames + 1 if st0[4] == 1 else 0
            thumb_open_stable = (self._thumb_up_frames >= 2)
            
            # --- STOP cursor immediately if thumb opens (prepares for click) ---
            thumb_open = (st0[4] == 1)
            if thumb_open and (not self._laser_latched):
                # instant pre-freeze (không cho move trong ~0.10s)
                self._thumb_prefreeze_until = now + 0.10
                if thumb_open_stable:
                    self._move_grace_left = 0          # ngắt grace để không kéo trỏ đi nữa
                    self._vel_ema[:] = 0.0             # reset lọc vận tốc (relative)
                    self._frac_acc[:] = 0.0            # reset tích lũy phần lẻ (relative)
                    self._abs_ema_xy = None            # bỏ EMA absolute để không “trôi”
                    self._prev_screen_xy = None        # tránh bước delta bất ngờ ở khung sau

            # Simplified move_pose: only check index extended + other fingers folded + not pinching
            # Do NOT check thumb state to avoid interruptions
            move_pose = (st0[0] == 1 and st0[1] == 0 and st0[2] == 0 and st0[3] == 0 and (not pinch_now))
            # Grace-based continuation: if already tracking, be even more permissive
            # This creates smooth continuous tracking even with minor misdetections
            if self._move_grace_left > 0:
                # Continue if index is still somewhat up (even if other conditions fluctuate)
                if st0[0] == 1 and not pinch_now:
                    move_pose = True
            # Laser Pointer pose: index + middle + ring extended, pinky + thumb folded.
            laser_pose = (st0[0] == 1 and st0[1] == 1 and st0[2] == 1 and st0[3] == 0 and st0[4] == 0)
            # Build laser activity: require the pose to be held briefly before activation
            LASER_HOLD_FRAMES = 5  # tăng nhẹ để tránh latch nhầm khi chuyển tư thế
            if laser_pose:
                self._laser_pose_frames = min(30, self._laser_pose_frames + 1)
            else:
                self._laser_pose_frames = max(0, self._laser_pose_frames - 1)
            # Latch when threshold reached (one-shot this frame)
            self._laser_just_latched = False
            if (not self._laser_latched) and (self._laser_pose_frames >= LASER_HOLD_FRAMES):
                self._laser_latched = True
                self._laser_just_latched = True
                self._laser_cancel_frames = 0
                
            # Cancel CHỈ khi: open palm (5 ngón đều duỗi) HOẶC nắm đấm
            five_open_full = bool(st0[0] and st0[1] and st0[2] and st0[3] and st0[4])
            fist = bool((st0[0]==0) and (st0[1]==0) and (st0[2]==0) and (st0[3]==0) and (st0[4]==0))
            CANCEL_HOLD_FRAMES = 6

            if self._laser_latched and (five_open_full or fist):
                self._laser_cancel_frames = min(30, self._laser_cancel_frames + 1)
                if self._laser_cancel_frames >= CANCEL_HOLD_FRAMES:
                    self._laser_latched = False
                    self._laser_cancel_frames = 0
            else:
                self._laser_cancel_frames = max(0, self._laser_cancel_frames - 1)

            # Compute freeze state: only freeze during actual freeze window (after clicks)
            # Do NOT freeze just because of finger pose - let move detection handle it
            is_frozen = ((now < self._freeze_until_ts) or (now < self._thumb_prefreeze_until)) and not self._laser_latched
            # If frozen, clear grace so pointer remains still
            if is_frozen:
                self._move_grace_left = 0
                # Reset smoothing accumulators to avoid burst after freeze
                self._vel_ema[:] = 0.0
                self._frac_acc[:] = 0.0
                self._abs_ema_xy = None
            elif self._laser_latched or move_pose or self._move_grace_left > 0:
                # While laser is latched, only allow laser movement (suppress normal movement toggles)
                if self._laser_latched or laser_pose:
                    self._move_grace_left = THR.move_grace_frames
                elif move_pose:
                    self._move_grace_left = THR.move_grace_frames
                else:
                    # Graceful degradation: keep tracking with reduced grace
                    self._move_grace_left -= 1
                    
                movement_just_started = (move_pose and not prev_tracking)
                self._movement_just_started = movement_just_started
                
                x_px, y_px = self._landmark_to_px(lm0.landmark[8], frame_shape)
                # Kalman/EMA smoothing for steadier cursor
                kx, ky = self.cursor_filter.update(x_px, y_px)
                fh, fw, _ = frame_shape
                scr_x = int(kx / fw * self.screen_w)
                scr_y = int(ky / fh * self.screen_h)
                if PTR.mode == 'relative':
                    # Compute delta from previous screen position
                    if self._prev_screen_xy is None:
                        self._prev_screen_xy = (scr_x, scr_y)
                    dx_raw = scr_x - self._prev_screen_xy[0]
                    dy_raw = scr_y - self._prev_screen_xy[1]
                    # Deadzone to ignore tiny jitter (slightly larger while laser is latched)
                    local_deadzone = PTR.deadzone_px + (1.2 if self._laser_latched else 0.0)
                    if abs(dx_raw) < local_deadzone and abs(dy_raw) < local_deadzone:
                        dx_raw = 0
                        dy_raw = 0
                    # Clamp max step to avoid sudden jumps (tighter clamp while laser is latched)
                    local_max = PTR.max_step_px * (0.5 if self._laser_latched else 1.0)
                    dx_raw = float(max(-local_max, min(local_max, dx_raw)))
                    dy_raw = float(max(-local_max, min(local_max, dy_raw)))
                    
                    # Dynamic EMA smoothing on velocity (relative deltas)
                    mag = float((dx_raw * dx_raw + dy_raw * dy_raw) ** 0.5)
                    t = min(1.0, mag / float(PTR.vel_ema_transition_px)) if PTR.vel_ema_transition_px > 0 else 1.0
                    alpha = float(PTR.vel_ema_alpha_min + (PTR.vel_ema_alpha_max - PTR.vel_ema_alpha_min) * t)
                    ax = 1.0 - alpha
                    self._vel_ema[0] = self._vel_ema[0] * ax + dx_raw * alpha
                    self._vel_ema[1] = self._vel_ema[1] * ax + dy_raw * alpha
                    # Apply sensitivity and fractional accumulation for sub-pixel precision
                    sens_eff = float(PTR.sensitivity) * (0.45 if self._laser_latched else 1.0)
                    out_fx = self._vel_ema[0] * sens_eff + self._frac_acc[0]
                    out_fy = self._vel_ema[1] * sens_eff + self._frac_acc[1]
                    dx = int(round(out_fx))
                    dy = int(round(out_fy))
                    self._frac_acc[0] = out_fx - dx
                    self._frac_acc[1] = out_fy - dy
                    self._prev_screen_xy = (scr_x, scr_y)
                    if dx != 0 or dy != 0:
                        move_act = {"type": "move_mouse", "dx": dx, "dy": dy, "label": ("Laser Move" if self._laser_latched else "Move")}
                else:
                    # Additional EMA smoothing for absolute mapping
                    # --- measure in screen coords ---
                    fh, fw, _ = frame_shape
                    scr_x = int(kx / fw * self.screen_w)
                    scr_y = int(ky / fh * self.screen_h)

                    # --- adaptive EMA: alpha lớn khi gần-đứng-yên để bắt dính nhanh ---
                    base_alpha = float(PTR.abs_ema_alpha)         # cấu hình gốc
                    if self._last_raw_scr_xy is None:
                        self._last_raw_scr_xy = (scr_x, scr_y)

                    dx_raw = scr_x - self._last_raw_scr_xy[0]
                    dy_raw = scr_y - self._last_raw_scr_xy[1]
                    mag_raw = (dx_raw*dx_raw + dy_raw*dy_raw) ** 0.5

                    # nếu chuyển động rất nhỏ, tăng alpha để giảm đuôi
                    if mag_raw < 2.5:
                        alpha_abs = min(0.60, base_alpha + 0.30)
                        self._still_frames += 1
                    else:
                        # chuyển động lớn: boost thêm để đáp ứng nhanh, không bị ì
                        boost = min(0.35, mag_raw * 0.015)  #  ~ +0.0 .. +0.35 theo độ lớn
                        alpha_abs = max(base_alpha, min(0.85, base_alpha + boost))
                        self._still_frames = 0
                        
                    if self._still_frames >= 1:
                        self._abs_ema_xy = (float(scr_x), float(scr_y))
                        ex, ey = float(scr_x), float(scr_y)
                        self._vel_ema[:] = 0.0
                        self._frac_acc[:] = 0.0

                    # EMA absolute
                    if self._abs_ema_xy is None:
                        self._abs_ema_xy = (float(scr_x), float(scr_y))

                    ex = (self._abs_ema_xy[0] * (1.0 - alpha_abs)) + float(scr_x) * alpha_abs
                    ey = (self._abs_ema_xy[1] * (1.0 - alpha_abs)) + float(scr_y) * alpha_abs
                    self._abs_ema_xy = (ex, ey)

                    # --- zero-velocity SNAP: nếu yên 2 khung liên tiếp, dán thẳng vào đo ---
                    if self._still_frames >= 2:
                        self._abs_ema_xy = (float(scr_x), float(scr_y))
                        ex, ey = float(scr_x), float(scr_y)
                        # xóa quán tính
                        self._vel_ema[:] = 0.0
                        self._frac_acc[:] = 0.0

                    # --- SNAP ngay frame đầu khi vừa khởi động Move ---
                    if PTR.mode != 'relative':
                        if self._prev_screen_xy is None or getattr(self, "_movement_just_started", False):
                            self._abs_ema_xy = (float(scr_x), float(scr_y))
                            ex, ey = float(scr_x), float(scr_y)
                            move_act = {"type": "move_mouse", "x": int(ex), "y": int(ey), "label": "SnapStart"}
                            self._prev_screen_xy = (int(ex), int(ey))
                            self._abs_silent_frames = 0
                        else:
                            dxg = abs(int(ex) - self._prev_screen_xy[0])
                            dyg = abs(int(ey) - self._prev_screen_xy[1])
                            gate = 3
                            silent = getattr(self, "_abs_silent_frames", 0)
                            if dxg > gate or dyg > gate or silent >= 4:
                                label = "Laser Move" if self._laser_latched else "Move"
                                move_act = {"type": "move_mouse", "x": int(ex), "y": int(ey), "label": label}
                                self._prev_screen_xy = (int(ex), int(ey))
                                self._abs_silent_frames = 0
                            else:
                                self._abs_silent_frames = silent + 1
                                
                    self._last_raw_scr_xy = (scr_x, scr_y)

            # Click gestures per user spec (use temporal transitions):
            # Left Click: (index + thumb extended, others folded) THEN index folds (thumb stays extended)
            # Right Click: (index + middle + thumb extended, ring+pinky folded) THEN index+middle fold (thumb stays extended)
            # Double Click: two Left Click taps within a short window

            # While laser is latched, suppress click transitions to avoid conflicts
            if self._laser_latched:
                pass
            elif (not lock_active) \
                and (not self._is_hand_spread_naturally(lm0, frame_shape, st0)) \
                and (self._prev_st0 is not None):
                prev = self._prev_st0
                cur = st0
                clicked_this_frame = False
        
                # ---- RIGHT CLICK (ngónn cái + ngón trỏ + ngón giữa mở, 2 ngón gập xuống) ----
                right_arm_pose = (cur[0] == 1 and cur[1] == 1 and cur[4] == 1 and cur[2] == 0 and cur[3] == 0)
                if right_arm_pose:
                    self._right_arm_ts = now

                # Bắt cạnh xuống 1->0 cho index & middle (không cần cùng khung)
                if (prev[0] == 1 and cur[0] == 0):
                    self._idx_down_ts = now
                if (prev[1] == 1 and cur[1] == 0):
                    self._mid_down_ts = now

                within = getattr(TIM, "right_tap_window_s", 0.28)
                armed  = (now - self._right_arm_ts) < 0.60
                ready  = ((now - self._idx_down_ts) < within) and ((now - self._mid_down_ts) < within)
                if thumb_open_stable and armed and ready and ((now - self.last_right_click_ts) > TIM.debounce_right_click_s):
                    actions.append({"type": "right_click", "label": "Right Click"})
                    self.last_right_click_ts = now
                    clicked_this_frame = True
                    self._action_lock_until = now + 0.12  # khoá ngắn để không bắn thêm left trong/đúng ngay sau frame này
                    self._freeze_until_ts = max(self._freeze_until_ts, now + 0.15)  # freeze nhẹ để menu chuột phải hiện ổn định

                # ---- LEFT / DOUBLE CLICK ----                        
                is_left_tap = (prev[0] == 1 and cur[0] == 0 and thumb_open_stable and (now - self._right_arm_ts) > 0.25 and (not pinch_now))

                if (not clicked_this_frame) and is_left_tap:
                    # Double = 2 tap trái gần nhau; cửa sổ hơi rộng để dễ bấm
                    DOUBLE_MAX_GAP = 0.50  # giãn nhẹ để dễ double
                    if ((now - self._last_left_tap_ts) < DOUBLE_MAX_GAP) and ((now - self.last_double_click_ts) > 0.60):
                        actions.append({"type": "double_click", "label": "Double Click"})
                        self.last_double_click_ts = now
                        self._last_left_tap_ts = 0.0
                        clicked_this_frame = True
                        self._action_lock_until = now + 0.12
                        self._freeze_until_ts = max(self._freeze_until_ts, now + 0.22)
                    elif ((now - self.last_left_click_ts) > TIM.debounce_click_s):
                        actions.append({"type": "left_click", "label": "Left Click"})
                        self.last_left_click_ts = now
                        self._last_left_tap_ts = now
                        clicked_this_frame = True
                        self._action_lock_until = now + 0.10
                        self._freeze_until_ts = max(self._freeze_until_ts, now + 0.10)

        # If no hand is detected but we still have grace, continue with predicted motion
        elif self._move_grace_left > 0 and self._prev_screen_xy is not None:
            self._move_grace_left -= 1
            # Predict next cursor position without new measurement
            pkx, pky = self.cursor_filter.predict_only()
            fh, fw, _ = frame_shape
            scr_x = int(pkx / fw * self.screen_w)
            scr_y = int(pky / fh * self.screen_h)
            if PTR.mode == 'relative':
                dx_raw = float(scr_x - self._prev_screen_xy[0])
                dy_raw = float(scr_y - self._prev_screen_xy[1])
                if abs(dx_raw) < PTR.deadzone_px and abs(dy_raw) < PTR.deadzone_px:
                    dx_raw = 0.0; dy_raw = 0.0
                dx_raw = float(max(-PTR.max_step_px, min(PTR.max_step_px, dx_raw)))
                dy_raw = float(max(-PTR.max_step_px, min(PTR.max_step_px, dy_raw)))
                # Continue using dynamic EMA to keep motion smooth during grace
                mag = float((dx_raw * dx_raw + dy_raw * dy_raw) ** 0.5)
                t = min(1.0, mag / float(PTR.vel_ema_transition_px)) if PTR.vel_ema_transition_px > 0 else 1.0
                alpha = float(PTR.vel_ema_alpha_min + (PTR.vel_ema_alpha_max - PTR.vel_ema_alpha_min) * t)
                ax = 1.0 - alpha
                self._vel_ema[0] = self._vel_ema[0] * ax + dx_raw * alpha
                self._vel_ema[1] = self._vel_ema[1] * ax + dy_raw * alpha
                sens_eff = float(PTR.sensitivity) * (0.45 if self._laser_latched else 1.0)
                out_fx = self._vel_ema[0] * sens_eff + self._frac_acc[0]
                out_fy = self._vel_ema[1] * sens_eff + self._frac_acc[1]
                dx = int(round(out_fx))
                dy = int(round(out_fy))
                self._frac_acc[0] = out_fx - dx
                self._frac_acc[1] = out_fy - dy
                self._prev_screen_xy = (scr_x, scr_y)
                if dx != 0 or dy != 0:
                    move_act = {"type": "move_mouse", 
                                "dx": dx, 
                                "dy": dy, 
                                "label": ("Laser Move" if self._laser_latched else "Move"),
                    }
            else:
                # Smooth absolute predictions too
                # Smooth absolute predictions with zero-lag stop
                base_alpha = float(PTR.abs_ema_alpha)
                if getattr(self, "_last_raw_scr_xy", None) is None:
                    self._last_raw_scr_xy = (scr_x, scr_y)

                dx_raw = scr_x - self._last_raw_scr_xy[0]
                dy_raw = scr_y - self._last_raw_scr_xy[1]
                mag_raw = (dx_raw*dx_raw + dy_raw*dy_raw) ** 0.5

                # Adaptive alpha + "still" counter
                still_frames = getattr(self, "_still_frames", 0)
                if mag_raw < 2.5:
                    alpha_abs = min(0.60, base_alpha + 0.30)  # bắt dính nhanh khi gần đứng yên
                    still_frames += 1
                else:
                    alpha_abs = base_alpha
                    still_frames = 0
                self._still_frames = still_frames

                # Nếu gần như đứng yên: snap ngay và xoá quán tính
                if still_frames >= 1:
                    self._abs_ema_xy = (float(scr_x), float(scr_y))
                    ex, ey = float(scr_x), float(scr_y)
                    self._vel_ema[:] = 0.0
                    self._frac_acc[:] = 0.0

                # EMA khi còn đang di chuyển
                if self._abs_ema_xy is None:
                    self._abs_ema_xy = (float(scr_x), float(scr_y))
                ex = (self._abs_ema_xy[0] * (1.0 - alpha_abs)) + float(scr_x) * alpha_abs
                ey = (self._abs_ema_xy[1] * (1.0 - alpha_abs)) + float(scr_y) * alpha_abs
                self._abs_ema_xy = (ex, ey)

                # Nếu đứng yên 2 khung: “đóng đinh" lần nữa (belt & suspenders)
                if still_frames >= 2:
                    self._abs_ema_xy = (float(scr_x), float(scr_y))
                    ex, ey = float(scr_x), float(scr_y)
                    self._vel_ema[:] = 0.0
                    self._frac_acc[:] = 0.0

                move_act = {"type": "move_mouse", "x": int(ex), "y": int(ey), "label": "Move"}
                self._last_raw_scr_xy = (scr_x, scr_y)


        # Store current finger state for next-frame transition detection
        if len(hand_infos) >= 1:
            self._prev_st0 = hand_infos[0].status.copy()

        else:
            self._prev_st0 = None

        # ---------------- LOCAL (PowerPoint) ----------------
        # Check if two-hand mode is active (for zoom)
        # When two hands are detected, disable single-hand gestures to avoid conflicts
        two_hand_mode_active = False
        if len(hand_infos) == 2 and (not self._laser_latched):
            st0 = hand_infos[0].status
            st1 = hand_infos[1].status
            # Two-hand zoom gesture: both hands with index + thumb extended
            two_hand_zoom_pose = (st0[0] == 1 and st0[4] == 1 and st1[0] == 1 and st1[4] == 1)
            # Also require the two hand centers to be sufficiently far apart
            c0 = hand_infos[0].center
            c1 = hand_infos[1].center
            center_dist_norm = self._distance_norm(c0, c1, frame_shape)
            MIN_TWO_HAND_CENTER_DIST = 0.12  # ~12% of frame diagonal
            # Require pose to be held for a few frames before activating two-hand mode
            ZOOM_HOLD_FRAMES = 3
            if two_hand_zoom_pose and center_dist_norm >= MIN_TWO_HAND_CENTER_DIST:
                self._zoom_pose_frames = min(30, self._zoom_pose_frames + 1)
            else:
                self._zoom_pose_frames = 0

            if self._zoom_pose_frames >= ZOOM_HOLD_FRAMES and center_dist_norm >= MIN_TWO_HAND_CENTER_DIST:
                two_hand_mode_active = True
                actions.append({"type": "info", "label": "Two-hand mode: Zoom active"})
                # Reset single-hand gesture tracking to prevent conflicts
                if self._swipe_in_progress:
                    self._swipe_in_progress = False
                    self._swipe_start_pos = None
                    self._swipe_direction = None
                    self._swipe_frames = 0
                    self._swipe_total_dx = 0.0

        # Horizontal swipe with five fingers spread naturally -> Next/Prev slide (hand 0)
        # ONLY when single hand is detected (not in two-hand mode)
        if len(hand_infos) == 1 and not two_hand_mode_active:
            st0 = hand_infos[0].status
            lm0 = hand_infos[0].lm
            hand_spread = self._is_hand_spread_naturally(lm0, frame_shape, st0)
            hand_center = hand_infos[0].center

            # Check general cooldown/lock trước khi start mới (ngăn spam)
            if (now < self._swipe_cooldown_until) or (now < self._swipe_post_lock_until):
                if hand_spread:
                    actions.append({"type": "info", "label": "Swipe LOCKED (cooldown)"})
                # Không track nếu locked
                if self._swipe_in_progress:
                    self._swipe_in_progress = False  # Force reset nếu đang progress nhưng locked
                    self._swipe_start_pos = None
                    self._swipe_direction = None
                    self._swipe_frames = 0
                    self._swipe_total_dx = 0.0

            else:
                # Start tracking swipe when hand is naturally spread AND not locked
                if hand_spread and not self._swipe_in_progress and not self._pose_break_needed:
                    self._swipe_in_progress = True
                    self._swipe_start_pos = hand_center
                    self._swipe_direction = None
                    self._swipe_frames = 0
                    self._swipe_total_dx = 0.0
                
                # Continue tracking if swipe is in progress
                elif self._swipe_in_progress:
                    if hand_spread and self._swipe_start_pos is not None:
                        self._swipe_frames += 1
                        
                        # dx theo những gì người dùng nhìn trên màn hình
                        dx_current = hand_center[0] - self._swipe_start_pos[0]
                        if not VIDEO.flip_horizontal:
                            dx_current = -dx_current

                        # Cộng dồn smooth
                        if self._swipe_frames > 1:
                            self._swipe_total_dx = self._swipe_total_dx * 0.7 + dx_current * 0.3
                        else:
                            self._swipe_total_dx = dx_current

                        # Khóa hướng sớm (sau 3 frames)
                        if self._swipe_direction is None and self._swipe_frames >= 3:
                            if abs(self._swipe_total_dx) > 15:
                                self._swipe_direction = 'right' if self._swipe_total_dx > 0 else 'left'
                        
                        MIN_SWIPE_DISTANCE = 80  # Tăng nhẹ nếu cần, nhưng giữ dễ trigger
                        MIN_SWIPE_FRAMES = 7     # Tăng để yêu cầu gesture dài hơn (chống nhạy)
                        MAX_SWIPE_FRAMES = 30    # Giảm để timeout nhanh hơn
                        SWIPE_COOLDOWN_S = 1.0   # Tăng cooldown chính (1 giây)
                        
                        trigger_swipe = False
                        swipe_type = None
                        swipe_label = None
                        
                        if (self._swipe_direction is not None and
                            self._swipe_frames >= MIN_SWIPE_FRAMES and 
                            self._swipe_frames <= MAX_SWIPE_FRAMES and
                            abs(self._swipe_total_dx) >= MIN_SWIPE_DISTANCE):
                            
                            if self._swipe_direction == 'left':  
                                swipe_type, swipe_label = "prev_slide", "Prev Slide"
                            elif self._swipe_direction == 'right':  
                                swipe_type, swipe_label = "next_slide", "Next Slide"
                            
                            trigger_swipe = True

                        if trigger_swipe and (now >= self._swipe_cooldown_until):
                            actions.append({"type": swipe_type, "label": swipe_label})
                            
                            # Cooldown kiểu "until"
                            self._swipe_cooldown_until = now + SWIPE_COOLDOWN_S
                            self.last_hotkey_ts = now  # Sync debounce chung
                            
                            self._swipe_post_lock_until = now + 0.5  # Lock cả 2 chiều 0.5s
                            
                            # Chặn click rơi sau khi swipe (loại bỏ nhảy 2 slide)
                            self._action_lock_until = now + 0.60      # khoá detect click ~0.4s
                            self._freeze_until_ts = max(self._freeze_until_ts, now + 0.20)  # giữ trỏ đứng yên ngắn
                            self._last_left_tap_ts = 0.0
                            self._idx_down_ts = self._mid_down_ts = self._right_arm_ts = 0.0
                            
                            # Reset NGAY LẬP TỨC sau trigger
                            self._swipe_in_progress = False
                            self._swipe_start_pos = None
                            self._swipe_direction = None
                            self._swipe_frames = 0
                            self._swipe_total_dx = 0.0
                            
                            # Yêu cầu pose-break: phải rời open-palm một nhịp rồi mới cho swipe mới
                            self._pose_break_needed = True
                            self._pose_break_frames = 0
                            
                        elif self._swipe_frames > MAX_SWIPE_FRAMES:
                            # Timeout reset
                            self._swipe_in_progress = False
                            self._swipe_start_pos = None
                            self._swipe_direction = None
                            self._swipe_frames = 0
                            self._swipe_total_dx = 0.0
                    else:
                        # Reset nếu hand không spread
                        self._swipe_in_progress = False
                        self._swipe_start_pos = None
                        self._swipe_direction = None
                        self._swipe_frames = 0
                        self._swipe_total_dx = 0.0
                        
                # --- Pose-break bookkeeping: yêu cầu rời tư thế open-palm trước khi cho swipe mới ---
                if not hand_spread:
                    self._pose_break_frames = min(10, self._pose_break_frames + 1)
                    if self._pose_break_frames >= 2:
                        self._pose_break_needed = False
                else:
                    if not self._swipe_in_progress:
                        # vẫn đang giữ mở tay nhưng đã bắn xong → yêu cầu pose break
                        self._pose_break_needed = True
                        self._pose_break_frames = 0
                
                # Visual feedback
                if self._swipe_in_progress and self._swipe_direction:
                    progress_pct = min(100, int(abs(self._swipe_total_dx) / MIN_SWIPE_DISTANCE * 100))
                    actions.append({"type": "info", "label": f"Swipe {self._swipe_direction} {progress_pct}%"})
                elif hand_spread:
                    actions.append({"type": "info", "label": "Hand ready - swipe left/right"})
                        
            # Now only horizontal swipes with 5 fingers (right/left) are used for slide navigation.
            # ONLY when single hand is detected (not in two-hand mode)
            if len(hand_infos) == 1 and not two_hand_mode_active:
                if self._laser_just_latched and (now - self.last_hotkey_ts) > TIM.debounce_hotkey_s:
                    actions.append({"type": "laser_pointer", "label": "Laser Pointer"})
                    self.last_hotkey_ts = now
                # While latched, emit an info label so the user sees Laser ON even when stationary
                if self._laser_latched:
                    actions.append({"type": "info", "label": "Laser ON"})
                else:
                    # If we are close to latching, show progress
                    if self._laser_pose_frames > 0:
                        actions.append({"type": "info", "label": f"Laser pose {self._laser_pose_frames}/5"})

            # Start slideshow: OK sign (thumb+index pinched, middle+ring+pinky extended)
            # ONLY when single hand is detected (not in two-hand mode)
            if len(hand_infos) == 1 and not two_hand_mode_active:
                if self._is_ok_sign(hand_infos[0].lm, frame_shape, hand_infos[0].status) and (now - self.last_hotkey_ts) > TIM.debounce_hotkey_s:
                    actions.append({"type": "start_slideshow", "label": "Start SlideShow (F5)"})
                    self.last_hotkey_ts = now

        # Zoom: only when exactly two hands are present and the pose has been held sufficiently
        if len(hand_infos) == 2 and (not self._laser_latched) and (now - self.last_zoom_ts) > TIM.zoom_cooldown_s:
            st0 = hand_infos[0].status
            st1 = hand_infos[1].status
            # Require index + thumb extended for both hands
            hands_ready = (st0[0] == 1 and st0[4] == 1 and st1[0] == 1 and st1[4] == 1)
            # Also require hands far enough apart to avoid ghost duplicate hand issues
            c0 = hand_infos[0].center
            c1 = hand_infos[1].center
            center_dist_norm = self._distance_norm(c0, c1, frame_shape)
            MIN_TWO_HAND_CENTER_DIST = 0.12  # ~12% of frame diagonal
            ZOOM_HOLD_FRAMES = 3
            if hands_ready and self._zoom_pose_frames >= ZOOM_HOLD_FRAMES and center_dist_norm >= MIN_TWO_HAND_CENTER_DIST:
                lm0 = hand_infos[0].lm
                lm1 = hand_infos[1].lm
                p0 = self._landmark_to_px(lm0.landmark[8], frame_shape)  # index tip hand 0
                p1 = self._landmark_to_px(lm1.landmark[8], frame_shape)  # index tip hand 1
                # Require a sufficiently large baseline separation between index fingertips
                d_now = float(np.linalg.norm(np.array(p0) - np.array(p1)))
                d_now_norm = self._distance_norm(p0, p1, frame_shape)
                MIN_TWO_HAND_BASE_SEP = 0.12  # ~12% of frame diagonal
                if d_now_norm >= MIN_TWO_HAND_BASE_SEP:
                    # Initialize previous distance if needed
                    if self._prev_zoom_depth is None:
                        self._prev_zoom_depth = d_now
                    else:
                        # Positive delta = hands moving apart => Zoom In; negative => Zoom Out
                        delta = d_now - float(self._prev_zoom_depth)
                        step = max(1.0, float(THR.zoom_delta_px))
                        steps = int(abs(delta) / step)
                        # Limit how many zoom steps we trigger per frame to avoid bursts
                        steps = int(min(3, steps))
                        if steps > 0:
                            if delta > 0:
                                for _ in range(steps):
                                    actions.append({"type": "zoom_in", "label": "Zoom In"})
                            else:
                                for _ in range(steps):
                                    actions.append({"type": "zoom_out", "label": "Zoom Out"})
                            self.last_zoom_ts = now
                            self._prev_zoom_depth = d_now
                else:
                    self._prev_zoom_depth = None
            else:
                self._prev_zoom_depth = None
                
        # After higher-priority actions (clicks, screenshots, local hotkeys),
        # if no action has been chosen this frame, emit the movement action.
        if move_act is not None:
            # Nếu chưa có hành động “nặng” (non-info) thì vẫn chèn move,
            # để 'info' như "Laser ON" không chặn di chuyển.
            has_non_info = any(a.get("type") not in ("info",) for a in actions)
            if not has_non_info:
                actions.insert(0, move_act)
        return actions


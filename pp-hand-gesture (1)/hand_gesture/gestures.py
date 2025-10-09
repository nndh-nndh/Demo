"""Gesture detection logic.

This module converts hand landmarks and short motion traces into a list of
high-level actions that the application can execute. It implements the gestures
defined in the project document:
- GLOBAL: move mouse, left/right/double click, screenshot
- LOCAL (PowerPoint): next/prev slide, laser pointer, start slideshow, zoom in/out,
  scroll up/down

The detector uses simple geometric heuristics + small temporal windows and
cooldowns (debouncing) for stability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import time

import numpy as np
import cv2

from .config import THR, TIM, PTR


@dataclass
class HandInfo:
    """Simple container representing a tracked hand in a single frame."""
    lm: any  # MediaPipe landmarks object (kept generic to avoid direct import)
    center: Tuple[int, int]
    status: List[int]  # [index, middle, ring, pinky, thumb], 1=extended, 0=folded


class GestureDetector:
    """Detect gestures and produce executable actions.

    Usage:
        detector = GestureDetector(screen_size=(w, h))
        actions = detector.detect(frame_shape, hand_infos, traces)
        for a in actions:
            ... execute a ...
    """

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        self.screen_w, self.screen_h = screen_size
        # Internal timestamps for debouncing/cooldowns
        self.last_left_click_ts = 0.0
        self.last_right_click_ts = 0.0
        self.last_double_click_ts = 0.0
        self.last_screenshot_ts = 0.0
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
        self._screenshot_hold: int = 0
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

    def _is_thumbs_up(self, lm, frame_shape) -> bool:
        """Return True if the hand forms a clear thumbs-up:
        - Only thumb extended (others folded)
        - Thumb direction pointing upward (tip above MCP by a margin)
        """
        # Finger statuses based on landmarks to avoid depending on external state
        # Build a local status array:
        h, w, _ = frame_shape
        # Helper to check extension (tip above pip for non-thumb)
        def ext(tip, pip):
            return lm.landmark[tip].y < lm.landmark[pip].y
        idx_ext = ext(8, 6)
        mid_ext = ext(12, 10)
        ring_ext = ext(16, 14)
        pink_ext = ext(20, 18)
        # Thumb direction: tip(4) vs mcp base(2)
        thumb_tip = lm.landmark[4]
        thumb_mcp = lm.landmark[2]
        # y decreases upward; require significant upward component
        dy = (thumb_tip.y - thumb_mcp.y)
        thumb_up = dy < -0.05  # at least ~5% of frame height upward
        # Thumb extended: horizontal spread approximation as before
        thumb_ext = 1 if abs(lm.landmark[4].x - lm.landmark[2].x) > abs(lm.landmark[3].x - lm.landmark[2].x) else 0
        only_thumb = (not idx_ext) and (not mid_ext) and (not ring_ext) and (not pink_ext) and (thumb_ext == 1)
        return bool(only_thumb and thumb_up)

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
        # We'll collect movement as a candidate and only emit it if no other
        # higher-priority action is chosen in this frame.
        move_act: dict | None = None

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
            # Simplified move_pose: only check index extended + other fingers folded + not pinching
            # Do NOT check thumb state to avoid interruptions
            move_pose = (
                st0[0] == 1  # index extended
                and st0[1] == 0 and st0[2] == 0 and st0[3] == 0  # middle, ring, pinky folded
                and not pinch_now  # not pinching
            )
            # Grace-based continuation: if already tracking, be even more permissive
            # This creates smooth continuous tracking even with minor misdetections
            if self._move_grace_left > 0:
                # Continue if index is still somewhat up (even if other conditions fluctuate)
                move_pose_grace = (st0[0] == 1 and not pinch_now)
                if move_pose_grace:
                    move_pose = True
            # Laser Pointer pose: 3 fingers (index + middle + ring extended) with pinky folded.
            # We IGNORE the thumb state to make detection robust across hand orientations.
            laser_pose = (st0[0] == 1 and st0[1] == 1 and st0[2] == 1 and st0[3] == 0)
            # Build laser activity: require the pose to be held briefly before activation
            LASER_HOLD_FRAMES = 3  # fewer frames for responsiveness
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
            # Cancel pose: either open palm (five fingers) or fist (no fingers)
            five_open = bool(st0[0] and st0[1] and st0[2] and st0[3])
            none_open = bool((st0[0] == 0) and (st0[1] == 0) and (st0[2] == 0) and (st0[3] == 0) and (st0[4] == 0))
            CANCEL_HOLD_FRAMES = 6
            if self._laser_latched and (five_open or none_open):
                self._laser_cancel_frames = min(30, self._laser_cancel_frames + 1)
                if self._laser_cancel_frames >= CANCEL_HOLD_FRAMES:
                    self._laser_latched = False
                    self._laser_cancel_frames = 0
            else:
                self._laser_cancel_frames = max(0, self._laser_cancel_frames - 1)

            # Compute freeze state: only freeze during actual freeze window (after clicks)
            # Do NOT freeze just because of finger pose - let move detection handle it
            is_frozen = (now < self._freeze_until_ts) and not self._laser_latched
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
                    alpha_abs = float(PTR.abs_ema_alpha)
                    if self._abs_ema_xy is None:
                        self._abs_ema_xy = (float(scr_x), float(scr_y))
                    ex = (self._abs_ema_xy[0] * (1.0 - alpha_abs)) + float(scr_x) * alpha_abs
                    ey = (self._abs_ema_xy[1] * (1.0 - alpha_abs)) + float(scr_y) * alpha_abs
                    self._abs_ema_xy = (ex, ey)
                    move_act = {"type": "move_mouse", "x": int(ex), "y": int(ey), "label": ("Laser Move" if self._laser_latched else "Move")}

            # Click gestures per user spec (use temporal transitions):
            # Left Click: (index + thumb extended, others folded) THEN index folds (thumb stays extended)
            # Right Click: (index + middle + thumb extended, ring+pinky folded) THEN index+middle fold (thumb stays extended)
            # Double Click: two Left Click taps within a short window

            # While laser is latched, suppress click transitions to avoid conflicts
            if self._laser_latched:
                pass
            elif self._prev_st0 is not None:
                prev = self._prev_st0
                cur = st0
                # Define pre/post patterns
                left_pre = (prev[0] == 1 and prev[4] == 1 and prev[1] == 0 and prev[2] == 0 and prev[3] == 0)
                left_post = (cur[0] == 0 and cur[4] == 1)
                right_pre = (prev[0] == 1 and prev[1] == 1 and prev[4] == 1 and prev[2] == 0 and prev[3] == 0)
                right_post = (cur[0] == 0 and cur[1] == 0 and cur[4] == 1)

                # LEFT TAP -> Left Click or Double Click depending on time since last left tap
                if left_pre and left_post and (now - self.last_left_click_ts) > TIM.debounce_click_s:
                    # If another left tap comes quickly, treat as double click
                    if (now - self._last_left_tap_ts) < 0.5 and (now - self.last_double_click_ts) > 0.6:
                        actions.append({"type": "double_click", "label": "Double Click"})
                        self.last_double_click_ts = now
                        self._last_left_tap_ts = 0.0
                        # Freeze briefly after double click
                        self._freeze_until_ts = max(self._freeze_until_ts, now + 0.20)
                    else:
                        actions.append({"type": "left_click", "label": "Left Click"})
                        self._last_left_tap_ts = now
                        self.last_left_click_ts = now
                        # Freeze briefly after left click
                        self._freeze_until_ts = max(self._freeze_until_ts, now + 0.20)

                # RIGHT TAP -> Right Click
                if right_pre and right_post and (now - self.last_right_click_ts) > TIM.debounce_right_click_s:
                    actions.append({"type": "right_click", "label": "Right Click"})
                    self.last_right_click_ts = now

            # Screenshot: thumbs-up (only thumb extended, pointing upward) held for N frames
            if self._is_thumbs_up(lm0, frame_shape):
                self._screenshot_hold += 1
                if (
                    self._screenshot_hold >= THR.screenshot_hold_frames
                    and (now - self.last_screenshot_ts) > TIM.debounce_screenshot_s
                ):
                    actions.append({"type": "screenshot", "label": "Screenshot"})
                    self.last_screenshot_ts = now
                    self._screenshot_hold = 0
            else:
                self._screenshot_hold = 0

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
                    move_act = {"type": "move_mouse", "dx": dx, "dy": dy, "label": "Move"}
            else:
                # Smooth absolute predictions too
                alpha_abs = float(PTR.abs_ema_alpha)
                if self._abs_ema_xy is None:
                    self._abs_ema_xy = (float(scr_x), float(scr_y))
                ex = (self._abs_ema_xy[0] * (1.0 - alpha_abs)) + float(scr_x) * alpha_abs
                ey = (self._abs_ema_xy[1] * (1.0 - alpha_abs)) + float(scr_y) * alpha_abs
                self._abs_ema_xy = (ex, ey)
                move_act = {"type": "move_mouse", "x": int(ex), "y": int(ey), "label": "Move"}

        # Store current finger state for next-frame transition detection
        if len(hand_infos) >= 1:
            self._prev_st0 = hand_infos[0].status.copy()

        else:
            self._prev_st0 = None

        # ---------------- LOCAL (PowerPoint) ----------------
        # Check if two-hand mode is active (for zoom)
        # When two hands are detected, disable single-hand gestures to avoid conflicts
        two_hand_mode_active = False
        if len(hand_infos) == 2:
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

                # Cancel laser mode if active
                if self._laser_latched:
                    self._laser_latched = False
                    self._laser_just_latched = False
                    self._laser_pose_frames = 0

        # Horizontal swipe with five fingers spread naturally -> Next/Prev slide (hand 0)
        # Improved gesture: requires smooth, deliberate horizontal motion with natural hand spread
        # ONLY when single hand is detected (not in two-hand mode)
        if len(hand_infos) == 1 and not two_hand_mode_active:
            st0 = hand_infos[0].status
            lm0 = hand_infos[0].lm
            hand_spread = self._is_hand_spread_naturally(lm0, frame_shape, st0)
            hand_center = hand_infos[0].center

            # Start tracking swipe when hand is naturally spread
            if hand_spread and not self._swipe_in_progress:
                self._swipe_in_progress = True
                self._swipe_start_pos = hand_center
                self._swipe_direction = None
                self._swipe_frames = 0
                self._swipe_total_dx = 0.0
            
            # Continue tracking if swipe is in progress
            elif self._swipe_in_progress:
                if hand_spread and self._swipe_start_pos is not None:
                    # Update swipe tracking
                    self._swipe_frames += 1
                    dx_current = hand_center[0] - self._swipe_start_pos[0]
                    
                    # Accumulate total horizontal displacement
                    if self._swipe_frames > 1:
                        # Smooth accumulation to filter jitter
                        self._swipe_total_dx = self._swipe_total_dx * 0.7 + dx_current * 0.3
                    else:
                        self._swipe_total_dx = dx_current
                    
                    # Determine and lock direction early in the swipe
                    if self._swipe_direction is None and self._swipe_frames >= 3:
                        if abs(self._swipe_total_dx) > 15:  # minimum movement to establish direction
                            self._swipe_direction = 'right' if self._swipe_total_dx > 0 else 'left'
                    
                    # Check for swipe completion: sufficient distance and consistent direction
                    MIN_SWIPE_DISTANCE = 80  # pixels, reduced for smoother trigger
                    MIN_SWIPE_FRAMES = 5     # minimum frames for deliberate motion
                    MAX_SWIPE_FRAMES = 35    # timeout to prevent indefinite tracking
                    
                    trigger_swipe = False
                    if self._swipe_frames >= MIN_SWIPE_FRAMES and self._swipe_frames <= MAX_SWIPE_FRAMES:
                        if self._swipe_direction == 'right' and self._swipe_total_dx > MIN_SWIPE_DISTANCE:
                            trigger_swipe = True
                            swipe_type = "next_slide"
                            swipe_label = "Next Slide (Swipe Right)"
                        elif self._swipe_direction == 'left' and self._swipe_total_dx < -MIN_SWIPE_DISTANCE:
                            trigger_swipe = True
                            swipe_type = "prev_slide"
                            swipe_label = "Prev Slide (Swipe Left)"
                    
                    if trigger_swipe and (now - self.last_hotkey_ts) > TIM.debounce_hotkey_s:
                        actions.append({"type": swipe_type, "label": swipe_label})
                        self.last_hotkey_ts = now
                        # Reset swipe tracking after successful trigger
                        self._swipe_in_progress = False
                        self._swipe_start_pos = None
                        self._swipe_direction = None
                        self._swipe_frames = 0
                        self._swipe_total_dx = 0.0
                    elif self._swipe_frames > MAX_SWIPE_FRAMES:
                        # Timeout: reset if gesture takes too long
                        self._swipe_in_progress = False
                        self._swipe_start_pos = None
                        self._swipe_direction = None
                        self._swipe_frames = 0
                        self._swipe_total_dx = 0.0
                else:
                    # Hand no longer in proper position, reset swipe
                    self._swipe_in_progress = False
                    self._swipe_start_pos = None
                    self._swipe_direction = None
                    self._swipe_frames = 0
                    self._swipe_total_dx = 0.0
            
            # Visual feedback for swipe tracking
            if self._swipe_in_progress and self._swipe_direction:
                progress_pct = min(100, int(abs(self._swipe_total_dx) / 80.0 * 100))
                actions.append({"type": "info", "label": f"Swipe {self._swipe_direction} {progress_pct}%"})
            elif hand_spread:
                actions.append({"type": "info", "label": "Hand ready - swipe left/right"})
        else:
            # No hand detected, reset swipe tracking
            if self._swipe_in_progress:
                self._swipe_in_progress = False
                self._swipe_start_pos = None
                self._swipe_direction = None
                self._swipe_frames = 0
                self._swipe_total_dx = 0.0

        # NOTE: Intentionally removed the 'upward flick' trigger for Next Slide.
        # Now only horizontal swipes with 5 fingers (right/left) are used for slide navigation.

        # Laser pointer: emit once upon latch to avoid repeated toggles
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
                    actions.append({"type": "info", "label": f"Laser pose {self._laser_pose_frames}/3"})

        # Start slideshow: OK sign (thumb+index pinched, middle+ring+pinky extended)
        # ONLY when single hand is detected (not in two-hand mode)
        if len(hand_infos) == 1 and not two_hand_mode_active:
            if self._is_ok_sign(hand_infos[0].lm, frame_shape, hand_infos[0].status) and (now - self.last_hotkey_ts) > TIM.debounce_hotkey_s:
                actions.append({"type": "start_slideshow", "label": "Start SlideShow (F5)"})
                self.last_hotkey_ts = now

        # Zoom: only when exactly two hands are present and the pose has been held sufficiently
        if len(hand_infos) == 2 and (now - self.last_zoom_ts) > TIM.zoom_cooldown_s:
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

        # Scroll up only: index + middle extended + vertical swipe up (hand 0)
        # ONLY when single hand is detected (not in two-hand mode)
        if len(hand_infos) == 1 and not two_hand_mode_active and len(traces.get(0, [])) >= 2 and (now - self.last_scroll_ts) > TIM.scroll_cooldown_s:
            st0 = hand_infos[0].status
            if st0[0] == 1 and st0[1] == 1 and st0[2] == 0 and st0[3] == 0:
                tr = traces[0]
                dy = tr[-1][1] - tr[0][1]
                if dy < -THR.swipe_min_px:
                    actions.append({"type": "scroll_up", "label": "Scroll Up"})
                    self.last_scroll_ts = now

        # After higher-priority actions (clicks, screenshots, local hotkeys),
        # if no action has been chosen this frame, emit the movement action.
        if not actions and move_act is not None:
            actions.append(move_act)
        return actions


class _CursorKalman:
    """Simple 2D constant-velocity Kalman filter for cursor smoothing.

    State: [x, y, vx, vy]^T, Measurement: [x, y]^T
    This greatly reduces jitter compared to raw positions or simple EMA.
    """

    def __init__(self) -> None:
        # 4D state, 2D measurement
        self.kf = cv2.KalmanFilter(4, 2)
        # Transition matrix (dt assumed ~1 per frame; velocity adds to position)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=np.float32,
        )
        # Measurement matrix
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]],
            dtype=np.float32,
        )
        # Process noise (tune for responsiveness vs smoothness)
        # Reduced for much smoother motion - position noise very low, velocity noise moderate
        pos_noise = 0.008  # very low position noise for smooth tracking
        vel_noise = 0.05   # moderate velocity noise to allow natural acceleration
        self.kf.processNoiseCov = np.diag([pos_noise, pos_noise, vel_noise, vel_noise]).astype(np.float32)
        # Measurement noise (pixel jitter) - reduced to trust measurements more
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.3
        # Post-state error covariance
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        # Initialized flag
        self.initialized = False
        # Double-EMA smoothing layer for extra stability
        self.smooth_x = 0.0
        self.smooth_y = 0.0
        self.smooth_alpha = 0.35  # additional smoothing on Kalman output

    def update(self, x: int, y: int) -> Tuple[int, int]:
        meas = np.array([[np.float32(x)], [np.float32(y)]], dtype=np.float32)
        if not self.initialized:
            # Initialize at first measurement
            self.kf.statePost = np.array([[np.float32(x)], [np.float32(y)], [0.0], [0.0]], dtype=np.float32)
            self.smooth_x = float(x)
            self.smooth_y = float(y)
            self.initialized = True
        # Predict next state
        self.kf.predict()
        # Correct with measurement
        est = self.kf.correct(meas)
        # Apply additional EMA smoothing layer on Kalman output for extra stability
        self.smooth_x = self.smooth_x * (1.0 - self.smooth_alpha) + float(est[0, 0]) * self.smooth_alpha
        self.smooth_y = self.smooth_y * (1.0 - self.smooth_alpha) + float(est[1, 0]) * self.smooth_alpha
        return int(self.smooth_x), int(self.smooth_y)

    def predict_only(self) -> Tuple[int, int]:
        # If not initialized, return zeros to avoid jumps
        if not self.initialized:
            return 0, 0
        state = self.kf.predict()
        # Use smoothed prediction for consistency
        pred_x = self.smooth_x * (1.0 - self.smooth_alpha) + float(state[0, 0]) * self.smooth_alpha
        pred_y = self.smooth_y * (1.0 - self.smooth_alpha) + float(state[1, 0]) * self.smooth_alpha
        return int(pred_x), int(pred_y)


class _CursorEMA:
    """Exponential moving average cursor smoother as a fallback.

    Maintains last (x, y) and blends with new measurement using alpha.
    """

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = float(alpha)
        self.prev: Tuple[float, float] | None = None
        # Double-EMA for additional smoothing
        self.smooth_prev: Tuple[float, float] | None = None
        self.smooth_alpha = 0.5  # second layer smoothing

    def update(self, x: int, y: int) -> Tuple[int, int]:
        if self.prev is None:
            self.prev = (float(x), float(y))
            self.smooth_prev = (float(x), float(y))
            return x, y
        # First EMA layer
        px, py = self.prev
        nx = px * (1.0 - self.alpha) + float(x) * self.alpha
        ny = py * (1.0 - self.alpha) + float(y) * self.alpha
        self.prev = (nx, ny)
        # Second EMA layer for extra smoothness
        if self.smooth_prev is None:
            self.smooth_prev = (nx, ny)
        spx, spy = self.smooth_prev
        snx = spx * (1.0 - self.smooth_alpha) + nx * self.smooth_alpha
        sny = spy * (1.0 - self.smooth_alpha) + ny * self.smooth_alpha
        self.smooth_prev = (snx, sny)
        return int(snx), int(sny)

    def predict_only(self) -> Tuple[int, int]:
        if self.smooth_prev is None:
            if self.prev is None:
                return 0, 0
            return int(self.prev[0]), int(self.prev[1])
        return int(self.smooth_prev[0]), int(self.smooth_prev[1])

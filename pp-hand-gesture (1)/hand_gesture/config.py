"""Configuration module for thresholds, timings, and constants used by the
hand gesture controller. Adjust these values to tune sensitivity and behavior.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Video:
    camera_index: int = 0  # Default webcam index
    flip_horizontal: bool = True  # Mirror-like display


@dataclass(frozen=True)
class MediapipeConf:
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    model_complexity: int = 1  # 0 for speed, 1 for accuracy (default MP), 2 highest


@dataclass(frozen=True)
class Thresholds:
    move_smoothing: float = 0.65  # EMA smoothing factor for cursor (fallback) - increased for smoother motion
    pinch_norm_thresh: float = 0.055  # Normalized distance for index-thumb pinch
    swipe_window: int = 6  # Number of frames to aggregate for swipe detection
    swipe_min_px: int = 120  # Minimum pixel delta for swipe/scroll
    zoom_delta_px: int = 12  # Pixel change between two hands to zoom (legacy)
    zoom_depth_delta: float = 0.020  # Change in normalized Z (camera depth) to trigger zoom
    move_grace_frames: int = 20  # keep predicting cursor for this many frames when condition drops - high value for continuous tracking
    screenshot_hold_frames: int = 4  # require thumbs-up to be held this many frames before screenshot


@dataclass(frozen=True)
class Timings:
    debounce_click_s: float = 0.35
    debounce_right_click_s: float = 0.60
    debounce_hotkey_s: float = 1.00
    debounce_screenshot_s: float = 2.00
    scroll_cooldown_s: float = 0.20
    zoom_cooldown_s: float = 0.70

@dataclass(frozen=True)
class Pointer:
    # Pointer mapping mode: 'relative' reduces jitter by sending deltas;
    # 'absolute' maps camera coords to screen coords.
    mode: str = 'relative'  # 'relative' | 'absolute'
    sensitivity: float = 0.95  # scale factor for relative movement - slightly reduced for smoother control
    deadzone_px: float = 1.5  # ignore tiny movements under this threshold (camera px) - reduced for better responsiveness
    max_step_px: float = 35.0  # clamp per-frame delta to avoid big jumps - slightly reduced for smoother motion
    # Dynamic smoothing for relative movement (EMA on velocity/deltas).
    # Small motions use smaller alpha (more smoothing), large motions use larger alpha
    # (more responsive). Transition scale controls how fast alpha grows with magnitude.
    vel_ema_alpha_min: float = 0.15  # reduced for more smoothing on small movements
    vel_ema_alpha_max: float = 0.75  # reduced for more smoothing on large movements
    vel_ema_transition_px: float = 16.0  # increased for gentler transition
    # Additional smoothing for absolute mode (EMA on screen coordinates)
    abs_ema_alpha: float = 0.40  # increased for smoother absolute mode


@dataclass(frozen=True)
class PPTCanvasMargins:
    # Heuristic margins used to estimate the slide canvas region inside the
    # PowerPoint client window (edit mode). Values are fractions of the client
    # width/height, clamped with pixel caps in the code.
    left_frac: float = 0.30    # exclude thumbnails pane
    top_frac: float = 0.25     # exclude ribbon
    right_frac: float = 0.08   # exclude vertical scrollbar
    bottom_frac: float = 0.18  # exclude status bar/notes


# Export a single config object for convenient imports
VIDEO = Video()
MP = MediapipeConf()
THR = Thresholds()
TIM = Timings()
PTR = Pointer()
PPTM = PPTCanvasMargins()

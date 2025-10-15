from typing import Optional, Tuple
import pyautogui

try:
    import cv2
    import numpy as np
except Exception:
    cv2 = None
    np = None
    
class MouseController:
    def __init__(self, min_move_px: int = 4, move_duration: float = 0.01, allow_relative: bool = True):
        self.min_move = int(min_move_px)
        self.duration = float(move_duration)
        self.allow_relative = bool(allow_relative)
        self._last_sent_xy: Optional[Tuple[int, int]] = None
        self._frac_acc = [0.0, 0.0]
        try: pyautogui.PAUSE = 0.0
        except Exception: pass
        self._screen_w, self._screen_h = pyautogui.size()

    def move_abs(self, x: int, y: int) -> None:
        x = max(0, min(int(x), self._screen_w - 1))
        y = max(0, min(int(y), self._screen_h - 1))
        if self._last_sent_xy is None:
            self._last_sent_xy = (x, y)
        dx = abs(x - self._last_sent_xy[0]); dy = abs(y - self._last_sent_xy[1])
        if dx < self.min_move and dy < self.min_move: return
        step = max(dx, dy)
        dur = 0.0 if step <= (self.min_move + 2) else self.duration
        pyautogui.moveTo(x, y, duration=dur)
        self._last_sent_xy = (x, y)

    def move_rel(self, dx: float, dy: float) -> None:
        if not self.allow_relative:
            cx, cy = pyautogui.position()
            self.move_abs(cx + int(dx), cy + int(dy))
            return
        self._frac_acc[0] += float(dx); self._frac_acc[1] += float(dy)
        sx = int(self._frac_acc[0]); sy = int(self._frac_acc[1])
        self._frac_acc[0] -= sx; self._frac_acc[1] -= sy
        if sx == 0 and sy == 0: return
        if abs(sx) < 1 and abs(sy) < 1: return
        pyautogui.moveRel(sx, sy, duration=0.0)

    def reset(self) -> None:
        self._last_sent_xy = None
        self._frac_acc = [0.0, 0.0]

    @classmethod
    def from_pointer_config(cls, PTR) -> "MouseController":
        dead = int(round(getattr(PTR, "deadzone_px", 2.0)))
        return cls(min_move_px=max(4, min(8, dead + 3)), move_duration=0.01, allow_relative=True)
    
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
        self.smooth_alpha = 0.22  # additional smoothing on Kalman output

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

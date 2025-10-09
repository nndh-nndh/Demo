"""Action executor for gesture outcomes.

This module translates high-level action dictionaries produced by the gesture
recognizer into OS input events using PyAutoGUI.

Supported action types:
- move_mouse {x, y}
- left_click, right_click, double_click, screenshot
- next_slide, prev_slide, laser_pointer, start_slideshow
- zoom_in, zoom_out
- scroll_up, scroll_down
"""
from __future__ import annotations

from typing import Dict, List

import pyautogui
import time
try:
    import win32gui  # pywin32
except Exception:  # pragma: no cover - optional dependency handling
    win32gui = None
try:
    import psutil  # optional
except Exception:
    psutil = None
try:
    import pygetwindow as gw  # optional
except Exception:
    gw = None

from .config import PPTM


class ActionExecutor:
    """Execute actions on the OS and focused applications."""

    def __init__(self) -> None:
        # Pre-fetch screen size if needed in future features
        self.screen_w, self.screen_h = pyautogui.size()

    def execute_all(self, actions: List[Dict]) -> None:
        """Execute a list of action dicts sequentially."""
        for a in actions:
            self.execute(a)

    @staticmethod
    def _get_foreground_window_title() -> str:
        """Return the current foreground window title using win32gui or a fallback.

        Uses pywin32 if available; otherwise falls back to PyAutoGUI's
        getActiveWindowTitle (via PyGetWindow on Windows). Returns empty string
        on failure.
        """
        # Try pywin32 first
        if win32gui is not None:
            try:
                hwnd = win32gui.GetForegroundWindow()
                title = win32gui.GetWindowText(hwnd) or ""
                if title:
                    return title
            except Exception:
                pass
        # Fallback via PyAutoGUI
        try:
            title = pyautogui.getActiveWindowTitle()
            return title or ""
        except Exception:
            return ""

    @staticmethod
    def _is_powerpoint_active() -> bool:
        """Return True if the current foreground window appears to be PowerPoint.

        Heuristic based on foreground window title. Matches various keywords,
        including localized variants and file extensions.
        """
        try:
            title = ActionExecutor._get_foreground_window_title()
        except Exception:
            title = ""
        title_lower = (title or "").lower()
        keywords = [
            "powerpoint",
            "microsoft powerpoint",
            "slide show",
            "slideshow",
            ".ppt",
            ".pptx",
        ]
        return any(k in title_lower for k in keywords)

    @staticmethod
    def _is_powerpoint_running() -> bool:
        """Return True if PowerPoint appears to be running (process or window exists).

        Prefers psutil process inspection; falls back to scanning top-level window
        titles if pywin32 is available.
        """
        # psutil method
        if psutil is not None:
            try:
                for p in psutil.process_iter(['name']):
                    name = (p.info.get('name') or '').lower()
                    if 'powerpnt' in name or 'powerpoint' in name:
                        return True
            except Exception:
                pass
        # Fallback via pygetwindow: scan all window titles
        if gw is not None:
            try:
                titles = [t.lower() for t in gw.getAllTitles() if t]
                keywords = ["powerpoint", ".ppt", ".pptx", "trình chiếu", "presentation"]
                if any(any(k in t for k in keywords) for t in titles):
                    return True
            except Exception:
                pass
        # Fallback: look for any window title indicating PowerPoint using win32gui
        if win32gui is not None:
            try:
                titles = []
                def _enum_handler(hwnd, _):
                    if win32gui.IsWindowVisible(hwnd):
                        t = win32gui.GetWindowText(hwnd) or ''
                        if t:
                            titles.append(t.lower())
                win32gui.EnumWindows(_enum_handler, None)
                keywords = ["powerpoint", ".ppt", ".pptx", "trình chiếu", "presentation"]
                return any(any(k in t for k in keywords) for t in titles)
            except Exception:
                pass
        return False

    @staticmethod
    def _is_powerpoint_slideshow_active() -> bool:
        """Return True if the current foreground window is a PowerPoint Slide Show.

        Heuristic checks for keywords like 'slide show', 'slideshow', and the
        Vietnamese 'trình chiếu' in the window title.
        """
        try:
            title = ActionExecutor._get_foreground_window_title()
        except Exception:
            title = ""
        title_lower = (title or "").lower()
        keywords = [
            "slide show",
            "slideshow",
            "trình chiếu",  # Vietnamese localization
        ]
        return any(k in title_lower for k in keywords)

    def execute(self, action: Dict, time=None) -> None:
        """Execute a single action dict produced by the gesture detector."""
        t = action.get("type")
        if t == "move_mouse":
            if "dx" in action and "dy" in action:
                dx, dy = int(action["dx"]), int(action["dy"])
                if dx != 0 or dy != 0:
                    pyautogui.moveRel(dx, dy)
            else:
                x, y = int(action["x"]), int(action["y"])
                pyautogui.moveTo(x, y)
        elif t == "left_click":
            pyautogui.click()
        elif t == "right_click":
            pyautogui.click(button='right')
        elif t == "double_click":
            pyautogui.doubleClick()
        elif t == "screenshot":
            import time as _t
            fname = action.get("filename") or f"screenshot_{_t.time():.0f}.png"
            try:
                _t.sleep(0.1)  # nhỏ để ổn định frame
                img = pyautogui.screenshot()
                img.save(fname)
            except Exception as e:
                print("[screenshot] failed:", e)


        # LOCAL (PowerPoint-only) actions are gated by foreground window check
        elif t == "next_slide":
            if self._is_powerpoint_active():
                pyautogui.press('right')
        elif t == "prev_slide":
            if self._is_powerpoint_active():
                pyautogui.press('left')
        elif t == "laser_pointer":
            if self._is_powerpoint_active():
                try:
                    # If not already in Slide Show, start it first
                    if not self._is_powerpoint_slideshow_active():
                        pyautogui.press('f5')
                        time.sleep(0.35)
                    # Switch to Laser Pointer tool in Slide Show
                    pyautogui.hotkey('ctrl', 'l')
                except Exception:
                    pass
        elif t == "start_slideshow":
            if self._is_powerpoint_active():
                pyautogui.press('f5')
        # elif t == "zoom_in":
        #     if self._is_powerpoint_active() and not self._is_powerpoint_slideshow_active():
        #         # Prefer dragging the bottom-right zoom slider to the right
        #         if not self._ppt_drag_zoom_slider(+1):
        #             # Fallback: Ctrl + wheel over slide canvas
        #             self._ppt_ctrl_scroll(+120)
        # elif t == "zoom_out":
        #     if self._is_powerpoint_active() and not self._is_powerpoint_slideshow_active():
        #         if not self._ppt_drag_zoom_slider(-1):
        #             self._ppt_ctrl_scroll(-120)
        
        elif t == "zoom_in":
            if self._is_powerpoint_active() and self._is_powerpoint_slideshow_active():
                try:
                    import time
                    time.sleep(0.5)  # delay nhỏ để người dùng kịp giữ cử chỉ
                    pyautogui.keyDown('shift')
                    pyautogui.press('=')
                    pyautogui.keyUp('shift')
                except Exception:
                    pass

        elif t == "zoom_out":
            if self._is_powerpoint_active() and self._is_powerpoint_slideshow_active():
                try:
                    import time
                    time.sleep(0.5)  # delay nhỏ
                    pyautogui.press('-')
                except Exception:
                    pass

        elif t == "scroll_up":
            # Temporarily disable scrolling when NOT in Slide Show (F5)
            # Only allow scroll when Slide Show is active
            if self._is_powerpoint_active() and self._is_powerpoint_slideshow_active():
                pyautogui.scroll(400)
        elif t == "scroll_down":
            # Temporarily disable scrolling when NOT in Slide Show (F5)
            if self._is_powerpoint_active() and self._is_powerpoint_slideshow_active():
                pyautogui.scroll(-400)
        else:
            # Unknown action types are ignored for safety
            pass

    # ------------ Helpers for precise PowerPoint zoom -------------
    def _ppt_ctrl_scroll(self, amount: int) -> None:
        """Send Ctrl + mouse wheel over the center of the PowerPoint client area.

        This mimics adjusting the zoom inside the slide canvas (like bottom-right slider)
        by sending Ctrl + mouse wheel over the slide editing area, not the ribbon
        or side panes. Cursor is temporarily moved near the canvas center, then restored.
        """
        # If win32gui is available, try to position cursor over PPT slide area
        old_pos = None
        moved = False
        try:
            if win32gui is not None and self._is_powerpoint_active():
                hwnd = win32gui.GetForegroundWindow()
                # Client rect (left, top, right, bottom) in client coords
                l, t, r, b = win32gui.GetClientRect(hwnd)
                width = max(0, r - l)
                height = max(0, b - t)
                # Heuristic margins (pixels) to avoid ribbon/thumbnail pane/status bar
                # Derived from configurable fractions in PPTM and capped for safety
                left_margin = int(min(420, width * float(PPTM.left_frac)))
                top_margin = int(min(260, height * float(PPTM.top_frac)))
                right_margin = int(min(80, width * float(PPTM.right_frac)))
                bottom_margin = int(min(160, height * float(PPTM.bottom_frac)))
                # Compute a safe rectangle for the slide canvas
                sx_client = l + max(10, left_margin)
                ex_client = r - max(10, right_margin)
                sy_client = t + max(10, top_margin)
                ey_client = b - max(10, bottom_margin)
                # Fallback to center if margins were too aggressive
                if ex_client <= sx_client or ey_client <= sy_client:
                    cx, cy = (l + r) // 2, (t + b) // 2
                else:
                    cx = (sx_client + ex_client) // 2
                    cy = (sy_client + ey_client) // 2
                # Cycle focus to the slide pane (F6 cycles panes in PowerPoint)
                try:
                    pyautogui.press('f6'); time.sleep(0.05)
                    pyautogui.press('f6'); time.sleep(0.05)
                except Exception:
                    pass
                # Convert to screen coords
                sx, sy = win32gui.ClientToScreen(hwnd, (cx, cy))
                old_pos = pyautogui.position()
                pyautogui.moveTo(sx, sy)
                # Focus the slide canvas to ensure Ctrl+scroll targets it
                pyautogui.click(button='left')
                time.sleep(0.06)
                pyautogui.click(button='left')
                time.sleep(0.06)
                moved = True
        except Exception:
            pass
        try:
            pyautogui.keyDown('ctrl'); pyautogui.scroll(amount); pyautogui.keyUp('ctrl')
        finally:
            if moved and old_pos is not None:
                try:
                    pyautogui.moveTo(old_pos.x, old_pos.y)
                except Exception:
                    pass

    def _ppt_drag_zoom_slider(self, direction: int) -> bool:
        """Attempt to emulate dragging the zoom slider in the bottom-right of PowerPoint.

        direction: +1 for zoom in (drag right), -1 for zoom out (drag left)
        Returns True if a drag was attempted, False if geometry could not be computed.
        """
        if win32gui is None or not self._is_powerpoint_active():
            return False
        try:
            hwnd = win32gui.GetForegroundWindow()
            l, t, r, b = win32gui.GetClientRect(hwnd)
            width = max(0, r - l)
            height = max(0, b - t)
            # Heuristic slider track region near bottom-right of the client area
            # Track horizontal range (approx): last 240 px width zone; vertical: last 40 px height zone
            track_left = r - int(min(260, max(160, width * 0.22)))
            track_right = r - int(min(40, max(30, width * 0.04)))
            track_y = b - int(min(40, max(28, height * 0.06)))
            # Compute a start point slightly inside the track and a small drag delta
            start_x = int((track_left + track_right) / 2)
            start_y = track_y
            # Drag delta in pixels; scale with width to compensate DPI/layout
            base = max(6, int(width * 0.01))
            dx = base * (1 if direction > 0 else -1)
            # Convert to screen coordinates
            sx, sy = win32gui.ClientToScreen(hwnd, (start_x, start_y))
            # Save current pointer, move, press-drag-release, restore
            old_pos = pyautogui.position()
            pyautogui.moveTo(sx, sy)
            pyautogui.mouseDown(button='left')
            pyautogui.moveRel(dx, 0, duration=0.06)
            pyautogui.mouseUp(button='left')
            time.sleep(0.02)
            pyautogui.moveTo(old_pos.x, old_pos.y)
            return True
        except Exception:
            return False

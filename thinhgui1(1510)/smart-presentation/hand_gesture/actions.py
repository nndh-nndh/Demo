from __future__ import annotations
from typing import Dict, List
import pyautogui, time
import time as _t
try:
    import win32gui
except Exception:
    win32gui = None
try:
    import psutil
except Exception:
    psutil = None
try:
    import pygetwindow as gw
except Exception:
    gw = None
    
from hand_gesture.pointer import MouseController
from hand_gesture.config import PTR

MOUSE = MouseController.from_pointer_config(PTR)

class ActionExecutor:
    def __init__(self) -> None:
        self.screen_w, self.screen_h = pyautogui.size()

    def execute_all(self, actions: List[Dict]) -> None:
        for a in actions:
            self.execute(a)

    @staticmethod
    def _get_foreground_window_title() -> str:
        if win32gui is not None:
            try:
                hwnd = win32gui.GetForegroundWindow()
                t = win32gui.GetWindowText(hwnd) or ""
                if t: return t
            except Exception:
                pass
        try:
            t = pyautogui.getActiveWindowTitle()
            return t or ""
        except Exception:
            return ""

    @staticmethod
    def _is_powerpoint_active() -> bool:
        try:
            title = ActionExecutor._get_foreground_window_title()
        except Exception:
            title = ""
        s = (title or "").lower()
        return any(k in s for k in ("powerpoint","microsoft powerpoint","slide show","slideshow",".ppt",".pptx"))

    @staticmethod
    def _is_powerpoint_running() -> bool:
        if psutil is not None:
            try:
                for p in psutil.process_iter(['name']):
                    name = (p.info.get('name') or '').lower()
                    if 'powerpnt' in name or 'powerpoint' in name:
                        return True
            except Exception:
                pass
        if gw is not None:
            try:
                titles = [t.lower() for t in gw.getAllTitles() if t]
                if any(any(k in t for k in ("powerpoint",".ppt",".pptx","trình chiếu","presentation")) for t in titles):
                    return True
            except Exception:
                pass
        if win32gui is not None:
            try:
                arr = []
                def _enum(hwnd,_):
                    if win32gui.IsWindowVisible(hwnd):
                        t = win32gui.GetWindowText(hwnd) or ''
                        if t: arr.append(t.lower())
                win32gui.EnumWindows(_enum, None)
                return any(any(k in t for k in ("powerpoint",".ppt",".pptx","trình chiếu","presentation")) for t in arr)
            except Exception:
                pass
        return False

    @staticmethod
    def _is_powerpoint_slideshow_active() -> bool:
        try:
            s = (ActionExecutor._get_foreground_window_title() or "").lower()
        except Exception:
            s = ""
        return any(k in s for k in ("slide show","slideshow","trình chiếu"))

    def execute(self, action: Dict, time=None) -> None:
        t = action.get("type")
        if t == "move_mouse":
            if "dx" in action and "dy" in action:
                MOUSE.move_rel(float(action["dx"]), float(action["dy"]))
            else:
                MOUSE.move_abs(int(action["x"]), int(action["y"]))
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
                _t.sleep(0.1)
                pyautogui.screenshot().save(fname)
            except Exception as e:
                print("[screenshot] failed:", e)
        elif t == "next_slide":
            if self._is_powerpoint_active(): pyautogui.press('right')
        elif t == "prev_slide":
            if self._is_powerpoint_active(): pyautogui.press('left')
        elif t == "laser_pointer":
            if self._is_powerpoint_active():
                try:
                    if not self._is_powerpoint_slideshow_active():
                        pyautogui.press('f5'); _t.sleep(0.35)
                    pyautogui.hotkey('ctrl','l')
                except Exception:
                    pass
        elif t == "start_slideshow":
            if self._is_powerpoint_active(): pyautogui.press('f5')
        elif t == "zoom_in":
            if self._is_powerpoint_active() and self._is_powerpoint_slideshow_active():
                try:
                    _t.sleep(0.4)
                    pyautogui.keyDown('shift'); pyautogui.press('='); pyautogui.keyUp('shift')
                except Exception:
                    pass
        elif t == "zoom_out":
            if self._is_powerpoint_active() and self._is_powerpoint_slideshow_active():
                try:
                    _t.sleep(0.4)
                    pyautogui.press('-')
                except Exception:
                    pass
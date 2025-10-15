import os
os.environ.setdefault("GLOG_minloglevel", "2")  # Silence INFO logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # Silence TF Lite INFO logs

import cv2
import pyautogui
pyautogui.FAILSAFE = False

from hand_gesture.config import VIDEO
from hand_gesture.tracker import HandTracker
from hand_gesture.gestures import GestureDetector, HandInfo
from hand_gesture.actions import ActionExecutor


def draw_label(img, text, org, color=(0, 255, 0)) -> None:
    """Draw a text label on the frame for user feedback."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

# --- Keep window always-on-top + click-through WITHOUT changing normal window style or size
def _topmost_clickthrough(win_name: str, x: int = 12, y: int = 12) -> None:
    # Try OpenCV topmost first
    try:
        cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    # Enforce via Win32, but DO NOT alter normal window style/borders/size
    try:
        import win32gui, win32con
        hwnd = win32gui.FindWindow(None, win_name)
        if hwnd:
            ex = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            ex |= win32con.WS_EX_TOPMOST | win32con.WS_EX_TRANSPARENT  # pass mouse through
            win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, ex)

            # Do not change size → SWP_NOSIZE to avoid border/titlebar mismatch
            flags = win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW | win32con.SWP_NOSIZE
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, x, y, 0, 0, flags)
    except Exception:
        pass


def main() -> None:
    """Main loop: capture frames, detect hands, infer gestures, execute actions."""
    # Enable OpenCV optimizations and OpenCL (GPU) where available
    try:
        cv2.setUseOptimized(True)
        cv2.setNumThreads(4)  # adjust if your CPU has more/less cores
        cv2.ocl.setUseOpenCL(True)
        has_opencl = cv2.ocl.useOpenCL()
        try:
            has_cuda = hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
        except Exception:
            has_cuda = False
        print(f"[INFO] OpenCV optimized: {cv2.useOptimized()} | OpenCL: {has_opencl} | CUDA devices: {has_cuda}")
    except Exception:
        print("[WARN] Failed to enable OpenCV optimizations/OpenCL.")

    # Initialize subsystems
    tracker = HandTracker()
    executor = ActionExecutor()
    detector = GestureDetector(screen_size=(executor.screen_w, executor.screen_h))

    # Open camera (autosize overlay from real frame size)
    cap = cv2.VideoCapture(VIDEO.camera_index, cv2.CAP_DSHOW)
    # Prefer a moderate resolution for speed/precision balance and set target FPS
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # higher FPS at 720p/1080p
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always fetch latest frame to cut lag

    # Prime one frame and create the NORMAL OpenCV window (autosize)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Camera read failed at startup.")
    if VIDEO.flip_horizontal:
        frame = cv2.flip(frame, 1)

    win_name = "Hand Gesture Controller"
    # Do not call namedWindow/resizeWindow → keep default OpenCV window (autosize by image)
    cv2.imshow(win_name, frame)
    cv2.waitKey(1)  # let OS create the window

    # Make overlay always-on-top + click-through, preserving exact style & size
    _topmost_clickthrough(win_name, 12, 12)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # Optional mirror flip for a more natural experience
        if VIDEO.flip_horizontal:
            frame = cv2.flip(frame, 1)

        # Speed-mode: process a smaller copy (normalized landmarks still map fine)
        proc = frame
        if frame.shape[1] > 640:
            proc = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        result = tracker.process(proc)

        # Build HandInfo list for up to two hands (order provided by MediaPipe)
        hand_infos = []
        # Clear traces for both indices each frame and rebuild
        tracker.traces[0] = []
        tracker.traces[1] = []

        if getattr(result, "multi_hand_landmarks", None):
            handedness_list = getattr(result, 'multi_handedness', None)
            # Iterate landmarks as-is; we don't enforce handedness filter
            for idx, lm in enumerate(result.multi_hand_landmarks[:2]):
                tracker.draw_landmarks(frame, lm)
                center = tracker.hand_center(lm, frame.shape)
                status = tracker.finger_statuses(lm, frame.shape)
                hand_infos.append(HandInfo(lm=lm, center=center, status=status))
                tracker.update_trace(idx, center)

                tracker.draw_hand_overlay(frame, lm, frame.shape, status)

        # Ask detector for actions to execute this frame
        actions = detector.detect(frame.shape, hand_infos, tracker.traces)
        # Execute actions (mouse/keyboard)
        executor.execute_all(actions)

        # Draw labels for the last few actions to give visual feedback
        base_y = 28
        for i, a in enumerate(actions[:6]):  # limit to avoid clutter
            label = a.get("label")
            if not label:
                continue
            draw_label(frame, label, (10, base_y + i * 28))

        # Notify when PowerPoint is running / active / slideshow
        try:
            pp_running = executor._is_powerpoint_running()
        except Exception:
            pp_running = False

        try:
            pp_active = executor._is_powerpoint_active()
        except Exception:
            pp_active = False

        # Debug: show current foreground window title
        try:
            active_title = executor._get_foreground_window_title()
            if active_title:
                draw_label(frame, f"Active: {active_title}", (10, base_y + 12 * 28), (180, 180, 180))
        except Exception:
            pass

        if pp_running:
            draw_label(frame, "PowerPoint is running", (10, base_y + 9 * 28), (0, 255, 255))
            if pp_active:
                draw_label(frame, "PowerPoint is active", (10, base_y + 10 * 28), (0, 215, 255))
                try:
                    if executor._is_powerpoint_slideshow_active():
                        draw_label(frame, "Slide Show mode (F5)", (10, base_y + 11 * 28), (0, 165, 255))
                        # Re-assert TOPMOST during slideshow (keep exact size/style)
                        _topmost_clickthrough(win_name, 12, 12)
                except Exception:
                    pass

        # Show the camera feed
        cv2.imshow(win_name, frame)

        # If user clicks the X, exit (avoid spawning a new window with a different size)
        try:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            pass

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

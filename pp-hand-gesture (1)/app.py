import os
os.environ.setdefault("GLOG_minloglevel", "2")  # Silence INFO logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # Silence TF Lite INFO logs

import cv2
import pyautogui

pyautogui.FAILSAFE = False

"""
Hand Gesture Controller (modular).

- Supports one- or two-hand gestures.
- Enables OpenCV optimizations and OpenCL for potential GPU acceleration.
- Orchestrates the modular pipeline: tracker -> gestures -> actions.

Run:
    python app.py

Press ESC to quit.
"""

from hand_gesture.config import VIDEO
from hand_gesture.tracker import HandTracker
from hand_gesture.gestures import GestureDetector, HandInfo
from hand_gesture.actions import ActionExecutor


def draw_label(img, text, org, color=(0, 255, 0)) -> None:
    """Draw a text label on the frame for user feedback."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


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

    # Open camera
    cap = tracker.open_camera()
    if not cap.isOpened():
        raise RuntimeError("Failed to open the camera. Ensure the webcam is available.")
    # Prefer a moderate resolution for speed/precision balance and set target FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 30)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        # Optional mirror flip for a more natural experience
        if VIDEO.flip_horizontal:
            frame = cv2.flip(frame, 1)

        # Run MediaPipe Hands
        result = tracker.process(frame)

        # Build HandInfo list for up to two hands (order provided by MediaPipe)
        hand_infos = []
        # Clear traces for both indices each frame and rebuild
        tracker.traces[0] = []
        tracker.traces[1] = []

        if result.multi_hand_landmarks:
            handedness_list = getattr(result, 'multi_handedness', None)
            # Iterate landmarks as-is; we don't enforce handedness filter
            for idx, lm in enumerate(result.multi_hand_landmarks[:2]):
                tracker.draw_landmarks(frame, lm)
                center = tracker.hand_center(lm, frame.shape)
                status = tracker.finger_statuses(lm, frame.shape)
                hand_infos.append(HandInfo(lm=lm, center=center, status=status))
                tracker.update_trace(idx, center)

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

        # Indicate mode on screen
        draw_label(frame, "Mode: One/Two Hands Enabled", (10, base_y + 8 * 28), (0, 200, 255))

        # Notify when PowerPoint is running / active / slideshow
        try:
            pp_running = executor._is_powerpoint_running()
        except Exception:
            pp_running = False
        
        print('pp_running -->', pp_running)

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
                except Exception:
                    pass

        # Show the camera feed
        cv2.imshow("Hand Gesture Controller", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

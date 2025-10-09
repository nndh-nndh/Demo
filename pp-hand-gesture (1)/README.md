# Hand Gesture Controller for PowerPoint and System

This project uses MediaPipe Hands + OpenCV to detect hand gestures and PyAutoGUI to control mouse and PowerPoint.

## Project Structure
```
hand-gesture/
├─ app.py                         # Modular entrypoint
├─ requirements.txt               # Python dependencies
├─ README.md                      # This file
├─ hand_gesture/                  # Package with modular code
│  ├─ __init__.py
│  ├─ config.py                   # Tunable thresholds and timings
│  ├─ tracker.py                  # Webcam + MediaPipe utilities and traces
│  ├─ gestures.py                 # Gesture detection logic (heuristics + temporal)
│  └─ actions.py                  # Action executor (PyAutoGUI)
```

## Requirements
- Python 3.9–3.12 on Windows
- Webcam
- Foreground window for actions (PowerPoint or any app for GLOBAL actions)

## Install
```bash
pip install -r requirements.txt
```

If you use a virtual environment:
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run
```bash
python app.py
```
Press `ESC` to quit.

### Modes and Performance
- Right-hand only: the app uses only the RIGHT hand (from MediaPipe handedness) for all gestures.
- Cursor smoothing: a 2D Kalman filter is used to stabilize the cursor; if unavailable, the app falls back to EMA smoothing.
- OpenCV optimizations/OpenCL are enabled when available. Note that MediaPipe Hands in the Python package typically runs on CPU; OpenCL/CUDA status logged at startup is informational.

## Gestures
- GLOBAL
  - Move mouse: Only index finger extended
  - Left click: Pinch index finger tip to thumb tip
  - Right click: Index + middle + thumb extended
  - Double click: Pinch (short interval)
  - Screenshot: Only thumb extended ("Like"). Saves as `screenshot_<timestamp>.png`

- LOCAL (PowerPoint)
  - Note: LOCAL gestures are executed only when Microsoft PowerPoint is the active
    foreground window. This requires `pywin32` to detect the active window. If
    `pywin32` is not installed or not available, LOCAL gestures are disabled by
    design to avoid affecting other applications.
  - Next slide: 5 fingers extended + swipe right
  - Previous slide: 5 fingers extended + swipe left
  - Laser pointer: Index + middle + ring extended (send Ctrl+L)
  - Start slideshow: "OK" sign (index tip touches thumb tip) (send F5)
  - Zoom in/out: Two hands; move hands apart/together (Ctrl+scroll)
  - Scroll up/down (when not in slideshow): Index + middle extended + swipe up/down

## Notes and Tips
- Place the camera facing you; good lighting reduces jitter.
- Keep the active app focused (PowerPoint for slideshow controls).
- Gestures use debouncing and simple motion windows to avoid accidental triggers.
- Tune thresholds in `hand_gesture/config.py` and `hand_gesture/gestures.py`:
  - `THR.pinch_norm_thresh`, `THR.swipe_min_px`, `THR.move_smoothing`, `THR.zoom_delta_px`
  - `TIM.debounce_*`, `TIM.scroll_cooldown_s`, `TIM.zoom_cooldown_s`

## Troubleshooting
- If clicks or hotkeys go to the wrong app: click PowerPoint to bring it to foreground.
- If PyAutoGUI is slow or blocked by security: run as a normal desktop session (not remote), and ensure no admin prompts are on screen.
- If MediaPipe fails to initialize the camera, close other apps using the webcam and retry.

## Safety
This script generates real mouse/keyboard events. Keep a quick way to regain control:
- Press `ESC` in the camera window to stop.
- Optionally reduce sensitivity (increase debounce) in `hand_gesture/config.py`.

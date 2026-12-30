# AirStrings
Real-time gesture-controlled virtual musical instrument

## Windows setup

1. Install 64-bit Python 3.13. The setup was tested with the [Python 3.13.17 Windows x64 installer](https://www.python.org/downloads/release/python-31317/).
2. Open PowerShell in the AirStrings repository. Run the first command with the path to your Python 3.13 executable. The path shown is the default for a per-user installation.

   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```

The commands use the project's virtual environment directly, so PowerShell activation is optional.

## Module 1 — Webcam hand tracking

In PowerShell, open the AirStrings repository and run the prototype.

```powershell
.\.venv\Scripts\python.exe -m airstrings
```

A mirrored preview shows the current FPS and marks all 21 landmarks on each detected hand. Blue marks **Left** and green marks **Right**. Show both hands to the camera, then move one out of view to check that its overlay disappears and returns when the hand comes back. Press **Esc** with the preview focused to exit.

The app uses webcam index `0` by default. If you have multiple cameras, try index `1`.

```powershell
.\.venv\Scripts\python.exe -m airstrings --camera 1
```

If the webcam won't open, check **Settings > Privacy & security > Camera** in Windows and close any other app using it.

### One-time model setup

If `models/hand_landmarker.task` is missing, run these commands once from the repository root to download Google's [MediaPipe Hand Landmarker model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker#models). The preview runs offline after setup.

```powershell
New-Item -ItemType Directory -Path models -Force
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models/hand_landmarker.task"
```

### Landmark data

`airstrings/camera.py` reads OpenCV frames. `airstrings/hand_tracking.py` uses MediaPipe Tasks in video mode and returns a `TrackedHand` for each hand in the current frame. Its `landmarks` contain 21 normalized `(x, y, z)` points, and its `fingers` group four points per finger from base to tip. The coordinates use the original camera orientation, with `x` and `y` scaled by frame width and height and `z` expressing depth relative to the wrist. The preview reflects the horizontal position when drawing.

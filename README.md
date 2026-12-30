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

## Module 2 — Gesture recognition

Run the webcam preview from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m airstrings
```

- Bring your thumb and index fingertips together. The hand label briefly shows **Pinch start**, then shows **Pinch hold** as long as the pinch continues. Separate the fingertips to see **Pinch release**.
- Face your palm toward the camera with all fingers extended to see **Open palm**. Curl a finger to clear the label.
- Show both hands and pinch with one while opening the other. Each hand has its own label and gesture state. Press **Esc** to exit.

`airstrings/gesture_recognition.py` uses the wrist and knuckles to estimate palm size. The pinch thresholds scale with that size so the same gesture works near or far from the camera. A pinch starts at a smaller gap than the one that releases it, and changes must last three consecutive frames. Brief tracking gaps preserve an active gesture. Three missed frames clear that hand's state. Gesture recognition uses the tracker's left and right labels to tell hands apart.

A new pinch requires the index fingertip to be the closest fingertip to the thumb. The recognizer also rejects a new pinch when all four fingertips are tucked toward the wrist. A webcam estimates fingertip position and depth, so overlapping or hidden fingers can still cause false triggers or missed pinches. A pinch made with all fingers curled tightly into the palm can also be missed.

Run the automated gesture tests with synthetic landmarks.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Module 3 — Virtual String Engine

Run the prototype from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m airstrings
```

1. **Create.** Pinch with one hand in empty space. When the preview asks for the other hand, pinch with it within about one second. Move both endpoints of the purple draft while pinching. Open one pinch and check that its endpoint stops. Open the other to confirm. Create another string and check that both are visible, with the newer one selected in yellow.
2. **Hover and resize.** Point near an endpoint of the blue string until a green ring appears, then pinch. The string should turn yellow and the endpoint should stay put when grabbed. Move slowly, then quickly, in each direction. The other end should stay fixed, and the pixel length should update continuously, including as you pass the fixed end. Open your thumb and index finger to finish the drag.
3. **Test tracking loss.** Move an endpoint, then briefly take the pinching hand out of frame. The endpoint should freeze. Return while pinching within one second and check that movement resumes without a jump. Repeat and leave the hand out for more than one second. The grab should end with the string still selected and the endpoint at its frozen position. Return with your fingers still pinched and move your hand to verify that the endpoint stays put. Open your fingers, then pinch near the endpoint to grab it again. During a draft, a brief gap should keep the line visible and a longer gap should discard the draft.
4. **Check accidental gestures.** Try a single pinch, a second pinch more than a second later, and a draft shorter than 40 pixels. None should create a string. Start a fresh draft in empty space, move both ends onto an existing string, and release. Check that only the original remains.
5. **Delete.** With the preview focused, press **D**. The yellow string should remain visible while the confirmation is shown. Hold **D** to check that key repeat cannot delete it. Press **Esc** to cancel, then press **D** followed by **Enter** within three seconds. Only the selected string should disappear. Press **Esc** to close the preview.

`airstrings/string_engine.py` uses mirrored preview pixels for endpoint hit tests, geometry, and straight-line length. The pointer follows the index fingertip, and a grab preserves its starting offset. At 640 × 480, the capture radius is 44 pixels. Slow movements get more smoothing than fast movements. A confirmed string can be resized below the 40-pixel minimum for creating a new string. Strings last for the current preview session.

### Remaining usability limitations

- Partly clipped or overlapping hands can interrupt tracking near the frame edge. After a brief interruption, a hand that returns farther away resumes from the frozen endpoint, so the fingertip can sit visibly away from it until the next grab.
- Two-handed creation still depends on both hands being tracked within the pairing window. An unfinished draft can expire after a longer gap and needs a fresh pair of pinches.

Run the gesture, string engine, and preview tests without a webcam.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Module 4 — Plucked-string audio

Run the keyboard sound test from PowerShell in the repository root. It runs in the terminal and needs no webcam or hand-tracking model.

```powershell
.\.venv\Scripts\python.exe -m airstrings.audio_test
```

- Press **A S D F G H J K** to play the eight notes from C3 to C4.
- Tap several keys quickly to hear notes ring together, or press **Space** to play a C major chord.
- Press **Q** or **Esc** to exit.

Use `--volume` (0 to 1, default 0.77) and `--decay` (0.05 to 5 seconds, default 1.5) to change the loudness and ring time.

```powershell
.\.venv\Scripts\python.exe -m airstrings.audio_test --volume 0.4 --decay 2.5
```

If the default output is unavailable or you want to use a different speaker or headset, list the devices and pass the index of a device with output channels.

```powershell
.\.venv\Scripts\python.exe -m sounddevice
.\.venv\Scripts\python.exe -m airstrings.audio_test --device 3
```

`airstrings/audio_engine.py` generates each pluck with NumPy. A short, softened pick attack gives way to a warmer string tone. Karplus–Strong synthesis smooths the pulse each time it passes through the delay loop, so the string loses brightness as it rings. A SoundDevice callback mixes up to 12 voices in the background and lowers the mix gain when peaks approach the output ceiling. Extra plucks are dropped when all voices are busy.

For future use with virtual strings, pass `Segment.length` to `frequency_from_length()` and pass that frequency to `AudioEngine.pluck()`. Doubling the length halves the pitch. The mapping clamps lengths to 40–640 preview pixels, which gives a range of approximately 82.4–1318.5 Hz (E2–E6).

Run all automated tests, including audio tests that simulate the output device, with the same `unittest` command above.

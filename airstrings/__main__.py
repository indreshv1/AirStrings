"""Run the AirStrings hand tracking preview with python -m airstrings."""

import argparse
from collections import deque
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .camera import open_webcam, read_frame
from .hand_tracking import HAND_CONNECTIONS, HandTracker, TrackedHand

WINDOW_TITLE = "AirStrings Hand Tracking"
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
HAND_COLORS = {"Left": (255, 210, 70), "Right": (80, 235, 120)}
MAX_TRACKING_FAILURES = 15


def draw_label(frame: NDArray[np.uint8], label: str, x: int, y: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, label, (x, y), font, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (x, y), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hand(frame: NDArray[np.uint8], hand: TrackedHand) -> None:
    height, width = frame.shape[:2]
    # Reflect x for the preview. The tracker sees the original camera orientation.
    pixels = [
        (width - 1 - round(x * (width - 1)), round(y * (height - 1)))
        for x, y, _ in hand.landmarks
    ]
    color = HAND_COLORS.get(hand.side, (200, 200, 200))
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pixels[start], pixels[end], color, 2, cv2.LINE_AA)
    for point in pixels:
        cv2.circle(frame, point, 4, (0, 0, 0), cv2.FILLED, cv2.LINE_AA)
    for point in pixels:
        cv2.circle(frame, point, 3, color, cv2.FILLED, cv2.LINE_AA)

    wrist_x, wrist_y = pixels[0]
    label_x = min(max(wrist_x + 8, 0), max(width - 85, 0))
    label_y = min(max(wrist_y - 8, 18), height - 4)
    draw_label(frame, hand.side, label_x, label_y)


def run_preview(camera_index: int) -> None:
    frame_times: deque[float] = deque(maxlen=30)
    failures = 0

    with open_webcam(camera_index) as camera, HandTracker(MODEL_PATH) as tracker:
        while True:
            frame = read_frame(camera)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                hands = tracker.track(rgb_frame)
            except (RuntimeError, ValueError) as error:
                failures += 1
                hands = []
                if failures == 1:
                    print(f"Hand tracking interrupted. Retrying. {error}", file=sys.stderr)
                if failures >= MAX_TRACKING_FAILURES:
                    raise RuntimeError(f"Hand tracking could not recover. {error}") from error
            else:
                failures = 0

            preview = cv2.flip(frame, 1)
            for hand in hands:
                draw_hand(preview, hand)

            frame_times.append(perf_counter())
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                draw_label(preview, f"FPS {fps:.1f}", 10, 23)
            if failures:
                draw_label(preview, "Tracking interrupted. Retrying.", 10, 46)
            elif not hands:
                draw_label(preview, "No hands in view", 10, 46)

            cv2.imshow(WINDOW_TITLE, preview)
            if cv2.waitKey(1) == 27:
                return
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview webcam hand tracking.")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    args = parser.parse_args()
    try:
        run_preview(args.camera)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"AirStrings: {error}", file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

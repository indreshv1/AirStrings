"""Run the AirStrings webcam prototype with python -m airstrings."""

import argparse
from collections import deque
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .camera import open_webcam, read_frame
from .gesture_recognition import GestureRecognizer, PinchPhase
from .hand_tracking import HAND_CONNECTIONS, HandTracker, TrackedHand
from .string_engine import PinchSample, Point, Segment, StringEngine

WINDOW_TITLE = "AirStrings Hand Tracking"
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
HAND_COLORS = {"Left": (255, 210, 70), "Right": (80, 235, 120)}
MAX_TRACKING_FAILURES = 15
PINCH_LABEL_SECONDS = 0.4
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.55
STRING_COLOR = (255, 210, 115)
SELECTED_STRING_COLOR = (45, 230, 255)
DRAFT_STRING_COLOR = (240, 170, 255)
HOVER_COLOR = (100, 255, 150)
LANDMARK_EDGE_MARGIN = 0.01
DELETE_CONFIRM_SECONDS = 3.0


def draw_label(frame: NDArray[np.uint8], label: str, x: int, y: int) -> None:
    cv2.putText(frame, label, (x, y), LABEL_FONT, LABEL_SCALE, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (x, y), LABEL_FONT, LABEL_SCALE, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hand(frame: NDArray[np.uint8], hand: TrackedHand, label: str) -> None:
    height, width = frame.shape[:2]
    if len(hand.landmarks) != 21 or not all(isfinite(x) and isfinite(y) for x, y, _ in hand.landmarks):
        return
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
    (text_width, _), _ = cv2.getTextSize(label, LABEL_FONT, LABEL_SCALE, 3)
    label_x = min(max(wrist_x + 8, 0), max(width - text_width - 4, 0))
    label_y = min(max(wrist_y - 8, 18), height - 4)
    draw_label(frame, label, label_x, label_y)


def pinch_position(hand: TrackedHand, width: int, height: int) -> Point | None:
    """Return a mirrored index-tip position when the whole hand is in view."""
    margin = LANDMARK_EDGE_MARGIN
    if len(hand.landmarks) != 21 or not all(
        margin <= x <= 1 - margin and margin <= y <= 1 - margin and isfinite(z)
        for x, y, z in hand.landmarks
    ):
        return None
    x, y, _ = hand.landmarks[8]
    return (1 - x) * (width - 1), y * (height - 1)


def draw_string(
    frame: NDArray[np.uint8], segment: Segment, color: tuple[int, int, int], *,
    selected: bool = False, draft: bool = False,
) -> None:
    start_x, start_y = segment.start
    end_x, end_y = segment.end
    start = (round(start_x), round(start_y))
    end = (round(end_x), round(end_y))
    thickness = 4 if selected else 2
    radius = 8 if selected else 6
    cv2.line(frame, start, end, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
    for endpoint in (start, end):
        cv2.circle(frame, endpoint, radius + 1, (0, 0, 0), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, endpoint, radius, color, 2, cv2.LINE_AA)

    label = f"{segment.length:.0f} px"
    if draft:
        label = f"Draft {label}"
    height, width = frame.shape[:2]
    (text_width, _), _ = cv2.getTextSize(label, LABEL_FONT, LABEL_SCALE, 3)
    x = min(max(round((start_x + end_x - text_width) / 2), 4), max(4, width - text_width - 4))
    y = min(max(round((start_y + end_y) / 2) - 10, 18), height - 4)
    draw_label(frame, label, x, y)


def run_preview(camera_index: int) -> None:
    frame_times: deque[float] = deque(maxlen=30)
    recognizer = GestureRecognizer()
    engine = StringEngine()
    transition_labels: dict[str, tuple[PinchPhase, float]] = {}
    delete_target: int | None = None
    delete_until = 0.0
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

            height, width = frame.shape[:2]
            positions = [pinch_position(hand, width, height) for hand in hands]
            gestures = recognizer.update(
                hands, frame_width=width, frame_height=height,
                usable=[position is not None for position in positions], retain_pinches=engine.held_hands,
            )
            preview = cv2.flip(frame, 1)
            now = perf_counter()
            previous_transitions = transition_labels
            transition_labels = {}
            pinches = {}
            for hand, gesture, position in zip(hands, gestures, positions, strict=True):
                label = hand.side
                if gesture is not None:
                    phase = gesture.pinch
                    if recognizer.pinch_is_opening(hand.side) or phase is PinchPhase.RELEASE:
                        position = None
                    pinches[hand.side] = PinchSample(position, phase)
                    transition = previous_transitions.get(hand.side)
                    if phase in (PinchPhase.START, PinchPhase.RELEASE):
                        transition = (phase, now + PINCH_LABEL_SECONDS)
                    if transition is not None and now < transition[1]:
                        transition_labels[hand.side] = transition
                        label = f"{hand.side}: {transition[0]}"
                    elif phase is PinchPhase.HOLD:
                        label = f"{hand.side}: {phase}"
                    elif gesture.open_palm:
                        label = f"{hand.side}: Open palm"
                draw_hand(preview, hand, label)

            engine.update(pinches, now=now, frame_size=(width, height))
            strings = engine.strings
            selected_id = engine.selected_id
            for string_id, segment in strings.items():
                if string_id != selected_id:
                    draw_string(preview, segment, STRING_COLOR)
            if selected_id is not None:
                draw_string(preview, strings[selected_id], SELECTED_STRING_COLOR, selected=True)
            for string_id, index in engine.hovered_endpoints:
                segment = strings[string_id]
                x, y = (segment.start, segment.end)[index]
                endpoint = round(x), round(y)
                cv2.circle(preview, endpoint, 14, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.circle(preview, endpoint, 14, HOVER_COLOR, 2, cv2.LINE_AA)
            draft = engine.draft
            if draft is not None:
                draw_string(preview, draft, DRAFT_STRING_COLOR, draft=True)

            frame_times.append(now)
            if len(frame_times) > 1:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                draw_label(preview, f"FPS {fps:.1f}", 10, 23)
            if failures:
                draw_label(preview, "Tracking interrupted. Retrying.", 10, 46)
            elif not hands:
                draw_label(preview, "No hands in view", 10, 46)
            if not engine.can_delete or selected_id != delete_target or now >= delete_until:
                delete_target = None
            if delete_target is not None:
                hint = "Enter to delete selected string | Esc to cancel"
            elif engine.tracking_paused:
                hint = "Bring your pinching hand back into view"
            elif engine.waiting_for_second_pinch:
                hint = "Pinch with your other hand to start a string"
            else:
                hint = "Point at an endpoint, then pinch to move it"
            draw_label(preview, "Two-hand pinch to create | D to delete", 10, height - 32)
            draw_label(preview, hint, 10, height - 12)

            cv2.imshow(WINDOW_TITLE, preview)
            key = cv2.waitKey(1)
            if key == 27:
                if delete_target is None:
                    return
                delete_target = None
            elif key in (ord("d"), ord("D")) and engine.can_delete and delete_target is None:
                delete_target = selected_id
                delete_until = now + DELETE_CONFIRM_SECONDS
            elif key in (10, 13) and delete_target is not None:
                engine.delete_selected()
                delete_target = None
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                return


def main() -> int:
    parser = argparse.ArgumentParser(description="Control virtual strings with webcam hand gestures.")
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

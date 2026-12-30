"""MediaPipe video tracking with normalized landmark coordinates."""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

vision = mp.tasks.vision
HAND_CONNECTIONS = tuple(
    (connection.start, connection.end)
    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS
)

Point = tuple[float, float, float]


@dataclass(frozen=True)
class TrackedHand:
    """One hand's handedness and 21 normalized points in input image order."""

    side: str
    landmarks: tuple[Point, ...]

    @property
    def fingers(self) -> dict[str, tuple[Point, ...]]:
        """Return the four points of each finger, ordered from base to tip."""
        return {
            "thumb": self.landmarks[1:5],
            "index": self.landmarks[5:9],
            "middle": self.landmarks[9:13],
            "ring": self.landmarks[13:17],
            "pinky": self.landmarks[17:21],
        }


class HandTracker:
    def __init__(self, model_path: Path) -> None:
        try:
            model = model_path.read_bytes()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Hand Landmarker model missing at {model_path}. "
                "See the model download command in README.md."
            ) from error

        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_: object) -> None:
        self._landmarker.close()

    def track(self, rgb_frame: NDArray[np.uint8]) -> list[TrackedHand]:
        """Track an unmirrored RGB frame and return its detected hands."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(monotonic_ns() // 1_000_000, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        hands = []
        for landmarks, categories in zip(result.hand_landmarks, result.handedness, strict=True):
            side = categories[0].category_name if categories else None
            points = tuple((point.x, point.y, point.z) for point in landmarks)
            hands.append(TrackedHand(side=side or "Unknown", landmarks=points))
        return hands

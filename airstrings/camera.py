"""OpenCV webcam capture and cleanup."""

from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np
from numpy.typing import NDArray


@contextmanager
def open_webcam(index: int) -> Iterator[cv2.VideoCapture]:
    camera = cv2.VideoCapture()
    try:
        if not camera.open(index):
            raise RuntimeError(
                f"Could not open webcam {index}. Check Windows camera permissions, "
                "close other apps using it, or try another index with --camera."
            )
        yield camera
    finally:
        camera.release()


def read_frame(camera: cv2.VideoCapture) -> NDArray[np.uint8]:
    success, frame = camera.read()
    if not success or frame is None or frame.size == 0:
        raise RuntimeError("Could not read a webcam frame. Check the camera and try again.")
    return frame

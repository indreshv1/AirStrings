"""Recognize gestures from the landmarks in successive webcam frames."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import dist, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .hand_tracking import Point, TrackedHand


# Distances are expressed as fractions of the estimated palm size.
PINCH_START_DISTANCE = 0.30
PINCH_RELEASE_DISTANCE = 0.45
RETAINED_PINCH_RELEASE_DISTANCE = 0.55
FIST_TUCK_MARGIN = 0.15
OPEN_PALM_DISTANCE = 0.65
CONFIRM_FRAMES = 3
FORGET_AFTER_FRAMES = 3


class PinchPhase(StrEnum):
    START = "Pinch start"
    HOLD = "Pinch hold"
    RELEASE = "Pinch release"


@dataclass(frozen=True)
class HandGesture:
    """A hand's gesture for this frame, with one-frame start and release events."""

    pinch: PinchPhase | None
    open_palm: bool


@dataclass
class _DebouncedFlag:
    active: bool = False
    pending_frames: int = 0

    def update(self, detected: bool) -> bool:
        """Return whether a sustained observation changed the active state."""
        if detected == self.active:
            self.pending_frames = 0
            return False
        self.pending_frames += 1
        if self.pending_frames < CONFIRM_FRAMES:
            return False
        self.active = detected
        self.pending_frames = 0
        return True


@dataclass
class _HandState:
    pinch: _DebouncedFlag = field(default_factory=_DebouncedFlag)
    palm: _DebouncedFlag = field(default_factory=_DebouncedFlag)
    missed_frames: int = 0


def _can_start_pinch(points: tuple[Point, ...], palm_size: float, pinch_gap: float) -> bool:
    thumb_tip = points[4]
    if any(dist(thumb_tip, points[tip]) <= pinch_gap for tip in (12, 16, 20)):
        return False

    # In a tight fist, all four fingertips fold back toward the wrist.
    wrist = points[0]
    tucked = all(
        dist(wrist, points[base + 3]) < dist(wrist, points[base]) - FIST_TUCK_MARGIN * palm_size
        for base in (5, 9, 13, 17)
    )
    return not tucked


def _finger_is_extended(finger: Sequence[Point], wrist: Point, palm_size: float) -> bool:
    base, _, _, tip = finger
    finger_length = sum(dist(a, b) for a, b in zip(finger, finger[1:]))
    # A straight finger spans almost the entire length of its three segments.
    return (
        finger_length > 0
        and dist(base, tip) >= 0.92 * finger_length
        and dist(wrist, tip) - dist(wrist, base) >= 0.25 * palm_size
    )


def _is_open_palm(points: tuple[Point, ...], palm_size: float, pinch_distance: float) -> bool:
    return (
        pinch_distance >= OPEN_PALM_DISTANCE
        and dist(points[4], points[5]) >= 0.45 * palm_size
        and _finger_is_extended(points[1:5], points[0], palm_size)
        and all(
            _finger_is_extended(points[base:base + 4], points[0], palm_size)
            for base in (5, 9, 13, 17)
        )
    )


class GestureRecognizer:
    """Maintain one gesture state per unambiguously labeled hand."""

    def __init__(self) -> None:
        self._states: dict[str, _HandState] = {}

    def pinch_is_opening(self, side: str) -> bool:
        """Report when an active pinch is waiting for release confirmation."""
        state = self._states.get(side)
        return state is not None and state.pinch.active and state.pinch.pending_frames > 0

    def update(
        self, hands: Sequence[TrackedHand], *, frame_width: int, frame_height: int,
        usable: Sequence[bool] | None = None, retain_pinches: Collection[str] = (),
    ) -> list[HandGesture | None]:
        """Process one frame, returning a result in the same order as the input.

        Call with an empty sequence when tracking finds no hands. An unknown,
        duplicate, or unusable hand returns None and does not advance any gesture.
        The caller can mark clipped observations unusable and preserve established
        pinches through tracking gaps while an interaction depends on them.
        """
        # MediaPipe scales x and depth by width. Convert y to the same units.
        vertical_scale = frame_height / frame_width
        side_counts = Counter(hand.side for hand in hands)
        observed = set()
        gestures = []
        for index, hand in enumerate(hands):
            if hand.side not in ("Left", "Right") or side_counts[hand.side] != 1:
                gestures.append(None)
                continue
            if usable is not None and not usable[index]:
                gestures.append(None)
                continue

            points = tuple((x, y * vertical_scale, z) for x, y, z in hand.landmarks)
            if len(points) != 21 or not all(isfinite(value) for point in points for value in point):
                gestures.append(None)
                continue

            # Average wrist-to-middle-knuckle length and index-to-pinky knuckle width.
            palm_size = (dist(points[0], points[9]) + dist(points[5], points[17])) / 2
            if palm_size <= 1e-6:
                gestures.append(None)
                continue

            observed.add(hand.side)
            if hand.side not in self._states:
                self._states[hand.side] = _HandState()
            state = self._states[hand.side]
            state.missed_frames = 0
            pinch_gap = dist(points[4], points[8])
            pinch_distance = pinch_gap / palm_size
            threshold = PINCH_START_DISTANCE
            if state.pinch.active:
                if hand.side in retain_pinches:
                    threshold = RETAINED_PINCH_RELEASE_DISTANCE
                else:
                    threshold = PINCH_RELEASE_DISTANCE
            pinch_detected = pinch_distance <= threshold
            if pinch_detected and not state.pinch.active:
                pinch_detected = _can_start_pinch(points, palm_size, pinch_gap)
            changed = state.pinch.update(pinch_detected)
            if state.pinch.active:
                phase = PinchPhase.START if changed else PinchPhase.HOLD
            else:
                phase = PinchPhase.RELEASE if changed else None

            state.palm.update(_is_open_palm(points, palm_size, pinch_distance))
            gestures.append(HandGesture(pinch=phase, open_palm=state.palm.active and phase is None))

        for side in self._states.keys() - observed:
            state = self._states[side]
            state.missed_frames += 1
            state.pinch.pending_frames = 0
            state.palm.pending_frames = 0
            if state.missed_frames >= FORGET_AFTER_FRAMES and not (
                state.pinch.active and side in retain_pinches
            ):
                del self._states[side]

        return gestures

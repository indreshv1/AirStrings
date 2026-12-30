"""Screen-space string geometry and interactions driven by pinch events."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import dist, expm1

from .gesture_recognition import PinchPhase


Point = tuple[float, float]
Endpoint = tuple[int, int]
ENDPOINT_GRAB_RADIUS = 44
MIN_STRING_LENGTH = 40
PINCH_PAIR_SECONDS = 1.0
PAIR_TRACKING_GRACE_SECONDS = 0.25
DRAFT_HOLD_SECONDS = 0.08
DRAFT_TRACKING_GRACE_SECONDS = 0.75
GRAB_TRACKING_GRACE_SECONDS = 1.0
DUPLICATE_ENDPOINT_DISTANCE = 8
FAST_MOTION_DISTANCE = 28


@dataclass(frozen=True)
class Segment:
    start: Point
    end: Point

    @property
    def length(self) -> float:
        """Return the straight-line distance in preview pixels."""
        return dist(self.start, self.end)

    def with_endpoint(self, index: int, position: Point) -> "Segment":
        if index == 0:
            return Segment(position, self.end)
        return Segment(self.start, position)

    def has_matching_endpoints(self, other: "Segment", tolerance: float) -> bool:
        return (
            max(dist(self.start, other.start), dist(self.end, other.end)) <= tolerance
            or max(dist(self.start, other.end), dist(self.end, other.start)) <= tolerance
        )


@dataclass(frozen=True)
class PinchSample:
    position: Point | None
    phase: PinchPhase | None


@dataclass
class _EndpointMotion:
    position: Point
    last_update: float
    offset: Point = (0, 0)
    missing_since: float | None = None

    def update(
        self, sample: PinchSample | None, now: float, frame_size: tuple[int, int] | None,
    ) -> None:
        if sample is None or sample.phase is None:
            if self.missing_since is None:
                self.missing_since = now
            return
        if sample.position is None:
            return

        x, y = sample.position
        old_x, old_y = self.position
        motion_scale = min(frame_size) / 480 if frame_size is not None else 1
        fast_distance = FAST_MOTION_DISTANCE * motion_scale
        if self.missing_since is not None:
            # Keep the original grip through small gaps. Re-anchor a displaced hand
            # at the frozen endpoint so it cannot pull the string across the frame.
            target = (x + self.offset[0], y + self.offset[1])
            if dist(self.position, target) > fast_distance:
                self.offset = (old_x - x, old_y - y)
            self.missing_since = None
            self.last_update = now
            return

        x += self.offset[0]
        y += self.offset[1]
        if frame_size is not None:
            width, height = frame_size
            x = min(max(x, 0), width - 1)
            y = min(max(y, 0), height - 1)

        # Stronger filtering for small changes and a faster response during a sweep.
        travel = dist(self.position, (x, y))
        tau = 0.065 - 0.057 * min(travel / fast_distance, 1)
        weight = -expm1(-max(now - self.last_update, 0) / tau)
        self.position = (old_x + weight * (x - old_x), old_y + weight * (y - old_y))
        self.last_update = now


@dataclass
class _Draft:
    endpoints: dict[str, _EndpointMotion]
    started_at: float
    released: set[str] = field(default_factory=set)

    @property
    def segment(self) -> Segment:
        start, end = self.endpoints.values()
        return Segment(start.position, end.position)


@dataclass
class _Grab:
    hand: str
    string_id: int
    endpoint: int
    motion: _EndpointMotion


class StringEngine:
    """Store confirmed strings and preview one draft or endpoint grab at a time."""

    def __init__(self) -> None:
        self._strings: dict[int, Segment] = {}
        self._next_id = 1
        self._selected_id: int | None = None
        self._draft: _Draft | None = None
        self._grab: _Grab | None = None
        self._pending_starts: dict[str, float] = {}
        self._pinching: set[str] = set()
        self.hovered_endpoints: set[Endpoint] = set()

    @property
    def strings(self) -> dict[int, Segment]:
        """Return a snapshot of the strings to draw, including any live drag."""
        strings = self._strings.copy()
        if self._grab is not None:
            grab = self._grab
            strings[grab.string_id] = strings[grab.string_id].with_endpoint(grab.endpoint, grab.motion.position)
        return strings

    @property
    def selected_id(self) -> int | None:
        return self._selected_id

    @property
    def draft(self) -> Segment | None:
        return self._draft.segment if self._draft is not None else None

    @property
    def held_hands(self) -> frozenset[str]:
        return frozenset(self._pinching)

    @property
    def waiting_for_second_pinch(self) -> bool:
        return bool(self._pending_starts)

    @property
    def tracking_paused(self) -> bool:
        if self._grab is not None:
            return self._grab.motion.missing_since is not None
        return self._draft is not None and any(
            motion.missing_since is not None for hand, motion in self._draft.endpoints.items()
            if hand not in self._draft.released
        )

    @property
    def can_delete(self) -> bool:
        return (
            self._selected_id is not None and self._draft is None
            and self._grab is None and not self._pending_starts
        )

    def delete_selected(self) -> None:
        if self._selected_id is None or not self.can_delete:
            return
        del self._strings[self._selected_id]
        self._selected_id = None
        self.hovered_endpoints.clear()

    def update(
        self, hands: Mapping[str, PinchSample], *, now: float, frame_size: tuple[int, int] | None = None,
    ) -> None:
        """Process up to two hands by stable ID, using monotonic time in seconds.

        A missing hand has no entry. A sample without a position can report release
        or freeze motion while the recognizer decides whether an opening is intentional.
        """
        starts = {
            hand: sample.position
            for hand, sample in hands.items()
            if sample.phase is PinchPhase.START and hand not in self._pinching
            and sample.position is not None
        }
        for hand, sample in hands.items():
            if sample.phase in (PinchPhase.START, PinchPhase.HOLD):
                self._pinching.add(hand)
            elif sample.phase is PinchPhase.RELEASE:
                self._pinching.discard(hand)

        self.hovered_endpoints.clear()
        if self._draft is not None:
            if self._draft.released.intersection(starts):
                self._draft = None
            else:
                self._update_draft(hands, now, frame_size)
            return
        if self._grab is not None:
            self._update_grab(hands.get(self._grab.hand), now, frame_size)
            return

        self._pending_starts = {
            hand: started_at for hand, started_at in self._pending_starts.items()
            if hand in self._pinching
        }
        if self._pending_starts:
            paired = len(self._pending_starts) == 2
            lifetime = PAIR_TRACKING_GRACE_SECONDS if paired else PINCH_PAIR_SECONDS
            if now - max(self._pending_starts.values()) > lifetime:
                self._pending_starts.clear()
        radius = ENDPOINT_GRAB_RADIUS if frame_size is None else max(32, min(frame_size) * 44 / 480)
        if self._start_grab(starts, now, radius):
            self._pending_starts.clear()
            return
        for sample in hands.values():
            if sample.phase is None and sample.position is not None:
                hit = self._nearest_endpoint(sample.position, radius)
                if hit is not None:
                    _, endpoint = hit
                    self.hovered_endpoints.add(endpoint)

        self._pending_starts.update(dict.fromkeys(starts, now))
        endpoints = {}
        for hand in self._pending_starts:
            sample = hands.get(hand)
            if sample is not None and sample.position is not None and sample.phase in (
                PinchPhase.START, PinchPhase.HOLD
            ):
                endpoints[hand] = _EndpointMotion(sample.position, now)
        if len(endpoints) == 2:
            self._draft = _Draft(endpoints, now)
            self._pending_starts.clear()
            self.hovered_endpoints.clear()

    def _update_draft(
        self, hands: Mapping[str, PinchSample], now: float, frame_size: tuple[int, int] | None,
    ) -> None:
        draft = self._draft
        assert draft is not None
        for hand, motion in draft.endpoints.items():
            if hand in draft.released:
                continue
            sample = hands.get(hand)
            if (sample is None or sample.phase is None) and motion.missing_since is not None and (
                now - motion.missing_since >= DRAFT_TRACKING_GRACE_SECONDS
            ):
                self._draft = None
                return
            if sample is not None and sample.phase is PinchPhase.RELEASE:
                if now - draft.started_at < DRAFT_HOLD_SECONDS:
                    self._draft = None
                    return
                draft.released.add(hand)
            else:
                motion.update(sample, now, frame_size)

        if len(draft.released) == 2:
            segment = draft.segment
            if segment.length >= MIN_STRING_LENGTH and not any(
                segment.has_matching_endpoints(existing, DUPLICATE_ENDPOINT_DISTANCE)
                for existing in self._strings.values()
            ):
                self._strings[self._next_id] = segment
                self._selected_id = self._next_id
                self._next_id += 1
            self._draft = None

    def _nearest_endpoint(self, position: Point, radius: float) -> tuple[float, Endpoint] | None:
        nearest = None
        nearest_distance = radius
        for string_id, segment in self._strings.items():
            for index, endpoint in enumerate((segment.start, segment.end)):
                distance = dist(endpoint, position)
                if distance <= nearest_distance:
                    nearest_distance = distance
                    nearest = (distance, (string_id, index))
        return nearest

    def _start_grab(self, starts: Mapping[str, Point], now: float, radius: float) -> bool:
        targets = []
        for hand, position in starts.items():
            hit = self._nearest_endpoint(position, radius)
            if hit is not None:
                distance, endpoint = hit
                targets.append((distance, hand, endpoint))
        if not targets:
            return False
        _, hand, (string_id, index) = min(targets)
        segment = self._strings[string_id]
        endpoint_x, endpoint_y = (segment.start, segment.end)[index]
        x, y = starts[hand]
        motion = _EndpointMotion((endpoint_x, endpoint_y), now, (endpoint_x - x, endpoint_y - y))
        self._grab = _Grab(hand, string_id, index, motion)
        self._selected_id = string_id
        return True

    def _update_grab(
        self, sample: PinchSample | None, now: float, frame_size: tuple[int, int] | None,
    ) -> None:
        grab = self._grab
        assert grab is not None
        missing_since = grab.motion.missing_since
        timed_out = missing_since is not None and now - missing_since >= GRAB_TRACKING_GRACE_SECONDS
        released = sample is not None and sample.phase is PinchPhase.RELEASE
        if released or timed_out:
            # Finish at the displayed position. Keep waiting for a real pinch
            # release so a returning closed hand cannot start another grab.
            segment = self._strings[grab.string_id]
            self._strings[grab.string_id] = segment.with_endpoint(grab.endpoint, grab.motion.position)
            self._grab = None
        else:
            grab.motion.update(sample, now, frame_size)

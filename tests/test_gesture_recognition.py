"""Exercise gesture recognition with synthetic landmarks in webcam coordinates."""

from math import cos, dist, sin
from unittest import TestCase

from airstrings.gesture_recognition import GestureRecognizer, HandGesture, PinchPhase
from airstrings.hand_tracking import TrackedHand


OPEN_HAND = (
    (0.00, 0.00, 0.00),  # Wrist
    (-0.19, -0.18, 0.00), (-0.40, -0.32, 0.00), (-0.57, -0.49, 0.00), (-0.72, -0.67, 0.00),
    (-0.31, -0.65, 0.00), (-0.36, -0.98, 0.00), (-0.39, -1.17, 0.00), (-0.41, -1.33, 0.00),
    (-0.03, -0.75, 0.00), (-0.03, -1.13, 0.00), (-0.03, -1.36, 0.00), (-0.03, -1.53, 0.00),
    (0.19, -0.69, 0.00), (0.22, -1.04, 0.00), (0.24, -1.24, 0.00), (0.25, -1.41, 0.00),
    (0.38, -0.56, 0.00), (0.45, -0.83, 0.00), (0.49, -0.97, 0.00), (0.52, -1.09, 0.00),
)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PALM_SIZE = (dist(OPEN_HAND[0], OPEN_HAND[9]) + dist(OPEN_HAND[5], OPEN_HAND[17])) / 2


def make_hand(
    side: str = "Left",
    *,
    gap: float | None = None,
    depth_gap: float = 0,
    curled_base: int | None = None,
    scale: float = 0.20,
    rotation: float = 0,
    frame_width: int = FRAME_WIDTH,
    frame_height: int = FRAME_HEIGHT,
) -> TrackedHand:
    points = list(OPEN_HAND)
    if gap is not None:
        # Bring the index tip near the thumb and set their separation in palm sizes.
        points[8] = (-0.43, -0.76, 0)
        points[4] = (-0.43 - gap * PALM_SIZE, -0.76, depth_gap * PALM_SIZE)
    if curled_base is not None:
        x, y, z = points[curled_base + 1]
        points[curled_base + 2] = (x + 0.13, y + 0.03, z)
        points[curled_base + 3] = (x + 0.08, y + 0.15, z)

    # Rotate and scale in image space, then apply the tracker's per-axis normalization.
    landmarks = tuple(
        (
            0.45 + scale * (x * cos(rotation) - y * sin(rotation)),
            0.70 + scale * (x * sin(rotation) + y * cos(rotation)) * frame_width / frame_height,
            scale * z,
        )
        for x, y, z in points
    )
    return TrackedHand(side=side, landmarks=landmarks)


class GestureRecognizerTests(TestCase):
    def setUp(self) -> None:
        self.recognizer = GestureRecognizer()

    def frame(
        self, *hands: TrackedHand, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT
    ) -> list[HandGesture | None]:
        return self.recognizer.update(hands, frame_width=width, frame_height=height)

    def test_pinch_starts_holds_and_releases_once_per_transition(self) -> None:
        closed = make_hand(gap=0.10)
        separated = make_hand(gap=0.60)

        self.assertEqual(self.frame(closed), [HandGesture(None, False)])
        self.assertEqual(self.frame(closed), [HandGesture(None, False)])
        self.assertEqual(self.frame(closed), [HandGesture(PinchPhase.START, False)])
        self.assertEqual(self.frame(closed), [HandGesture(PinchPhase.HOLD, False)])

        self.assertEqual(self.frame(separated), [HandGesture(PinchPhase.HOLD, False)])
        self.assertEqual(self.frame(separated), [HandGesture(PinchPhase.HOLD, False)])
        self.assertEqual(self.frame(separated), [HandGesture(PinchPhase.RELEASE, False)])
        self.assertEqual(self.frame(separated), [HandGesture(None, False)])

    def test_brief_spikes_and_distances_between_thresholds_do_not_toggle_pinch(self) -> None:
        closed = make_hand(gap=0.20)
        borderline = make_hand(gap=0.38)
        separated = make_hand(gap=0.55)

        for hand in (closed, closed, borderline, borderline, closed, separated):
            self.assertEqual(self.frame(hand), [HandGesture(None, False)])
        for _ in range(3):
            self.frame(closed)
        for hand in (separated, separated, borderline, borderline, separated, closed):
            self.assertEqual(self.frame(hand), [HandGesture(PinchPhase.HOLD, False)])

    def test_pinch_distance_adjusts_for_hand_size_and_frame_shape(self) -> None:
        for scale, width, height in ((0.08, 640, 480), (0.32, 1280, 720), (0.20, 480, 640)):
            for gap, expected in ((0.28, PinchPhase.START), (0.32, None)):
                with self.subTest(scale=scale, width=width, height=height, gap=gap):
                    self.recognizer = GestureRecognizer()
                    hand = make_hand(
                        gap=gap, scale=scale, rotation=0.75, frame_width=width, frame_height=height
                    )
                    for _ in range(2):
                        self.frame(hand, width=width, height=height)
                    self.assertEqual(
                        self.frame(hand, width=width, height=height), [HandGesture(expected, False)]
                    )

    def test_closed_fist_with_thumb_near_index_does_not_start_pinch(self) -> None:
        points = list(make_hand().landmarks)
        wrist_y = points[0][1]
        for base in (5, 9, 13, 17):
            x, y, _ = points[base]
            points[base + 1] = (x, y - 0.02, -0.025)
            points[base + 2] = (x, y + 0.01, -0.04)
            points[base + 3] = (x, y + 0.38 * (wrist_y - y), -0.025)
        index_x, index_y, index_z = points[8]
        points[4] = (index_x - 0.015, index_y, index_z)
        fist = TrackedHand("Left", tuple(points))

        for _ in range(3):
            self.assertEqual(self.frame(fist), [HandGesture(None, False)])

        # A pinch can still start with the other three fingers curled.
        pinch_landmarks = make_hand(gap=0.10).landmarks
        pinch = TrackedHand("Left", pinch_landmarks[:9] + fist.landmarks[9:])
        for _ in range(2):
            self.assertEqual(self.frame(pinch), [HandGesture(None, False)])
        self.assertEqual(self.frame(pinch), [HandGesture(PinchPhase.START, False)])

    def test_thumb_touching_another_finger_does_not_start_pinch(self) -> None:
        pinch = make_hand(gap=0.10)
        for other_tip in (12, 16, 20):
            with self.subTest(other_tip=other_tip):
                self.recognizer = GestureRecognizer()
                points = list(pinch.landmarks)
                points[other_tip] = points[4]
                other_contact = TrackedHand(pinch.side, tuple(points))
                for _ in range(3):
                    self.assertEqual(self.frame(other_contact), [HandGesture(None, False)])

        # A clean pinch starts on the same frame as before, even after ambiguous contact.
        for _ in range(2):
            self.assertEqual(self.frame(pinch), [HandGesture(None, False)])
        self.assertEqual(self.frame(pinch), [HandGesture(PinchPhase.START, False)])

        # Extra fingers moving close during an existing pinch should not break the hold.
        for _ in range(3):
            self.assertEqual(self.frame(other_contact), [HandGesture(PinchPhase.HOLD, False)])

    def test_fingertips_overlapping_in_the_image_can_be_separated_in_depth(self) -> None:
        hand = make_hand(gap=0.01, depth_gap=0.65)
        for _ in range(5):
            self.assertEqual(self.frame(hand), [HandGesture(None, False)])

    def test_open_palm_requires_all_extended_fingers_and_sustained_frames(self) -> None:
        open_hand = make_hand(rotation=1.2)
        self.assertEqual(self.frame(open_hand), [HandGesture(None, False)])
        self.assertEqual(self.frame(open_hand), [HandGesture(None, False)])
        self.assertEqual(self.frame(open_hand), [HandGesture(None, True)])

        bent_index = make_hand(curled_base=5)
        self.assertEqual(self.frame(bent_index), [HandGesture(None, True)])
        self.assertEqual(self.frame(open_hand), [HandGesture(None, True)])
        for _ in range(2):
            self.assertEqual(self.frame(bent_index), [HandGesture(None, True)])
        self.assertEqual(self.frame(bent_index), [HandGesture(None, False)])

        for base in (1, 5, 9, 13, 17):
            with self.subTest(curled_finger_base=base):
                hand = make_hand(curled_base=base)
                for _ in range(3):
                    self.assertEqual(self.frame(hand), [HandGesture(None, False)])

    def test_hands_keep_independent_state_when_detection_order_changes(self) -> None:
        left_closed = make_hand("Left", gap=0.10)
        right_open = make_hand("Right")
        right_closed = make_hand("Right", gap=0.10)
        self.frame(left_closed, right_open)
        self.frame(right_open, left_closed)
        self.assertEqual(
            self.frame(right_open, left_closed),
            [HandGesture(None, True), HandGesture(PinchPhase.START, False)],
        )
        for _ in range(2):
            self.frame(right_closed, left_closed)
        self.assertEqual(
            self.frame(left_closed, right_closed),
            [HandGesture(PinchPhase.HOLD, False), HandGesture(PinchPhase.START, False)],
        )

    def test_brief_tracking_gap_preserves_hold_and_long_gap_clears_it(self) -> None:
        left_closed = make_hand("Left", gap=0.10)
        right_closed = make_hand("Right", gap=0.10)
        for _ in range(3):
            self.frame(left_closed, right_closed)

        for _ in range(2):
            self.assertEqual(self.frame(right_closed), [HandGesture(PinchPhase.HOLD, False)])
        self.assertEqual(self.frame(left_closed), [HandGesture(PinchPhase.HOLD, False)])

        for _ in range(3):
            self.assertEqual(self.frame(), [])
        self.assertEqual(self.frame(left_closed), [HandGesture(None, False)])

    def test_missing_frame_interrupts_qualification_for_a_new_pinch(self) -> None:
        closed = make_hand(gap=0.10)
        self.frame(closed)
        self.frame(closed)
        self.frame()
        self.assertEqual(self.frame(closed), [HandGesture(None, False)])

    def test_retained_pinch_ignores_clipped_frames_and_requires_a_clear_release(self) -> None:
        closed = make_hand(gap=0.10)
        partial_open = make_hand(gap=0.50)
        released = make_hand(gap=0.65)
        for _ in range(3):
            self.frame(closed)

        def retained(hand: TrackedHand, *, usable: bool = True) -> list[HandGesture | None]:
            return self.recognizer.update(
                [hand], frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT,
                usable=[usable], retain_pinches={"Left"},
            )

        for _ in range(5):
            self.assertEqual(retained(released, usable=False), [None])
        for _ in range(3):
            self.assertEqual(retained(partial_open), [HandGesture(PinchPhase.HOLD, False)])
        self.assertEqual(retained(released), [HandGesture(PinchPhase.HOLD, False)])
        self.assertTrue(self.recognizer.pinch_is_opening("Left"))
        self.assertEqual(retained(released, usable=False), [None])
        self.assertFalse(self.recognizer.pinch_is_opening("Left"))
        for _ in range(2):
            self.assertEqual(retained(released), [HandGesture(PinchPhase.HOLD, False)])
        self.assertEqual(retained(released), [HandGesture(PinchPhase.RELEASE, False)])

    def test_ambiguous_handedness_cannot_share_or_advance_a_state(self) -> None:
        closed = make_hand(gap=0.10)
        unknown = make_hand("Unknown", gap=0.10)
        self.frame(closed)
        self.frame(closed)
        self.assertEqual(self.frame(closed, closed), [None, None])
        self.assertEqual(self.frame(unknown, closed), [None, HandGesture(None, False)])

    def test_degenerate_landmarks_do_not_trigger_pinch(self) -> None:
        collapsed = TrackedHand("Left", ((0.5, 0.5, 0),) * 21)
        for _ in range(3):
            self.assertEqual(self.frame(collapsed), [None])

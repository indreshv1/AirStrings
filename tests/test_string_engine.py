"""Exercise string interactions with synthetic pinch events."""

from unittest import TestCase

from airstrings.gesture_recognition import PinchPhase
from airstrings.string_engine import PinchSample, Point, Segment, StringEngine


class StringEngineTests(TestCase):
    def setUp(self) -> None:
        self.engine = StringEngine()
        self.start = (100, 100)
        self.end = (220, 190)

    def frame(
        self, now: float, *, left: tuple[Point | None, PinchPhase | None] | None = None,
        right: tuple[Point | None, PinchPhase | None] | None = None,
    ) -> None:
        hands = {}
        if left is not None:
            hands["Left"] = PinchSample(*left)
        if right is not None:
            hands["Right"] = PinchSample(*right)
        self.engine.update(hands, now=now)

    def create(self, start: Point, end: Point, now: float = 0) -> None:
        self.frame(now, left=(start, PinchPhase.START), right=(end, PinchPhase.START))
        self.frame(now + 0.2, left=(start, PinchPhase.RELEASE), right=(end, PinchPhase.RELEASE))

    def test_draft_tracks_both_hands_until_each_releases(self) -> None:
        left = (90, 110)
        right = (290, 260)
        self.frame(0, left=(self.start, PinchPhase.START))
        self.assertIsNone(self.engine.draft)
        self.frame(0.2, left=(left, PinchPhase.HOLD), right=(self.end, PinchPhase.START))
        self.assertEqual(self.engine.draft, Segment(left, self.end))

        # Swapping detection order and releasing one hand must keep endpoint identity.
        self.engine.update({
            "Right": PinchSample(right, PinchPhase.HOLD),
            "Left": PinchSample((300, 300), PinchPhase.RELEASE),
        }, now=0.4)
        self.assertEqual(self.engine.draft.start, left)
        self.assertAlmostEqual(self.engine.draft.end[0], right[0])
        self.assertAlmostEqual(self.engine.draft.end[1], right[1])
        final_draft = self.engine.draft
        self.assertEqual(self.engine.strings, {})

        self.frame(0.5, right=((320, 320), PinchPhase.RELEASE))
        self.assertIsNone(self.engine.draft)
        self.assertEqual(self.engine.strings, {1: final_draft})
        self.assertEqual(self.engine.selected_id, 1)
        self.assertAlmostEqual(self.engine.strings[1].length, 250)
        self.frame(0.6, right=((320, 320), PinchPhase.RELEASE))
        self.assertEqual(len(self.engine.strings), 1)

    def test_stale_single_pinch_or_repeated_start_does_not_pair(self) -> None:
        self.frame(0, left=(self.start, PinchPhase.START))
        self.frame(1.1, left=(self.start, PinchPhase.START))
        self.frame(1.2, left=(self.start, PinchPhase.HOLD), right=(self.end, PinchPhase.START))
        self.frame(1.4, left=(self.start, PinchPhase.RELEASE), right=(self.end, PinchPhase.RELEASE))
        self.assertIsNone(self.engine.draft)
        self.assertEqual(self.engine.strings, {})

    def test_staggered_pinches_pair_after_brief_loss_of_first_hand(self) -> None:
        self.frame(0, left=(self.start, PinchPhase.START))
        self.assertTrue(self.engine.waiting_for_second_pinch)
        self.frame(0.95, right=(self.end, PinchPhase.START))
        self.assertIsNone(self.engine.draft)
        self.frame(1.05, left=(self.start, PinchPhase.HOLD), right=(self.end, PinchPhase.HOLD))
        self.assertEqual(self.engine.draft, Segment(self.start, self.end))
        self.assertFalse(self.engine.waiting_for_second_pinch)
        self.frame(1.15, left=(None, PinchPhase.RELEASE), right=(None, PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings, {1: Segment(self.start, self.end)})

    def test_quick_or_short_draft_is_discarded(self) -> None:
        self.frame(0, left=(self.start, PinchPhase.START), right=(self.end, PinchPhase.START))
        self.frame(0.05, left=(self.start, PinchPhase.RELEASE), right=(self.end, PinchPhase.HOLD))
        self.frame(0.3, right=(self.end, PinchPhase.RELEASE))
        self.assertIsNone(self.engine.draft)
        self.assertEqual(self.engine.strings, {})

        self.create(self.start, (120, 110), now=1)
        self.assertIsNone(self.engine.draft)
        self.assertEqual(self.engine.strings, {})

    def test_multiple_strings_can_be_selected_and_deleted_individually(self) -> None:
        second_start, second_end = (100, 240), (260, 240)
        self.create(self.start, self.end)
        self.create(second_start, second_end, now=1)
        self.assertEqual(len(self.engine.strings), 2)
        self.assertEqual(self.engine.selected_id, 2)

        self.frame(2, left=(self.start, PinchPhase.START))
        self.frame(2.2, left=(self.start, PinchPhase.RELEASE))
        self.assertEqual(self.engine.selected_id, 1)
        self.engine.delete_selected()
        self.engine.delete_selected()
        self.assertEqual(self.engine.strings, {2: Segment(second_start, second_end)})
        self.assertIsNone(self.engine.selected_id)

    def test_endpoint_grab_takes_priority_and_keeps_the_grab_offset(self) -> None:
        self.create(self.start, self.end)
        self.frame(0.8, left=((141, 100), None))
        self.assertEqual(self.engine.hovered_endpoints, {(1, 0)})
        self.frame(1, left=((141, 100), PinchPhase.START), right=((500, 300), PinchPhase.START))
        self.assertIsNone(self.engine.draft)
        self.assertEqual(self.engine.hovered_endpoints, set())
        self.assertEqual(self.engine.strings[1], Segment(self.start, self.end))

        self.frame(1.1, left=((241, 130), PinchPhase.HOLD), right=((500, 300), PinchPhase.HOLD))
        moved = self.engine.strings[1]
        self.assertAlmostEqual(moved.start[0], 200, places=2)
        self.assertAlmostEqual(moved.start[1], 130, places=2)
        self.frame(1.4, left=((400, 400), PinchPhase.RELEASE), right=((500, 300), PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings[1], moved)

        self.frame(2, right=(self.end, PinchPhase.START))
        self.frame(2.1, right=((350, 190), PinchPhase.HOLD))
        self.frame(2.2, right=((350, 190), PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings[1].start, moved.start)
        self.assertAlmostEqual(self.engine.strings[1].end[0], 350, places=2)
        self.assertEqual(self.engine.strings[1].end[1], 190)

    def test_brief_tracking_gap_keeps_draft_at_last_seen_position(self) -> None:
        self.frame(0, left=(self.start, PinchPhase.START), right=(self.end, PinchPhase.START))
        self.frame(0.1, right=(self.end, PinchPhase.HOLD))
        self.frame(0.2, right=(self.end, PinchPhase.HOLD))
        self.assertEqual(self.engine.draft, Segment(self.start, self.end))
        self.frame(0.3, left=(self.start, PinchPhase.RELEASE), right=(self.end, PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings, {1: Segment(self.start, self.end)})

    def test_lost_draft_does_not_restart_from_the_same_held_pinches(self) -> None:
        self.frame(0, left=(self.start, PinchPhase.START), right=(self.end, PinchPhase.START))
        for now in (0.1, 0.3, 0.9):
            self.frame(now)
        self.assertIsNone(self.engine.draft)

        for now in (1.0, 1.1):
            self.frame(now, left=(self.start, None), right=(self.end, None))
        self.frame(1.2, left=(self.start, PinchPhase.START), right=(self.end, PinchPhase.START))
        self.frame(1.4, left=(self.start, PinchPhase.RELEASE), right=(self.end, PinchPhase.RELEASE))
        self.assertIsNone(self.engine.draft)
        self.assertEqual(self.engine.strings, {})
        self.create(self.start, self.end, now=2)
        self.assertEqual(self.engine.strings, {1: Segment(self.start, self.end)})

    def test_grab_freezes_on_loss_and_reattaches_without_a_jump(self) -> None:
        self.create(self.start, self.end)
        self.frame(1, left=(self.start, PinchPhase.START))
        self.frame(1.1, left=((50, 50), PinchPhase.HOLD))
        last_seen = self.engine.strings[1]
        for now in (1.2, 1.3, 1.4):
            self.frame(now, right=((400, 400), PinchPhase.HOLD))
            self.assertEqual(self.engine.strings[1], last_seen)
        self.assertTrue(self.engine.tracking_paused)
        self.frame(1.6, left=((450, 450), None))
        self.frame(1.7, left=((450, 450), PinchPhase.HOLD))
        self.assertEqual(self.engine.strings[1], last_seen)
        self.assertFalse(self.engine.tracking_paused)
        self.frame(1.85, left=((480, 410), PinchPhase.HOLD))
        moved = self.engine.strings[1]
        self.assertAlmostEqual(moved.start[0], last_seen.start[0] + 30, places=3)
        self.assertAlmostEqual(moved.start[1], last_seen.start[1] - 40, places=3)
        self.frame(1.9, left=(None, PinchPhase.HOLD))
        self.frame(2.0, left=((80, 310), PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings[1], moved)

    def test_grab_timeout_keeps_the_frozen_string_and_releases_the_interaction(self) -> None:
        for returning_sample in (None, ((400, 300), PinchPhase.HOLD)):
            with self.subTest(returning_sample=returning_sample):
                self.engine = StringEngine()
                self.create(self.start, self.end)
                self.frame(1, left=(self.start, PinchPhase.START))
                self.frame(1.125, left=((50, 50), PinchPhase.HOLD))
                last_seen = self.engine.strings[1]
                self.assertNotEqual(last_seen.start, self.start)

                self.frame(1.25)
                self.frame(2.24)
                self.assertEqual(self.engine.strings, {1: last_seen})
                self.assertTrue(self.engine.tracking_paused)
                self.assertFalse(self.engine.can_delete)

                self.frame(2.25, left=returning_sample)
                self.assertEqual(self.engine.strings, {1: last_seen})
                self.assertEqual(self.engine.selected_id, 1)
                self.assertFalse(self.engine.tracking_paused)
                self.assertTrue(self.engine.can_delete)

                self.frame(2.5, left=(last_seen.start, PinchPhase.HOLD))
                self.frame(2.6, left=((400, 300), PinchPhase.HOLD))
                self.assertEqual(self.engine.strings, {1: last_seen})
                self.frame(2.7, left=(None, PinchPhase.RELEASE))
                self.frame(2.8, left=(last_seen.start, PinchPhase.START))
                self.frame(2.9, left=((80, 90), PinchPhase.HOLD))
                self.assertGreater(self.engine.strings[1].start[1], last_seen.start[1])
                self.assertEqual(self.engine.strings[1].end, last_seen.end)

    def test_deletion_is_blocked_during_a_grab(self) -> None:
        self.create(self.start, self.end)
        self.frame(1, left=(self.end, PinchPhase.START))
        self.frame(1.1, left=((400, 400), PinchPhase.HOLD))
        self.engine.delete_selected()
        self.assertFalse(self.engine.can_delete)
        self.frame(1.2, left=((400, 400), PinchPhase.RELEASE))
        self.assertEqual(len(self.engine.strings), 1)
        self.engine.delete_selected()
        self.assertEqual(self.engine.strings, {})

    def test_grab_shrinks_and_passes_the_other_end_in_all_directions(self) -> None:
        self.create(self.start, self.end)
        self.frame(1, right=(self.end, PinchPhase.START))
        for offset, now in [((3, 4), 2), ((-3, 4), 3), ((-3, -4), 4), ((3, -4), 5)]:
            target = self.start[0] + offset[0], self.start[1] + offset[1]
            self.frame(now, right=(target, PinchPhase.HOLD))
            segment = self.engine.strings[1]
            self.assertEqual(segment.start, self.start)
            self.assertAlmostEqual(segment.end[0], target[0], places=4)
            self.assertAlmostEqual(segment.end[1], target[1], places=4)
            self.assertAlmostEqual(segment.length, 5, places=4)
        self.frame(5.1, right=(None, PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings[1], segment)

    def test_smoothing_reduces_jitter_and_follows_a_fast_sweep(self) -> None:
        self.create(self.start, self.end)
        self.frame(1, left=(self.start, PinchPhase.START))
        for index in range(1, 9):
            x = self.start[0] + 2 * (-1) ** index
            self.frame(1 + index / 30, left=((x, self.start[1]), PinchPhase.HOLD))
            self.assertLess(abs(self.engine.strings[1].start[0] - self.start[0]), 1)
        self.frame(1.3, left=((190, 40), PinchPhase.HOLD))
        x, y = self.engine.strings[1].start
        self.assertGreater(x, 188)
        self.assertLess(y, 42)

    def test_near_duplicate_draft_with_reversed_endpoints_is_discarded(self) -> None:
        self.create(self.start, self.end)
        self.frame(1, left=((420, 300), PinchPhase.START), right=((100, 300), PinchPhase.START))
        self.frame(1.2, left=((224, 193), PinchPhase.HOLD), right=((98, 101), PinchPhase.HOLD))
        self.frame(1.3, left=(None, PinchPhase.RELEASE), right=(None, PinchPhase.RELEASE))
        self.assertEqual(self.engine.strings, {1: Segment(self.start, self.end)})

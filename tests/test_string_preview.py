"""Run the webcam preview loop with synthetic frames and landmarks."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from airstrings import __main__ as preview
from airstrings.hand_tracking import TrackedHand
from test_gesture_recognition import FRAME_HEIGHT, FRAME_WIDTH, make_hand


def hands_with_gap(gap: float) -> list[TrackedHand]:
    left = make_hand("Left", gap=gap)
    right = make_hand("Right", gap=gap)
    return [left, shifted(right, 0.42)]


def shifted(hand: TrackedHand, dx: float, dy: float = 0) -> TrackedHand:
    return TrackedHand(hand.side, tuple((x + dx, y + dy, z) for x, y, z in hand.landmarks))


class StringPreviewTests(TestCase):
    def run_frames(self, hand_frames: list[list[TrackedHand]], keys: list[int]) -> list:
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        with (
            patch.object(preview, "open_webcam"),
            patch.object(preview, "HandTracker") as tracker,
            patch.object(preview, "read_frame", return_value=frame),
            patch.object(preview, "perf_counter", side_effect=[i / 20 for i in range(len(keys))]),
            patch.object(preview, "draw_string", wraps=preview.draw_string) as draw_string,
            patch.object(preview.cv2, "imshow") as imshow,
            patch.object(preview.cv2, "waitKey", side_effect=keys),
            patch.object(preview.cv2, "getWindowProperty", return_value=1),
        ):
            tracker.return_value.__enter__.return_value.track.side_effect = hand_frames
            preview.run_preview(0)

        self.assertEqual(imshow.call_count, len(keys))
        return draw_string.call_args_list

    def test_delete_requires_confirmation_and_escape_cancels_it(self) -> None:
        closed = hands_with_gap(0.10)
        opened = hands_with_gap(0.65)
        keys = [-1] * 7 + [ord("d"), ord("d"), 27, 13, ord("d"), 13, -1, 27]
        with patch.object(preview.cv2, "circle", wraps=preview.cv2.circle) as circle:
            calls = self.run_frames([closed] * 5 + [opened] * (len(keys) - 5), keys)

        self.assertEqual([call.kwargs for call in calls], [{"draft": True}] * 5 + [{"selected": True}] * 6)
        self.assertTrue(any(call.args[3] == preview.HOVER_COLOR for call in circle.call_args_list))
        segment = calls[-1].args[1]
        self.assertGreater(segment.start[0], segment.end[0])
        self.assertAlmostEqual(segment.length, 0.42 * (FRAME_WIDTH - 1))

    def test_clipped_hand_keeps_drag_and_release_frames_cannot_move_it(self) -> None:
        closed = hands_with_gap(0.10)
        opened = hands_with_gap(0.65)
        left = closed[0]
        moved = shifted(left, -0.12, 0.06)
        clipped = shifted(opened[0], 0.1)
        _, wrist_y, wrist_z = clipped.landmarks[0]
        clipped = TrackedHand("Left", ((-0.03, wrist_y, wrist_z), *clipped.landmarks[1:]))
        returned = shifted(left, 0.25)
        resumed = shifted(left, 0.21, -0.04)
        opening = shifted(opened[0], 0.1, -0.15)
        self.assertIsNone(preview.pinch_position(clipped, FRAME_WIDTH, FRAME_HEIGHT))

        hand_frames = (
            [closed] * 5 + [opened] * 3 + [[left]] * 3 + [[moved]] * 3 + [[clipped]] * 8
            + [[returned], [resumed]] + [[opening]] * 4
        )
        calls = self.run_frames(hand_frames, [-1] * (len(hand_frames) - 1) + [27])
        selected = [call.args[1] for call in calls if call.kwargs.get("selected")]
        first_selected = 7
        last_seen = selected[13 - first_selected]
        self.assertGreater(last_seen.start[0], selected[0].start[0] + 70)
        self.assertTrue(all(segment == last_seen for segment in selected[14 - first_selected:23 - first_selected]))
        after_recovery = selected[23 - first_selected]
        self.assertGreater(after_recovery.start[0], last_seen.start[0] + 24)
        self.assertLess(after_recovery.start[1], last_seen.start[1] - 18)
        self.assertTrue(all(segment == after_recovery for segment in selected[24 - first_selected:]))

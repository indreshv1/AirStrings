"""Exercise synthesized audio and stream lifecycle without an output device."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np
import sounddevice as sd

from airstrings import audio_test
from airstrings.audio_engine import (
    AudioEngine,
    BLOCK_SIZE,
    MAX_FREQUENCY,
    MAX_VOICES,
    MIN_FREQUENCY,
    frequency_from_length,
)

SAMPLE_RATE = 48_000


class LengthMappingTests(TestCase):
    def test_clamps_pitch_and_halves_it_when_length_doubles(self) -> None:
        self.assertAlmostEqual(frequency_from_length(0), MAX_FREQUENCY)
        self.assertAlmostEqual(frequency_from_length(40), 1318.510, places=3)
        self.assertAlmostEqual(frequency_from_length(640), 82.407, places=3)
        self.assertAlmostEqual(frequency_from_length(800), MIN_FREQUENCY)
        self.assertAlmostEqual(frequency_from_length(240), frequency_from_length(120) / 2)

    def test_rejects_invalid_lengths(self) -> None:
        for length in (-1, float("nan"), float("inf")):
            with self.subTest(length=length), self.assertRaises(ValueError):
                frequency_from_length(length)


class AudioEngineTests(TestCase):
    def setUp(self) -> None:
        self.open_stream = self.enterContext(patch.object(sd, "OutputStream"))
        self.stream = self.open_stream.return_value
        self.stream.samplerate = SAMPLE_RATE
        self.audio = self.make_engine()

    def make_engine(self) -> AudioEngine:
        generator = np.random.default_rng(42)
        with patch.object(np.random, "default_rng", return_value=generator):
            audio = AudioEngine(device=3)
        self.addCleanup(audio.close)
        return audio

    def render(self, frames: int) -> np.ndarray:
        callback = self.open_stream.call_args.kwargs["callback"]
        output = np.full((frames, 1), np.nan, dtype=np.float32)
        for start in range(0, frames, BLOCK_SIZE):
            block = output[start:start + BLOCK_SIZE]
            callback(block, len(block), None, None)
        self.assertTrue(np.isfinite(output).all())
        return output[:, 0]

    def test_start_is_idempotent_and_pluck_only_queues_audio(self) -> None:
        self.assertFalse(self.audio.pluck(440))
        self.assertTrue(self.audio.start())
        self.assertTrue(self.audio.start())
        self.open_stream.assert_called_once()
        self.stream.start.assert_called_once()
        self.assertEqual(self.open_stream.call_args.kwargs["device"], 3)
        np.testing.assert_array_equal(self.render(BLOCK_SIZE), 0)
        self.assertFalse(self.audio.pluck(440, volume=0))
        np.testing.assert_array_equal(self.render(BLOCK_SIZE), 0)

        self.assertTrue(self.audio.pluck(440))
        self.stream.write.assert_not_called()
        self.assertGreater(np.max(np.abs(self.render(BLOCK_SIZE))), 0.05)
        self.audio.close()
        self.audio.close()
        self.stream.close.assert_called_once()
        self.assertFalse(self.audio.running)
        self.assertTrue(self.audio.start())
        np.testing.assert_array_equal(self.render(BLOCK_SIZE), 0)

    def test_pitch_across_playable_range(self) -> None:
        frames = SAMPLE_RATE // 4
        for frequency in (MIN_FREQUENCY, 440, MAX_FREQUENCY):
            with self.subTest(frequency=frequency):
                audio = self.make_engine()
                try:
                    self.assertTrue(audio.start())
                    audio.pluck(frequency)
                    signal = self.render(frames + 1024)[1024:]
                finally:
                    audio.close()
                spectrum = np.abs(np.fft.rfft(signal * np.hanning(frames), n=2 * SAMPLE_RATE))
                peak_hz = np.argmax(spectrum) / 2
                self.assertAlmostEqual(peak_hz, frequency, delta=max(0.5, 0.0015 * frequency))

    def test_volume_and_decay_control_the_ringing_sound(self) -> None:
        def pluck(volume: float, decay: float) -> np.ndarray:
            audio = self.make_engine()
            try:
                self.assertTrue(audio.start())
                audio.pluck(330, volume=volume, decay=decay)
                return self.render(SAMPLE_RATE)
            finally:
                audio.close()

        soft = pluck(0.2, 0.8)
        loud = pluck(0.8, 0.8)
        short = pluck(0.8, 0.2)
        self.assertGreater(np.linalg.norm(loud[:2400]), 3 * np.linalg.norm(soft[:2400]))
        self.assertGreater(np.linalg.norm(loud[9600:19200]), 0.01)
        self.assertLess(np.linalg.norm(loud[9600:12000]), np.linalg.norm(loud[:2400]))
        self.assertEqual(loud[0], 0)
        np.testing.assert_array_equal(loud[round(0.8 * SAMPLE_RATE) - 1:], 0)
        np.testing.assert_array_equal(short[round(0.2 * SAMPLE_RATE) - 1:], 0)

    def test_separate_plucks_overlap_and_loud_chords_stay_below_full_scale(self) -> None:
        self.assertTrue(self.audio.start())
        self.audio.pluck(220)
        self.render(3 * BLOCK_SIZE)
        self.audio.pluck(330)
        frames = SAMPLE_RATE // 5
        signal = self.render(frames)
        spectrum = np.abs(np.fft.rfft(signal * np.hanning(frames)))
        for frequency in (220, 330):
            with self.subTest(frequency=frequency):
                bin_index = round(frequency * frames / SAMPLE_RATE)
                self.assertGreater(spectrum[bin_index], 10 * np.median(spectrum))
                self.assertGreater(spectrum[bin_index], 10)

        self.render(2 * SAMPLE_RATE)
        for _ in range(3 * MAX_VOICES):
            self.audio.pluck(440, volume=1, decay=0.1)
        chord = self.render(round(0.15 * SAMPLE_RATE))
        peak = np.max(np.abs(chord))
        self.assertGreater(peak, 0.85)
        self.assertLess(peak, 1.0)
        np.testing.assert_array_equal(chord[round(0.1 * SAMPLE_RATE):], 0)
        self.assertTrue(self.audio.pluck(440))
        self.assertGreater(np.max(np.abs(self.render(BLOCK_SIZE))), 0.05)

    def test_peak_limiter_preserves_the_shape_of_a_loud_chord(self) -> None:
        def render_chord(volume: float) -> np.ndarray:
            audio = self.make_engine()
            try:
                self.assertTrue(audio.start())
                for _ in range(MAX_VOICES):
                    audio.pluck(440, volume=volume)
                return self.render(12 * BLOCK_SIZE)
            finally:
                audio.close()

        reference = render_chord(0.1)
        loud = render_chord(1.0)
        self.assertLess(np.max(np.abs(loud)), 0.95)
        # After the onset, each loud block should resemble the quiet mix scaled
        # by its gain. Flattening waveform peaks would leave a much larger error.
        for start in range(2 * BLOCK_SIZE, len(loud), BLOCK_SIZE):
            clean_block = reference[start:start + BLOCK_SIZE]
            loud_block = loud[start:start + BLOCK_SIZE]
            gain = np.dot(clean_block, loud_block) / np.dot(clean_block, clean_block)
            error = np.linalg.norm(loud_block - gain * clean_block) / np.linalg.norm(loud_block)
            with self.subTest(start=start):
                self.assertLess(error, 0.03)

    def test_invalid_pluck_parameters_are_rejected(self) -> None:
        for frequency, volume, decay in (
            (0, 1, 1), (2000, 1, 1), (440, -1, 1), (440, 2, 1),
            (440, 1, float("inf")), (440, 1, 0), (float("nan"), 1, 1),
        ):
            with self.subTest(frequency=frequency, volume=volume, decay=decay), self.assertRaises(ValueError):
                self.audio.pluck(frequency, volume=volume, decay=decay)

    def test_unavailable_device_can_be_retried(self) -> None:
        self.open_stream.side_effect = sd.PortAudioError("No output device")
        self.assertFalse(self.audio.start())
        self.assertIn("No output device", self.audio.error)
        self.assertFalse(self.audio.pluck(440))
        self.open_stream.side_effect = None
        self.assertTrue(self.audio.start())
        self.assertIsNone(self.audio.error)

    def test_missing_sounddevice_is_graceful(self) -> None:
        with patch.dict(sys.modules, {"sounddevice": None}):
            self.assertFalse(self.audio.start())
        self.assertIn("sounddevice", self.audio.error)
        self.assertFalse(self.audio.pluck(440))

    def test_failed_stream_start_closes_partial_stream(self) -> None:
        self.stream.start.side_effect = sd.PortAudioError("Unable to start")
        self.assertFalse(self.audio.start())
        self.assertFalse(self.audio.running)
        self.assertIn("Unable to start", self.audio.error)
        self.stream.close.assert_called_once()

    def test_unexpected_stream_stop_disables_playback(self) -> None:
        self.assertTrue(self.audio.start())
        self.audio.pluck(440)
        self.open_stream.call_args.kwargs["finished_callback"]()
        self.assertFalse(self.audio.running)
        self.assertFalse(self.audio.pluck(440))
        self.assertIn("stopped", self.audio.error)
        self.assertTrue(self.audio.start())
        np.testing.assert_array_equal(self.render(BLOCK_SIZE), 0)


class KeyboardSoundTests(TestCase):
    def setUp(self) -> None:
        self.engine_class = self.enterContext(patch.object(audio_test, "AudioEngine"))
        self.engine = self.engine_class.return_value
        self.get_key = Mock()
        self.enterContext(patch.dict(sys.modules, {"msvcrt": SimpleNamespace(getwch=self.get_key)}))
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.enterContext(patch.object(sys.stdin, "isatty", return_value=True))

    def test_keys_play_notes_and_chord_with_requested_settings(self) -> None:
        self.get_key.side_effect = ("\xe0", "a", "K", " ", "\x1b")
        args = ["audio_test", "--device", "2", "--volume", "0.4", "--decay", "2"]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
            self.assertEqual(audio_test.main(), 0)

        self.engine_class.assert_called_once_with(device=2)
        self.assertEqual(self.engine.pluck.call_args_list, [
            call(audio_test.NOTES[key], volume=0.4, decay=2) for key in "kadg"
        ])
        self.engine.close.assert_called_once()

    def test_reports_unavailable_audio_and_exits_without_reading_keys(self) -> None:
        self.engine.start.return_value = False
        self.engine.error = "No output device"
        errors = StringIO()
        with patch.object(sys, "argv", ["audio_test"]), redirect_stderr(errors):
            self.assertEqual(audio_test.main(), 1)

        self.assertIn("No output device", errors.getvalue())
        self.get_key.assert_not_called()
        self.engine.close.assert_called_once()

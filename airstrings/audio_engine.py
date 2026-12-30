"""Real-time plucked strings with Karplus–Strong synthesis."""

from __future__ import annotations

from collections import deque
from math import expm1, isfinite
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sounddevice import OutputStream

MIN_LENGTH = 40
MAX_LENGTH = 640
MIN_FREQUENCY = 440 * 2 ** (-29 / 12)  # E2
MAX_FREQUENCY = MIN_FREQUENCY * MAX_LENGTH / MIN_LENGTH  # E6
MIN_DECAY = 0.05
MAX_DECAY = 5.0
DEFAULT_VOLUME = 0.77
DEFAULT_DECAY = 1.5
MAX_VOICES = 12
BLOCK_SIZE = 256
TARGET_LATENCY = 0.020
MIX_PEAK = 0.92


def frequency_from_length(length: float) -> float:
    """Map a virtual string's length in pixels to a playable frequency in Hz."""
    if not isfinite(length) or length < 0:
        raise ValueError("String length must be finite and non-negative.")
    clamped_length = min(max(length, MIN_LENGTH), MAX_LENGTH)
    return MIN_FREQUENCY * MAX_LENGTH / clamped_length


class _PluckedString:
    def __init__(
        self, frequency: float, volume: float, decay: float, sample_rate: float,
        random: np.random.Generator,
    ) -> None:
        # Averaging two samples adds half a sample to the loop delay.
        # Interpolation supplies the remaining fractional delay for tuning.
        delay = sample_rate / frequency - 0.5
        period = int(delay)
        self._fraction = np.float32(delay - period)
        self._feedback = np.float32(0.5 * 10 ** (-3 / (frequency * decay)))

        # Pluck a quarter of the way along the string and keep a little
        # filtered pick noise for definition at the start of the note.
        phase = np.arange(period, dtype=np.float32) / period
        excitation = np.minimum(phase / 0.25, (1 - phase) / 0.75)
        pick_noise = random.random(period, dtype=np.float32) - 0.5
        filtered_noise = 0.6 * pick_noise + 0.2 * (np.roll(pick_noise, 1) + np.roll(pick_noise, -1))
        excitation += 0.37 * filtered_noise
        excitation -= excitation.mean()
        excitation *= 0.52 * volume

        self._history = np.empty(period + 2, dtype=np.float32)
        self._history[:2] = excitation[-2:]
        self._history[2:] = excitation
        self._work = np.empty_like(excitation)
        self._period = period
        self._position = 0
        self._age = 0
        self._duration = round(decay * sample_rate)
        attack_phase = np.linspace(0, np.pi, round(0.003 * sample_rate), dtype=np.float32)
        self._attack = 0.5 * (1 - np.cos(attack_phase))
        self._release = np.linspace(1, 0, round(0.012 * sample_rate), dtype=np.float32)

    @property
    def finished(self) -> bool:
        return self._age == self._duration

    def _advance_period(self) -> None:
        # Blend adjacent delayed samples, then feed the smoothed wave back into
        # the delay line. Each tap refers to a sample from the previous period.
        older, middle, newer = self._history[:-2], self._history[1:-1], self._history[2:]
        np.subtract(older, newer, out=self._work)
        self._work *= self._fraction
        self._work += middle
        self._work += newer
        self._work *= self._feedback
        self._history[:2] = self._history[-2:]
        newer[:] = self._work
        self._position = 0

    def render(self, output: NDArray[np.float32]) -> int:
        """Fill up to one block of a voice and return the number of samples written."""
        remaining = self._duration - self._age
        count = min(len(output), remaining)
        written = 0
        while written < count:
            if self._position == self._period:
                self._advance_period()
            take = min(count - written, self._period - self._position)
            start = self._position + 2
            output[written:written + take] = self._history[start:start + take]
            self._position += take
            written += take

        attack_count = min(count, len(self._attack) - self._age)
        if attack_count > 0:
            output[:attack_count] *= self._attack[self._age:self._age + attack_count]
        release_offset = remaining - len(self._release)
        if release_offset < count:
            start = max(0, release_offset)
            output[start:count] *= self._release[start - release_offset:count - release_offset]
        self._age += count
        return count


class AudioEngine:
    """Play up to twelve plucks at once through one SoundDevice output stream.

    Call start, pluck and close from the same application thread. The audio
    callback owns the active voices and picks up queued plucks between blocks.
    """

    def __init__(self, *, device: int | None = None) -> None:
        self._device = device
        self._stream: OutputStream | None = None
        self._sample_rate = 0.0
        self._running = False
        self._pending: deque[_PluckedString] = deque(maxlen=MAX_VOICES)
        self._voices: list[_PluckedString] = []
        self._scratch = np.empty(BLOCK_SIZE, dtype=np.float32)
        self._gain_steps = np.arange(BLOCK_SIZE, dtype=np.float32)
        self._mix_gain = 1.0
        self._random = np.random.default_rng()
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> bool:
        """Open the output stream. If audio is unavailable, return False and set error."""
        if self._running:
            return True
        self.close()
        self.error = None
        try:
            import sounddevice as sd
        except (ImportError, OSError) as error:
            self.error = str(error)
            return False

        try:
            self._stream = sd.OutputStream(
                device=self._device, channels=1, dtype="float32", latency=TARGET_LATENCY,
                blocksize=BLOCK_SIZE, callback=self._callback, finished_callback=self._stream_finished,
            )
            self._sample_rate = self._stream.samplerate
            if self._sample_rate < 8_000:
                raise ValueError("Audio output needs a sample rate of at least 8 kHz.")
            self._running = True
            self._stream.start()
        except (sd.PortAudioError, OSError, ValueError) as error:
            self.close()
            self.error = str(error)
        return self._running

    def pluck(
        self, frequency: float, *, volume: float = DEFAULT_VOLUME, decay: float = DEFAULT_DECAY,
    ) -> bool:
        """Queue a pluck without waiting for playback. Volume is 0–1, decay is in seconds."""
        if not MIN_FREQUENCY <= frequency <= MAX_FREQUENCY:
            raise ValueError(f"Frequency must be between {MIN_FREQUENCY:.2f} and {MAX_FREQUENCY:.2f} Hz.")
        if not 0 <= volume <= 1:
            raise ValueError("Volume must be between 0 and 1.")
        if not MIN_DECAY <= decay <= MAX_DECAY:
            raise ValueError(f"Decay must be between {MIN_DECAY} and {MAX_DECAY:g} seconds.")
        if not self._running or volume == 0:
            return False
        self._pending.append(_PluckedString(frequency, volume, decay, self._sample_rate, self._random))
        return True

    def close(self) -> None:
        """Close the stream and discard all pending and active plucks."""
        self._running = False
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self._pending.clear()
        self._voices.clear()
        self._mix_gain = 1.0

    def _stream_finished(self) -> None:
        if self._running:
            self.error = "The audio output stream stopped."
            self._running = False

    def _callback(self, outdata: NDArray[np.float32], frames: int, _time: object, _status: object) -> None:
        for start in range(0, frames, BLOCK_SIZE):
            self._mix(outdata[start:start + BLOCK_SIZE, 0])

    def _mix(self, output: NDArray[np.float32]) -> None:
        output.fill(0)
        # Bounded work per block. Let ringing strings finish when all voices are busy.
        for _ in range(len(self._pending)):
            voice = self._pending.popleft()
            if len(self._voices) < MAX_VOICES:
                self._voices.append(voice)
        if not self._voices:
            self._mix_gain = 1.0
            return

        scratch = self._scratch[:len(output)]
        for index in reversed(range(len(self._voices))):
            voice = self._voices[index]
            count = voice.render(scratch)
            output[:count] += scratch[:count]
            if voice.finished:
                self._voices.pop(index)

        self._limit_mix(output)

    @staticmethod
    def _peak_gain(output: NDArray[np.float32]) -> float:
        peak = max(float(output.max()), -float(output.min()), MIX_PEAK)
        return MIX_PEAK / peak

    def _apply_gain_ramp(self, output: NDArray[np.float32], start_gain: float, end_gain: float) -> None:
        ramp = self._scratch[:len(output)]
        np.multiply(self._gain_steps[:len(output)], (end_gain - start_gain) / len(output), out=ramp)
        ramp += start_gain
        output *= ramp

    def _limit_mix(self, output: NDArray[np.float32]) -> None:
        gain_limit = self._peak_gain(output)
        if gain_limit == self._mix_gain == 1.0:
            return

        if gain_limit < self._mix_gain:
            # The callback already has the whole block. Ramp down briefly if
            # the start of the block has room, then hold a safe gain for the rest.
            attack = output[:round(0.0015 * self._sample_rate)]
            start_gain = min(self._mix_gain, self._peak_gain(attack))
            self._apply_gain_ramp(attack, start_gain, gain_limit)
            output[len(attack):] *= gain_limit
            self._mix_gain = gain_limit
        else:
            # Recover gradually so the mix gain stays steady across note cycles.
            recovery = -expm1(-len(output) / (0.080 * self._sample_rate))
            end_gain = min(gain_limit, self._mix_gain + (1 - self._mix_gain) * recovery)
            self._apply_gain_ramp(output, self._mix_gain, end_gain)
            self._mix_gain = end_gain

"""Play the AirStrings audio engine from a Windows terminal."""

import argparse
import sys

from .audio_engine import AudioEngine, DEFAULT_DECAY, DEFAULT_VOLUME, MAX_DECAY, MIN_DECAY

# C3 major scale, expressed as semitone offsets from A4.
SEMITONE_OFFSETS = (-21, -19, -17, -16, -14, -12, -10, -9)
NOTES = dict(zip("asdfghjk", (440 * 2 ** (step / 12) for step in SEMITONE_OFFSETS), strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="Play plucked strings with the keyboard in a Windows terminal.")
    parser.add_argument("--device", type=int, help="output device index (see python -m sounddevice)")
    parser.add_argument("--volume", type=float, default=DEFAULT_VOLUME, help="note volume from 0 to 1")
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY, help="ring time in seconds from 0.05 to 5")
    args = parser.parse_args()
    if not 0 <= args.volume <= 1:
        parser.error("--volume must be between 0 and 1")
    if not MIN_DECAY <= args.decay <= MAX_DECAY:
        parser.error(f"--decay must be between {MIN_DECAY} and {MAX_DECAY:g} seconds")
    if sys.platform != "win32" or not sys.stdin.isatty():
        print("AirStrings audio test requires an interactive Windows terminal.", file=sys.stderr)
        return 1

    from msvcrt import getwch

    audio = AudioEngine(device=args.device)
    try:
        if audio.start():
            print("A S D F G H J K play C3 through C4. Space plays a C chord. Q or Esc exits.")
            while audio.running:
                key = getwch().lower()
                if key in ("q", "\x1b"):
                    return 0
                if key in ("\x00", "\xe0"):
                    getwch()  # Discard the second code from a special key such as an arrow.
                elif key == " ":
                    for chord_key in "adg":
                        audio.pluck(NOTES[chord_key], volume=args.volume, decay=args.decay)
                elif key in NOTES:
                    audio.pluck(NOTES[key], volume=args.volume, decay=args.decay)
        print(f"AirStrings audio unavailable. {audio.error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        audio.close()


if __name__ == "__main__":
    raise SystemExit(main())

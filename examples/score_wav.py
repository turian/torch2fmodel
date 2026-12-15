"""Score two aligned 48 kHz PCM16 WAV files. Run with reference.wav estimate.wav."""
import argparse
from array import array
import sys
import wave

import torch
import torch2fmodel as twof


def read_pcm(path):
    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        if (wav.getframerate() != 48000 or channels not in (1, 2)
                or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE"):
            raise ValueError(f"{path}: expected 48 kHz mono or stereo PCM16")
        samples = array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
        if len(samples) != channels * wav.getnframes():
            raise ValueError(f"{path}: truncated audio")
    if sys.byteorder != "little":
        samples.byteswap()
    return torch.tensor(samples, dtype=torch.int16).reshape(-1, channels).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("estimate")
    args = parser.parse_args()
    reference, test = read_pcm(args.reference), read_pcm(args.estimate)
    count = len(twof.mcgill_read_plan(reference).retained)
    with torch.no_grad():
        result = twof.score(reference, test)
    if count == 0:
        print("Warning: no retained frames. The score cannot indicate quality.", file=sys.stderr)
    print(f"Retained frames {count}   Raw {result.raw.item():.6f}   Clipped {result.clipped.item():.3f}")


if __name__ == "__main__":
    main()

"""Print torch2fmodel's scores for generated WAV pairs, for verify2fmodel to judge.

The input directory holds cases.tsv and ID-ref.wav, ID-a.wav and ID-b.wav. For each clip we
print ID, clip, ADB, modulation difference, raw score, clipped score and the clipped score from
float32 inputs, as binary64 words. We hold no expected value, tolerance or verdict.
"""
from pathlib import Path
import struct
import sys
import wave

import torch

import torch2fmodel


def read(path):
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames = wav.getparams()[:4]
        if width != 2 or rate != 48_000:
            raise ValueError(f"{path}: expected 48 kHz PCM16")
        data = bytearray(wav.readframes(frames))
    return torch.frombuffer(data, dtype=torch.int16).reshape(-1, channels).T.double() / 32768


def main(folder):
    torch.set_num_threads(1)
    print(f"observer: torch {torch.__version__}", flush=True)
    for line in (folder / "cases.tsv").read_text().splitlines():
        case = line.split("\t")[0]
        reference = read(folder / f"{case}-ref.wav")
        for clip in ("a", "b"):
            degraded = read(folder / f"{case}-{clip}.wav")
            details = torch2fmodel.two_f_model_details(
                reference=reference, degraded=degraded, channel_dim=0)
            clipped = torch2fmodel.two_f_model(degraded, reference, channel_dim=0)
            single = torch2fmodel.two_f_model(degraded.float(), reference.float(), channel_dim=0)
            values = (details.adb_b, details.avg_mod_diff_1b, details.raw, clipped, single)
            words = [struct.pack(">d", value.item()).hex() for value in values]
            print(case, clip, *words, sep="\t", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

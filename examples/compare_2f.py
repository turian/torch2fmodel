"""Compare two aligned 48 kHz PCM16 WAVs under fixed historical and experimental rules."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch2fmodel as twof
from torch2fmodel.experimental import compare_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("degraded")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    # Reuse the same checked PCM16 reader, including under python -I.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from score_wav import read_pcm

    def load(path):
        return read_pcm(path).to(device=args.device, dtype=torch.float64) / 32768.

    def scalars(values):
        return {key: value.item() if torch.is_tensor(value) else value
                for key, value in values._asdict().items()}

    report = compare_profiles(reference=load(args.reference), degraded=load(args.degraded),
                              fs=48_000, channel_dim=0)
    if not report.historical.has_active_reference.item():
        print("No historical frames. Withhold the all-pairs historical mean.", file=sys.stderr)
    print("Experimental full-clip scores have no established quiet-band listening calibration.",
          file=sys.stderr)
    print(json.dumps({
        "torch2fmodel": twof.__version__, "fs": 48_000,
        "historical": {"profile": report.historical_profile, **scalars(report.historical)},
        "coverage": scalars(report.coverage),
        "full_clip": scalars(report.full_clip),
        "residual_mse": report.residual_mse.item(),
    }, allow_nan=False))


if __name__ == "__main__":
    main()

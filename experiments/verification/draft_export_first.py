"""Observe the eager score after draft_export was this process's first scoring call, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import struct
import sys
import warnings

import torch
from torch2fmodel import two_f_model


class _Score(torch.nn.Module):
    def forward(self, preds, target):
        return two_f_model(preds, target)


def _bits(value):
    return struct.pack(">d", float(value)).hex()


def _noise(samples, seed):
    return torch.rand(samples, generator=torch.Generator().manual_seed(seed)) - 0.5


def observe_recipe(raw):
    """Score once after draft_export. Call this before anything else scores in the process."""
    recipe = json.loads(raw)
    if recipe["schema"] != "draft-export-first-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference = 0.5 * _noise(recipe["samples"], recipe["reference_seed"])
    degraded = reference + 0.4 * _noise(recipe["samples"], recipe["noise_seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            torch.export.draft_export(_Score(), (degraded, reference))
        finally:
            logging.disable(logging.NOTSET)
    score = two_f_model(degraded, reference)
    # A real total that takes the score in place, as an evaluation loop would.
    total = torch.zeros((), dtype=torch.float64)
    total += score
    return {
        "schema": "draft-export-first-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": {"score_type": type(score).__name__, "score": _bits(score), "total": _bits(total)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(args.wheel)
    torch.set_num_threads(1)
    print(json.dumps(observe_recipe(sys.stdin.buffer.read()), allow_nan=False))


if __name__ == "__main__":
    main()

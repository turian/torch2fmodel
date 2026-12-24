"""Observe what torch.jit.trace of the score returns on inputs other than its example, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys
import warnings

import torch
from torch2fmodel import two_f_model, two_f_model_details

ENTRIES = {
    "two_f_model": two_f_model,
    "two_f_model_details": lambda preds, target: two_f_model_details(reference=target, degraded=preds).clipped,
}


def _bits(score):
    return struct.pack(">d", score.item()).hex()


def _noise(samples, seed):
    return torch.randn(samples, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _pairs(recipe):
    """Return each named (degraded, reference) pair. The names list the reference's activity."""
    samples = recipe["samples"]
    reference = 0.1 * _noise(samples, recipe["reference_seed"])
    degraded = 0.6 * reference + 0.01 * _noise(samples, recipe["noise_seed"])
    pairs = {}
    for name, (start, stop) in recipe["active"].items():
        kept = torch.zeros_like(reference)
        kept[start:stop] = reference[start:stop]
        pairs[name] = (degraded, kept)
    return pairs


def _traced(function, example, pairs):
    try:
        traced = torch.jit.trace(function, example, check_trace=False)
    except RuntimeError as error:
        return {"error": str(error)}
    return {"scores": {name: _bits(traced(*pair)) for name, pair in pairs.items()}}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "traced-scoring-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    pairs = _pairs(recipe)
    results = {}
    for entry, function in ENTRIES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = {name: _traced(function, pairs[name], pairs) for name in recipe["examples"]}
        # Eager scores come after tracing, so a refusal must leave eager scoring intact.
        results[entry] = {"eager": {name: _bits(function(*pair)) for name, pair in pairs.items()}, "traced": traced}
    return {
        "schema": "traced-scoring-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": results,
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

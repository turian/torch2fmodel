"""Observe the derivatives of the raw score by a huge AvgModDiff1B, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
from torch.func import jvp
from torch2fmodel.score import score_from_features


def _encode(x):
    kind = "finite" if x - x == 0 else "nan" if x != x else "+inf" if x > 0 else "-inf"
    return {"value": x if kind == "finite" else None, "bits": struct.pack(">d", x).hex(), "kind": kind}


def observe_recipe(raw_recipe):
    recipe = json.loads(raw_recipe)
    if recipe["schema"] != "huge-modulation-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    m = torch.tensor(recipe["modulation"], dtype=torch.float64, requires_grad=True)

    def score(modulation):
        return score_from_features(modulation, torch.zeros_like(modulation)).raw

    raw = score(m)
    first, = torch.autograd.grad(raw.sum(), m, create_graph=True)
    second, = torch.autograd.grad(first.sum(), m)
    _, forward = jvp(score, (m.detach(),), (torch.ones_like(m),))
    results = {"raw": raw, "first": first, "forward_first": forward, "second": second}
    return {
        "schema": "huge-modulation-observation-v1",
        "recipe_sha256": sha256(raw_recipe).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "derivatives": {name: [_encode(x) for x in value.tolist()] for name, value in results.items()},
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

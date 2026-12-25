"""Observe the Hessian of the weighted channel mean in all four derivative orders, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
from torch.func import jacfwd, jacrev
from torch2fmodel.reducers import avg_mod_diff_1b

ORDERS = {
    "forward_over_forward": (jacfwd, jacfwd),
    "forward_over_reverse": (jacfwd, jacrev),
    "reverse_over_forward": (jacrev, jacfwd),
    "reverse_over_reverse": (jacrev, jacrev),
}


def _encode(x):
    kind = "finite" if x - x == 0 else "nan" if x != x else "+inf" if x > 0 else "-inf"
    return {"value": x if kind == "finite" else None, "bits": struct.pack(">d", x).hex(), "kind": kind}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "nested-forward-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    point = torch.tensor([recipe["modulation"], recipe["weights"]], dtype=torch.float64)

    def mean(flat):
        modulation, weights = flat.reshape(point.shape)
        return avg_mod_diff_1b(modulation[None], weights[None], warmup_frames=recipe["warmup_frames"])

    return {
        "schema": "nested-forward-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "hessians": {
            name: [[_encode(x) for x in row] for row in outer(inner(mean))(point.flatten()).tolist()]
            for name, (outer, inner) in ORDERS.items()
        },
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

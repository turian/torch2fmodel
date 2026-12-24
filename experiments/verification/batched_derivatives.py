"""Observe second derivatives after a batched first backward, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
import torch2fmodel


def _encode(value):
    x = float(value.detach())
    return {"value": x, "bits": struct.pack(">d", x).hex(), "kind": "finite"}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "batched-derivatives-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference, degraded, direction, weight = (
        torch.tensor(recipe[key], dtype=torch.float64) / 32768
        for key in ("reference", "degraded", "direction", "weight")
    )
    cotangents = torch.tensor(recipe["cotangents"], dtype=torch.float64)

    def score(x):
        return torch2fmodel.two_f_model_details(reference=reference, degraded=x).raw

    def slope(x):
        """Project an ordinary first derivative."""
        x = x.clone().requires_grad_()
        gradient, = torch.autograd.grad(score(x), x)
        return (gradient * weight).sum()

    def second(batched):
        x = degraded.clone().requires_grad_()
        out = score(x)
        if batched:
            rows, = torch.autograd.grad(out, x, cotangents, is_grads_batched=True, create_graph=True)
        else:
            rows = torch.stack([torch.autograd.grad(out, x, v, create_graph=True)[0] for v in cotangents])
        first = (rows * weight).sum(-1)
        product, = torch.autograd.grad(first.sum(), x)
        return {"first": [_encode(v) for v in first], "second": _encode((product * direction).sum())}

    return {
        "schema": "batched-derivatives-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "slope": _encode(slope(degraded)),
        "nearby": [[_encode(slope(degraded - h * direction)), _encode(slope(degraded + h * direction))]
                   for h in recipe["steps"]],
        "unbatched": second(False),
        "batched": second(True),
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

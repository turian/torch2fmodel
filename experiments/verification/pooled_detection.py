"""Observe Hessians of detection, pooled and at tiny excitations, without verdicts."""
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
from torch2fmodel.detection import mcgill_detection, pool_detection

ORDERS = {
    "forward_over_forward": (jacfwd, jacfwd),
    "forward_over_reverse": (jacfwd, jacrev),
    "reverse_over_forward": (jacrev, jacfwd),
    "reverse_over_reverse": (jacrev, jacrev),
}


def _encode(x):
    kind = "finite" if x - x == 0 else "nan" if x != x else "+inf" if x > 0 else "-inf"
    return {"value": x if kind == "finite" else None, "bits": struct.pack(">d", x).hex(), "kind": kind}


def _observe(pc, point):
    return {
        "pc": _encode(pc(point).item()),
        "hessians": {
            name: [[_encode(x) for x in row] for row in outer(inner(pc))(point).tolist()]
            for name, (outer, inner) in ORDERS.items()
        },
    }


def _matrix(rows):
    return [[_encode(x.item()) for x in row] for row in rows]


def _observe_tiny(pair):
    """The Hessian of one band's probability by its two excitations, in every order."""
    def probability(reference, test):
        return mcgill_detection(reference.expand(1, 109), test.expand(1, 109)).probability[0, 0]

    x = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in pair]
    first = torch.autograd.grad(probability(*x), x, create_graph=True)
    hessians = {"two_grad_calls": _matrix([torch.autograd.grad(g, x, retain_graph=True) for g in first])}
    point = [v.detach() for v in x]
    for name, (outer, inner) in ORDERS.items():
        hessians[name] = _matrix(outer(inner(probability, argnums=(0, 1)), argnums=(0, 1))(*point))
    return hessians


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "pooled-detection-recipe-v2":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    bands = recipe["bands"]

    def row(fill, values):
        x = torch.full((1, 109), fill, dtype=torch.float64)
        x[0, bands] = values
        return x

    probability, excitation = recipe["probability"], recipe["excitation"]
    reference = torch.full((1, 109), excitation["reference"], dtype=torch.float64)
    steps = torch.zeros_like(reference)

    def pooled(values):
        return pool_detection(row(probability["other"], values), steps).pc

    def detected(values):
        return mcgill_detection(reference, row(excitation["reference"], values)).pc

    point = torch.tensor
    return {
        "schema": "pooled-detection-observation-v2",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "pooled": _observe(pooled, point(probability["bands"], dtype=torch.float64)),
        "detected": _observe(detected, point(excitation["bands"], dtype=torch.float64)),
        "tiny": [_observe_tiny(pair) for pair in recipe["tiny"]],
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

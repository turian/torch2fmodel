"""Observe Hessians of detection, pooled and at tiny excitations, without verdicts."""
from pathlib import Path
import sys

import torch
from torch.func import jacfwd, jacrev
from torch2fmodel.detection import mcgill_detection, pool_detection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import encode_f64 as _encode, load_recipe, receipt, run

ORDERS = {
    "forward_over_forward": (jacfwd, jacfwd),
    "forward_over_reverse": (jacfwd, jacrev),
    "reverse_over_forward": (jacrev, jacfwd),
    "reverse_over_reverse": (jacrev, jacrev),
}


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
    recipe = load_recipe(raw, "pooled-detection-recipe-v2")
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
        **receipt("pooled-detection-observation-v2", raw),
        "pooled": _observe(pooled, point(probability["bands"], dtype=torch.float64)),
        "detected": _observe(detected, point(excitation["bands"], dtype=torch.float64)),
        "tiny": [_observe_tiny(pair) for pair in recipe["tiny"]],
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

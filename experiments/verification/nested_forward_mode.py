"""Observe the Hessian of the weighted channel mean in all four derivative orders, without verdicts."""
from pathlib import Path
import sys

import torch
from torch.func import jacfwd, jacrev
from torch2fmodel.reducers import avg_mod_diff_1b

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import encode_f64 as _encode, load_recipe, receipt, run

ORDERS = {
    "forward_over_forward": (jacfwd, jacfwd),
    "forward_over_reverse": (jacfwd, jacrev),
    "reverse_over_forward": (jacrev, jacfwd),
    "reverse_over_reverse": (jacrev, jacrev),
}


def observe_recipe(raw):
    recipe = load_recipe(raw, "nested-forward-recipe-v1")
    point = torch.tensor([recipe["modulation"], recipe["weights"]], dtype=torch.float64)

    def mean(flat):
        modulation, weights = flat.reshape(point.shape)
        return avg_mod_diff_1b(modulation[None], weights[None], warmup_frames=recipe["warmup_frames"])

    return {
        **receipt("nested-forward-observation-v1", raw),
        "hessians": {
            name: [[_encode(x) for x in row] for row in outer(inner(mean))(point.flatten()).tolist()]
            for name, (outer, inner) in ORDERS.items()
        },
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

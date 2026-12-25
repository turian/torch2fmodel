"""Observe the derivatives of the raw score by a huge AvgModDiff1B, without verdicts."""
from pathlib import Path
import sys

import torch
from torch.func import jvp
from torch2fmodel.score import score_from_features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import encode_f64 as _encode, load_recipe, receipt, run


def observe_recipe(raw_recipe):
    recipe = load_recipe(raw_recipe, "huge-modulation-recipe-v1")
    m = torch.tensor(recipe["modulation"], dtype=torch.float64, requires_grad=True)

    def score(modulation):
        return score_from_features(modulation, torch.zeros_like(modulation)).raw

    raw = score(m)
    first, = torch.autograd.grad(raw.sum(), m, create_graph=True)
    second, = torch.autograd.grad(first.sum(), m)
    _, forward = jvp(score, (m.detach(),), (torch.ones_like(m),))
    results = {"raw": raw, "first": first, "forward_first": forward, "second": second}
    return {
        **receipt("huge-modulation-observation-v1", raw_recipe),
        "derivatives": {name: [_encode(x) for x in value.tolist()] for name, value in results.items()},
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

"""Observe compiled Jacobians that reach the score, without verdicts."""
from pathlib import Path
import sys

import torch
from torch.func import jacrev
import torch2fmodel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import encode_f64, load_recipe, receipt, run


def _encode(values):
    return [encode_f64(x) for x in values.detach().flatten().tolist()]


def _compiled(function):
    return torch.compile(function, backend="aot_eager")


def observe_recipe(raw):
    recipe = load_recipe(raw, "compiled-jacobian-recipe-v1")
    reference, degraded = (torch.tensor(recipe[key], dtype=torch.float64) / 32768
                           for key in ("reference", "degraded"))
    probe = torch.tensor(recipe["probe"], dtype=torch.float64)

    def score(x):
        return torch2fmodel.two_f_model(x, reference)

    def distance(x):
        # The arithmetic after the score is what exposes PyTorch's fault.
        return recipe["offset"] - score(x)

    def square(a):
        return a**2

    torch._dynamo.reset()
    unrelated = _compiled(jacrev(square))
    before = unrelated(probe)
    refusal = compiled = None
    try:
        compiled = _encode(_compiled(jacrev(distance))(degraded))
    except RuntimeError as error:
        refusal = str(error)
    after = unrelated(probe)
    torch._dynamo.reset()
    restored = _compiled(jacrev(square))(probe)

    eager = jacrev(distance)(degraded)
    # Two scores along the eager Jacobian, so that the verifier can form its own slope.
    step = recipe["step"] * eager / eager.norm()
    return {
        **receipt("compiled-jacobian-observation-v2", raw),
        "square_before": _encode(before),
        "compiled": compiled,
        "refusal": refusal,
        "eager": _encode(eager),
        "square_after": _encode(after),
        "square_restored": _encode(restored),
        "scores": _encode(torch.stack([score(degraded + step), score(degraded - step)])),
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

"""Observe second derivatives after a batched first backward, without verdicts."""
from pathlib import Path
import sys

import torch
import torch2fmodel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import encode_f64, load_recipe, receipt, run


def _encode(value):
    return encode_f64(value.detach())


def observe_recipe(raw):
    recipe = load_recipe(raw, "batched-derivatives-recipe-v1")
    reference, degraded, direction, weight = (
        torch.tensor(recipe[key], dtype=torch.float64) / 32768
        for key in ("reference", "degraded", "direction", "weight")
    )
    cotangents = torch.tensor(recipe["cotangents"], dtype=torch.float64)

    def observe(name):
        def score(x):
            return getattr(torch2fmodel.two_f_model_details(reference=reference, degraded=x), name)

        def slope(x):
            """Project an ordinary first derivative."""
            x = x.clone().requires_grad_()
            gradient, = torch.autograd.grad(score(x), x)
            return (gradient * weight).sum()

        def second(batched):
            """Project the second derivative after a batched or unbatched first backward."""
            x = degraded.clone().requires_grad_()
            out = score(x)
            if batched:
                rows, = torch.autograd.grad(out, x, cotangents, is_grads_batched=True, create_graph=True)
            else:
                rows = torch.stack([torch.autograd.grad(out, x, v, create_graph=True)[0] for v in cotangents])
            first = (rows * weight).sum(-1)
            product, = torch.autograd.grad(first.sum(), x)
            return {"first": [_encode(v) for v in first], "second": _encode((product * direction).sum())}

        def batched_hessian_vector():
            """Project the same second derivative, from a batched second backward and its cotangents."""
            x = degraded.clone().requires_grad_()
            first, = torch.autograd.grad(score(x), x, create_graph=True)
            vectors = torch.zeros(len(cotangents), len(x), dtype=torch.float64, requires_grad=True)
            rows, = torch.autograd.grad(first, x, vectors, is_grads_batched=True, create_graph=True)
            products, = torch.autograd.grad((rows * direction).sum(), vectors)
            return _encode(((products * weight).sum(-1) * cotangents).sum())

        return {
            "name": name,
            "slope": _encode(slope(degraded)),
            "nearby": [[_encode(slope(degraded - h * direction)), _encode(slope(degraded + h * direction))]
                       for h in recipe["steps"]],
            "unbatched": second(False),
            "batched": second(True),
            "batched_hessian_vector": batched_hessian_vector(),
        }

    return {
        **receipt("batched-derivatives-observation-v1", raw),
        "scores": [observe(name) for name in ("raw", "adb_b", "avg_mod_diff_1b")],
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

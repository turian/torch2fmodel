"""Observe second derivatives when PyTorch batches a derivative, without verdicts."""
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

        def forward_jacobian():
            """Differentiate twice after a batched forward-mode Jacobian, along direction and weight."""
            p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
            jacobian = torch.autograd.functional.jacobian(
                lambda q: score(degraded + q[0] * direction + q[1] * weight),
                p, vectorize=True, strategy="forward-mode",
            )
            result = {"first": _encode(jacobian[1]), "second": None, "error": None}
            try:
                product, = torch.autograd.grad(jacobian[1], p)
                result["second"] = _encode(product[0])
            except RuntimeError as exc:
                result["error"] = str(exc)
            return result

        return {
            "name": name,
            "slope": _encode(slope(degraded)),
            "nearby": [[_encode(slope(degraded - h * direction)), _encode(slope(degraded + h * direction))]
                       for h in recipe["steps"]],
            "unbatched": second(False),
            "batched": second(True),
            "batched_hessian_vector": batched_hessian_vector(),
            "forward_jacobian": forward_jacobian(),
        }

    return {
        "schema": "batched-derivatives-observation-v2",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "scores": [observe(name) for name in ("raw", "adb_b", "avg_mod_diff_1b")],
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

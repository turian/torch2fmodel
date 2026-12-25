"""Observe compiled Jacobians that reach the score, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
from torch.func import jacrev
import torch2fmodel


def _encode(values):
    return [{"value": x, "bits": struct.pack(">d", x).hex(), "kind": "finite"}
            for x in values.detach().flatten().tolist()]


def _compiled(function):
    return torch.compile(function, backend="aot_eager")


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "compiled-jacobian-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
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
        "schema": "compiled-jacobian-observation-v2",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "square_before": _encode(before),
        "compiled": compiled,
        "refusal": refusal,
        "eager": _encode(eager),
        "square_after": _encode(after),
        "square_restored": _encode(restored),
        "scores": _encode(torch.stack([score(degraded + step), score(degraded - step)])),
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

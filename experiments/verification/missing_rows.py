"""Observe derivatives of score_or_nan on a row without retained frames, without verdicts."""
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


def _rows(gradient, weight):
    """Count NaN and zero samples per row, and project each row that has no NaN."""
    return [{"nan": int(row.isnan().sum()), "zero": int((row == 0).sum()),
             "projection": None if row.isnan().any() else _encode((row * w).sum())}
            for row, w in zip(gradient, weight)]


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "missing-rows-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference, degraded, direction = (
        torch.tensor(recipe[key], dtype=torch.float64) / 32768
        for key in ("reference", "degraded", "direction")
    )

    def details(x):
        return torch2fmodel.two_f_model_details(reference=reference, degraded=x)

    def gradient(loss):
        x = degraded.clone().requires_grad_()
        grad, = torch.autograd.grad(loss(details(x)), x)
        return _rows(grad, direction)

    values = details(degraded).score_or_nan
    _, tangent = torch.func.jvp(lambda x: details(x).score_or_nan, (degraded,), (direction,))
    return {
        "schema": "missing-rows-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "active_frames": details(degraded).active_frames.tolist(),
        "nan_scores": values.isnan().tolist(),
        "clipped_covered": gradient(lambda d: d.clipped[0]),
        "read_covered": gradient(lambda d: d.score_or_nan[0]),
        "read_missing": gradient(lambda d: d.score_or_nan[1]),
        "read_sum": gradient(lambda d: d.score_or_nan.sum()),
        "read_nanmean": gradient(lambda d: d.score_or_nan.nanmean()),
        "tangent_covered": _encode(tangent[0]),
        "tangent_missing_is_nan": bool(tangent[1].isnan()),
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

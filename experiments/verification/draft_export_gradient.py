"""Observe the gradient of a torch.export.draft_export program beside the eager one, without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import struct
import sys
import warnings

import torch
from torch.func import jvp
from torch2fmodel import two_f_model_details


class _Raw(torch.nn.Module):
    def forward(self, preds, target):
        return two_f_model_details(reference=target, degraded=preds).raw


def _bits(value):
    return struct.pack(">d", float(value)).hex()


def _noise(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(samples, generator=generator, dtype=torch.float64) - 0.5


def _derivatives(score, preds, reference, direction):
    """The score, its gradient and the Hessian times the direction."""
    preds = preds.clone().requires_grad_()
    value = score(preds, reference)
    gradient, = torch.autograd.grad(value, preds, create_graph=True)
    hessian, = torch.autograd.grad((gradient * direction).sum(), preds)
    return value.detach(), gradient.detach(), hessian


def _observe(exported, preds, reference, direction, step):
    eager = _Raw()
    score, gradient, hessian = _derivatives(eager, preds, reference, direction)
    exported_score, exported_gradient, exported_hessian = _derivatives(exported, preds, reference, direction)
    forward = jvp(lambda x: exported(x, reference), (preds,), (direction,))[1]
    with torch.no_grad():
        adb = two_f_model_details(reference=reference, degraded=preds).adb_b
        above = eager(preds + step * direction, reference)
        below = eager(preds - step * direction, reference)
    values = {
        "adb_b": adb,
        "score": score,
        "exported_score": exported_score,
        "score_above": above,
        "score_below": below,
        "gradient_norm": gradient.norm(),
        "gradient_difference": (exported_gradient - gradient).norm(),
        "slope": (exported_gradient * direction).sum(),
        "forward_slope": forward,
        "hessian_norm": hessian.norm(),
        "hessian_difference": (exported_hessian - hessian).norm(),
    }
    return {name: _bits(value) for name, value in values.items()}


def observe_recipe(raw):
    """Differentiate the score and its exported program at each scaled degraded signal."""
    recipe = json.loads(raw)
    if recipe["schema"] != "draft-export-gradient-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference = 0.5 * _noise(recipe["samples"], recipe["reference_seed"])
    degraded = reference + 0.4 * _noise(recipe["samples"], recipe["noise_seed"])
    direction = _noise(recipe["samples"], recipe["direction_seed"])
    # Score eagerly first: 0.9.6 builds fake constant tables when draft_export scores first.
    two_f_model_details(reference=reference, degraded=degraded)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            exported = torch.export.draft_export(_Raw(), (degraded, reference)).module()
        finally:
            logging.disable(logging.NOTSET)
    return {
        "schema": "draft-export-gradient-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        # The program was exported with the unscaled signal.
        "results": {name: _observe(exported, scale * degraded, reference, direction, recipe["step"])
                    for name, scale in recipe["scales"].items()},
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

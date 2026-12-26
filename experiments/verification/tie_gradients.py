"""Observe gradients of tied signals when each power value moves by a few rounding units, without verdicts."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import struct
import sys
from unittest.mock import patch

import torch
from torch2fmodel import batch, detection, modulation, temporal


def _bits(value):
    return struct.pack(">d", float(value)).hex()


def _signal(spec, samples):
    time = torch.arange(samples, dtype=torch.float64) / 48000
    wave = sum(a * torch.sin(2 * math.pi * f * time) for f, a in spec["partials"])
    reference = (wave * 32768).round().to(torch.int16).expand(1, spec["channels"], -1).clone()
    estimate = reference.double()
    estimate[..., :spec["changed"]] *= spec["gain"]
    return reference, estimate


def _observe(reference, estimate, seed, units):
    """Return the score, its gradient, each compared difference over its rule's scale, and each level difference's sign."""
    power, tied_abs, tied_maximum = (getattr(module, name, None) for module, name in (
        (batch, "_frame_power"), (temporal, "_tied_abs"), (temporal, "_tied_maximum")))
    detect, calls, ratios, signs = batch._detection, [0], [], []

    def rounded(frame, window):
        calls[0] += 1
        value = power(frame, window)
        if seed is None:
            return value
        generator = torch.Generator().manual_seed(1000 * seed + calls[0])
        moves = torch.randint(-units, units + 1, value.shape, generator=generator).double()
        return value * (1 + moves * 2.0**-52)

    def keep(difference, scale):
        ratios.append(torch.where(scale > 0, difference / scale, 0.0).detach().flatten())

    def absolute(difference, scale):
        keep(difference, scale)
        return tied_abs(difference, scale)

    def maximum(a, b, scale=None):
        keep(a - b, torch.maximum(a, b) if scale is None else scale)
        return tied_maximum(a, b, scale)

    def detected(*args, **kwargs):
        result = detect(*args, **kwargs)
        signs.append(result.signed_db.detach().sign().flatten())
        return result

    estimate = estimate.clone().requires_grad_()
    with ExitStack() as stack:
        stack.enter_context(patch.object(batch, "_frame_power", rounded))
        stack.enter_context(patch.object(batch, "_detection", detected))
        if tied_abs is not None:
            # Each module holds its own name for the rule. The CPU path does not use batch's.
            for module in (batch, modulation):
                stack.enter_context(patch.object(module, "_tied_abs", absolute))
            for module in (batch, temporal, detection):
                stack.enter_context(patch.object(module, "_tied_maximum", maximum))
        score = batch.score_batch(reference, estimate).raw
    gradient, = torch.autograd.grad(score.sum(), estimate)
    return score.item(), gradient.flatten(), ratios, torch.cat(signs)


def _slopes(reference, estimate, gradient, recipe):
    """Compare the gradient with the change in score after finite steps."""
    rows, step = [], recipe["step"]
    for seed in range(recipe["directions"]):
        generator = torch.Generator().manual_seed(seed)
        direction = 2 * torch.rand(gradient.numel(), generator=generator, dtype=torch.float64) - 1
        with torch.no_grad():
            above, below = (batch.score_batch(reference, estimate + sign * step * direction.view_as(estimate)).raw.item()
                            for sign in (1, -1))
        rows.append({"above": _bits(above), "below": _bits(below), "autograd": _bits(gradient @ direction)})
    return rows


def _case(spec, recipe):
    reference, estimate = _signal(spec, recipe["samples"])
    score, gradient, ratios, signs = _observe(reference, estimate, None, 0)
    runs = [{"score": _bits(score), "gradient": struct.pack(f"<{gradient.numel()}d", *gradient.tolist()).hex(),
             "level_signs_changed": 0}]
    shift = 0.0 if ratios else None
    for seed in recipe["seeds"]:
        moved_score, moved, moved_ratios, moved_signs = _observe(reference, estimate, seed, recipe["units"])
        runs.append({"score": _bits(moved_score),
                     "gradient": struct.pack(f"<{moved.numel()}d", *moved.tolist()).hex(),
                     "level_signs_changed": (signs != moved_signs).sum().item()})
        for before, after in zip(ratios, moved_ratios, strict=True):
            shift = max(shift, (before - after).abs().max().item())
    return {"name": spec["name"], "runs": runs, "comparisons": len(ratios), "level_signs": signs.numel(),
            "largest_shift": None if shift is None else _bits(shift),
            "slopes": _slopes(reference, estimate, gradient, recipe)}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "tie-gradient-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    return {
        "schema": "tie-gradient-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": [_case(spec, recipe) for spec in recipe["cases"]],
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

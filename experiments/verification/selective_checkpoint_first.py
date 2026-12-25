"""Observe gradients when a selective checkpoint wraps this process's first scoring call, without verdicts."""
import argparse
from functools import partial
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
from torch2fmodel import two_f_model


def _bits(value):
    return struct.pack(">d", float(value)).hex()


def _noise(samples, seed):
    return torch.rand(samples, generator=torch.Generator().manual_seed(seed)) - 0.5


def _gradient(degraded, reference, saved_op):
    """The score and its gradient. With saved_op, checkpoint the call and save only that operation."""
    preds = degraded.clone().requires_grad_()
    saved = []
    if saved_op is None:
        score = two_f_model(preds, reference)
    else:
        def policy(context, op, *args, **kwargs):
            if str(op) != saved_op:
                return CheckpointPolicy.PREFER_RECOMPUTE
            saved.append(op)
            return CheckpointPolicy.MUST_SAVE

        score = checkpoint(two_f_model, preds, reference, use_reentrant=False,
                           context_fn=partial(create_selective_checkpoint_contexts, policy))
    score.backward()
    gradient = preds.grad
    return {
        "score": _bits(score.detach()),
        "saved": len(saved),
        "nonzero": int(gradient.count_nonzero()),
        "l1": _bits(gradient.double().abs().sum()),
        "sha256": sha256(struct.pack(f"<{gradient.numel()}f", *gradient.tolist())).hexdigest(),
    }


def observe_recipe(raw):
    """Take three gradients. Call this before anything else scores in the process."""
    recipe = json.loads(raw)
    if recipe["schema"] != "selective-checkpoint-first-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    reference = 0.5 * _noise(recipe["samples"], recipe["reference_seed"])
    degraded = reference + 0.4 * _noise(recipe["samples"], recipe["noise_seed"])
    # The order matters: the first call is the one that builds any cached tables.
    results = {
        "first": _gradient(degraded, reference, recipe["saved_op"]),
        "second": _gradient(degraded, reference, recipe["saved_op"]),
        "plain": _gradient(degraded, reference, None),
    }
    return {
        "schema": "selective-checkpoint-first-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": results,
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

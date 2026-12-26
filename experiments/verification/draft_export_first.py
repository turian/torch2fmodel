"""Observe the eager score after draft_export was this process's first scoring call, without verdicts."""
import logging
from pathlib import Path
import sys
import warnings

import torch
from torch2fmodel import two_f_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import f64_bits as _bits, load_recipe, receipt, run


class _Score(torch.nn.Module):
    def forward(self, preds, target):
        return two_f_model(preds, target)


def _noise(samples, seed):
    return torch.rand(samples, generator=torch.Generator().manual_seed(seed)) - 0.5


def _pair(recipe, samples):
    reference = 0.5 * _noise(samples, recipe["reference_seed"])
    return reference + 0.4 * _noise(samples, recipe["noise_seed"]), reference


def observe_recipe(raw):
    """Export with a short clip, then score another eagerly. Call this before anything else scores in the process."""
    recipe = load_recipe(raw, "draft-export-first-recipe-v2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            torch.export.draft_export(_Score(), _pair(recipe, recipe["export_samples"]))
        finally:
            logging.disable(logging.NOTSET)
    # The exported program takes no other length. We call the scorer itself.
    score = two_f_model(*_pair(recipe, recipe["samples"]))
    # A real total that takes the score in place, as an evaluation loop would.
    total = torch.zeros((), dtype=torch.float64)
    total += score
    return {
        **receipt("draft-export-first-observation-v2", raw),
        "results": {"score_type": type(score).__name__, "score": _bits(score), "total": _bits(total)},
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

"""Observe what torch.jit.trace of the score returns on inputs other than its example, without verdicts."""
from pathlib import Path
import sys
import warnings

import torch
from torch2fmodel import two_f_model, two_f_model_details

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import f64_bits, load_recipe, receipt, run

ENTRIES = {
    "two_f_model": two_f_model,
    "two_f_model_details": lambda preds, target: two_f_model_details(reference=target, degraded=preds).clipped,
}


def _noise(samples, seed):
    return torch.randn(samples, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _pairs(recipe):
    """Return each named (degraded, reference) pair. The names list the reference's activity."""
    samples = recipe["samples"]
    reference = 0.1 * _noise(samples, recipe["reference_seed"])
    degraded = 0.6 * reference + 0.01 * _noise(samples, recipe["noise_seed"])
    pairs = {}
    for name, (start, stop) in recipe["active"].items():
        kept = torch.zeros_like(reference)
        kept[start:stop] = reference[start:stop]
        pairs[name] = (degraded, kept)
    return pairs


def _traced(function, example, pairs):
    # PyTorch 2.16 removed the public name. The tracer itself is still there.
    trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    try:
        traced = trace(function, example, check_trace=False)
    except RuntimeError as error:
        return {"error": str(error)}
    return {"scores": {name: f64_bits(traced(*pair).item()) for name, pair in pairs.items()}}


def observe_recipe(raw):
    recipe = load_recipe(raw, "traced-scoring-recipe-v1")
    pairs = _pairs(recipe)
    results = {}
    for entry, function in ENTRIES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            traced = {name: _traced(function, pairs[name], pairs) for name in recipe["examples"]}
        # Eager scores come after tracing, so a refusal must leave eager scoring intact.
        results[entry] = {"eager": {name: f64_bits(function(*pair).item()) for name, pair in pairs.items()}, "traced": traced}
    return {
        **receipt("traced-scoring-observation-v1", raw),
        "results": results,
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

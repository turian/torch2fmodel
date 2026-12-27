"""Observe torch2fmodel in unusual surroundings beside the same ordinary calls, without verdicts."""
import copy
from hashlib import sha256
from pathlib import Path
import resource
import sys

import torch
import torchmetrics
from torch.utils.checkpoint import checkpoint

from torch2fmodel import TwoFModel, two_f_model, two_f_model_details

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import f64_bits, load_recipe, receipt, run

FUNC = torch.func


def _raw(degraded, reference):
    return two_f_model_details(reference=reference, degraded=degraded).raw


def _digest(value):
    return sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def _bits(values):
    return [f64_bits(value) for value in values.detach().flatten()]


def _attempt(action):
    """Return (value, None), or (None, exception type name)."""
    try:
        return action(), None
    except Exception as exc:
        return None, type(exc).__name__


def _pairs(recipe, samples):
    """Noise references that end at different samples, and estimates with other noise."""
    generator = torch.Generator().manual_seed(recipe["seed"])
    shape = (len(recipe["ends"]), samples)
    reference = 0.2 * torch.randn(shape, generator=generator, dtype=torch.float64)
    for row, end in zip(reference, recipe["ends"]):
        row[end:] = 0
    noise = torch.randn(shape, generator=generator, dtype=torch.float64)
    return 0.8 * reference + 0.02 * noise, reference


def _gradient(degraded, reference, cotangent):
    x = degraded.clone().requires_grad_()
    _raw(x, reference).backward(cotangent)
    return x.grad


# Each entry transforms a function of an unrelated scalar and returns the function's value or
# its derivative by that scalar. For y -> y * constant, both equal the constant at y = 1.
TRANSFORMS = {
    "grad": lambda f, y: FUNC.grad(lambda v: f(v).sum())(y),
    "vjp": lambda f, y: FUNC.vjp(lambda v: f(v).sum(), y)[1](y)[0],
    "jvp": lambda f, y: FUNC.jvp(f, (y,), (y,))[1].sum(),
    "jacrev": lambda f, y: FUNC.jacrev(f)(y).sum(),
    "jacfwd": lambda f, y: FUNC.jacfwd(f)(y).sum(),
    "vmap": lambda f, y: FUNC.vmap(f)(y[None]).sum(),
    "functionalize": lambda f, y: FUNC.functionalize(f)(y).sum(),
}


def observe_transforms(recipe, degraded, reference):
    """Score plain waveforms while PyTorch transforms a function of something else."""
    one = torch.ones((), dtype=torch.float64)

    def ordinary():
        x = degraded.clone().requires_grad_()
        total = _raw(x, reference).sum()
        return {"score": f64_bits(total), "gradient": _digest(torch.autograd.grad(total, x)[0])}

    def inside(name):
        x = degraded.clone().requires_grad_()
        total = TRANSFORMS[name](lambda y: y * _raw(x, reference).sum(), one)
        return {"score": f64_bits(total), "gradient": _digest(torch.autograd.grad(total, x)[0])}

    # Functionalize goes first, so that it meets empty tables in a fresh process.
    rows = []
    for name in recipe["transforms"]:
        seen = error = message = None
        try:
            seen = inside(name)
        except Exception as exc:
            error, message = type(exc).__name__, str(exc)[:500]
        rows.append({"transform": name, "error": error, "message": message, "seen": seen, "after": ordinary()})
    return rows


SCORERS = {
    "two_f_model": lambda p, t: (two_f_model(p, t),),
    "two_f_model_details": lambda p, t: tuple(two_f_model_details(reference=t, degraded=p)),
}


def _outcome(action):
    """Return the action's value beside its error's type name and message. One side is None."""
    try:
        return {"seen": action(), "error": None, "message": None}
    except Exception as exc:
        return {"seen": None, "error": type(exc).__name__, "message": str(exc)[:500]}


def observe_functionalized(recipe, name, clip, degraded, reference):
    """Score plain waveforms, noise or silent, while PyTorch functionalizes something else."""
    if clip == "silent":
        degraded = reference = torch.zeros(1, recipe["silent_samples"], dtype=torch.float64)

    def scored(surround):
        x = degraded.clone().requires_grad_()
        # Times one, so that no wrapper leaves the transform.
        fields = surround(lambda y: tuple(y * field.double() for field in SCORERS[name](x, reference)))(
            torch.ones((), dtype=torch.float64))
        # The clipped score, which follows the raw one in the details.
        total = fields[len(fields) > 1].sum()
        return {"score": f64_bits(total), "gradient": _digest(torch.autograd.grad(total, x)[0]),
                "fields": [_digest(field) for field in fields]}

    return {"scorer": name, "clip": clip, **_outcome(lambda: scored(FUNC.functionalize)),
            "ordinary": scored(lambda f: f)}


def observe_wrapped(name, wrapped, degraded, reference):
    """Pass waveforms through functionalize, which wraps them."""
    def total(p, t):
        return SCORERS[name](p, t)[0].sum()

    calls = {
        "both": lambda: FUNC.functionalize(total)(degraded, reference),
        "estimate": lambda: FUNC.functionalize(lambda p: total(p, reference))(degraded),
        "reference": lambda: FUNC.functionalize(lambda t: total(degraded, t))(reference),
        "grad": lambda: FUNC.grad(FUNC.functionalize(lambda p: total(p, reference)))(degraded).abs().max(),
    }
    return {"scorer": name, "wrapped": wrapped, **_outcome(lambda: f64_bits(calls[wrapped]()))}


def observe_backward(degraded, reference):
    """Call backward inside functionalize on a score from outside it."""
    x = degraded.clone().requires_grad_()
    total = _raw(x, reference).sum()

    def backward(y):
        return torch.autograd.grad(total, x, y, retain_graph=True)[0]

    one = torch.ones((), dtype=torch.float64)
    return {**_outcome(lambda: _digest(FUNC.functionalize(backward)(one))), "ordinary": _digest(backward(one))}


def observe_state(recipe, transform, operation):
    """Use a metric that holds one silent pair inside a transform, then read it outside."""
    clip = torch.zeros(recipe["silent_samples"], dtype=torch.float64)

    def filled():
        metric = TwoFModel()
        metric.persistent(True)
        metric.update(clip, clip)
        return metric

    metric, other, donor = filled(), filled(), filled()
    donor.update(clip, clip)
    checkpoint = donor.state_dict()
    held = [metric]

    def restored(state):
        fresh = TwoFModel()
        fresh.persistent(True)
        fresh.load_state_dict(state)
        return fresh

    operations = {
        "construct": lambda: held.__setitem__(0, TwoFModel()),
        "update": lambda: metric.update(clip, clip),
        "forward": lambda: metric(clip, clip),
        "compute": lambda: metric.compute(),
        "reset": lambda: metric.reset(),
        "merge_state": lambda: metric.merge_state(other),
        "load_state_dict": lambda: metric.load_state_dict(checkpoint),
        "deepcopy": lambda: held.__setitem__(0, copy.deepcopy(metric)),
        "state_dict": lambda: held.__setitem__(0, metric.state_dict()),
    }
    errors = []

    def body(value):
        errors.append(_attempt(operations[operation])[1])
        return value * 2

    getattr(FUNC, transform)(body)(torch.ones((), dtype=torch.float64))
    error = errors[0]
    if operation == "state_dict" and error is None:
        fresh, error = _attempt(lambda: restored(held[0]))
        held[0] = fresh if error is None else metric
    seen = held[0]
    if operation in ("construct", "reset"):
        _, later = _attempt(lambda: seen.update(clip, clip))
        error = error or later
    wrapped = torch._C._functorch.is_functorch_wrapped_tensor
    states = [seen.sum_score, seen.total, *seen._defaults.values(), seen._computed]
    mean, mean_error = _attempt(lambda: f64_bits(seen.compute()))
    return {
        "transform": transform, "operation": operation, "error": error or mean_error,
        "wrapped": any(wrapped(state) for state in states if isinstance(state, torch.Tensor)),
        "total": _attempt(lambda: int(seen.total))[0], "mean": mean,
    }


def observe_cotangents(recipe, degraded, reference):
    """Send an extreme cotangent into one lane and report every lane's gradient."""
    rows = []
    for value in recipe["cotangents"]:
        for lane in range(len(degraded)):
            cotangent = torch.ones(len(degraded), dtype=torch.float64)
            cotangent[lane] = float(value)
            gradient = _gradient(degraded, reference, cotangent)
            rows.append({"cotangent": value, "lane": lane, "lanes": [_digest(row) for row in gradient],
                         "nonzero": [int(row.count_nonzero()) for row in gradient]})
    return rows


def observe_recorded(transform, checkpointed, degraded, reference):
    """Differentiate a recorded backward pass by a common factor of its cotangent, in forward mode."""
    ones = torch.ones(len(degraded), dtype=torch.float64)
    gradient = _gradient(degraded, reference, ones)
    x = degraded.clone().requires_grad_()
    raw = checkpoint(_raw, x, reference, use_reentrant=False) if checkpointed else _raw(x, reference)

    def backward(factor):
        return torch.autograd.grad(raw, x, factor * ones, create_graph=True)[0]

    one = torch.ones((), dtype=torch.float64)
    calls = {"jvp": lambda: FUNC.jvp(backward, (one,), (one,))[1], "jacfwd": lambda: FUNC.jacfwd(backward)(one)}
    seen, error = _attempt(calls[transform])
    return {"transform": transform, "checkpoint": checkpointed, "error": error,
            "peaks": _bits(gradient.abs().amax(-1)),
            "difference": None if seen is None else f64_bits((seen - gradient).abs().max())}


def observe_shared(degraded, reference):
    """Score every estimate against one reference, repeated without a copy."""
    one = reference[:1]
    before = [_digest(degraded), _digest(one)]
    return {
        "alone": [_bits(_raw(row[None], one))[0] for row in degraded],
        "together": _bits(_raw(degraded, one.expand(len(degraded), -1))),
        "reversed": _bits(_raw(degraded.flip(0), one.expand(len(degraded), -1))),
        "before": before, "after": [_digest(degraded), _digest(one)],
    }


def observe_small(recipe):
    """Turn a noise reference down slightly. Report the slope along it and scores on both sides."""
    generator = torch.Generator().manual_seed(recipe["seed"])
    reference = 0.1 * torch.randn(1, recipe["small_samples"], generator=generator, dtype=torch.float64)
    direction = reference / reference.norm()
    rows = []
    for decibels in recipe["decibels"]:
        degraded = reference * 10 ** (-decibels / 20)
        step = recipe["step"] * degraded.norm().item()
        gradient = _gradient(degraded, reference, torch.ones(1, dtype=torch.float64))
        rows.append({
            "decibels": decibels, "step": f64_bits(step), "slope": f64_bits((gradient * direction).sum()),
            "above": f64_bits(_raw(degraded + step * direction, reference)),
            "below": f64_bits(_raw(degraded - step * direction, reference)),
        })
    return rows


def observe_dtype(recipe, name, degraded, reference):
    """Build a metric under a default dtype, restore the usual one, then add one pair repeatedly."""
    saved = torch.get_default_dtype()
    torch.set_default_dtype(getattr(torch, name))
    try:
        metric = TwoFModel()
    finally:
        torch.set_default_dtype(saved)
    for _ in range(recipe["updates"]):
        metric.update(degraded[:1], reference[:1])
    return {"dtype": name, "sum_dtype": str(metric.sum_score.dtype), "total": int(metric.total),
            "mean": f64_bits(metric.compute()), "score": _bits(two_f_model(degraded[:1], reference[:1]))[0]}


def observe_refused(recipe, name):
    """Pass one stored sample, viewed as a huge batch, to a call that is wrong. Report memory growth."""
    def view(dtype=torch.float32, rows=recipe["huge_rows"]):
        return torch.zeros(1, 1, dtype=dtype).expand(rows, recipe["huge_samples"])

    calls = {
        "complex": lambda: two_f_model(view(torch.complex64), view(torch.complex64)),
        "integer": lambda: two_f_model(view(torch.int16), view(torch.int16)),
        "sample rate": lambda: two_f_model(view(), view(), 44100),
        "shape": lambda: two_f_model(view(), view(rows=1)),
        "chunk": lambda: two_f_model(view(), view(), chunk_frames=0),
        "channel": lambda: two_f_model(view(), view(), channel_dim=0),
    }
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    _, error = _attempt(calls[name])
    return {"name": name, "error": error,
            "growth": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before}


def observe(recipe):
    # The refusals go first, before scoring raises the peak that they are measured from.
    refused = [observe_refused(recipe, name) for name in recipe["refused"]]
    degraded, reference = _pairs(recipe, recipe["samples"])
    return {
        "refused": refused,
        "transforms": observe_transforms(recipe, degraded, reference),
        "functionalized": [observe_functionalized(recipe, *row, degraded, reference)
                           for row in recipe["functionalized"]],
        "wrapped": [observe_wrapped(*row, degraded, reference) for row in recipe["wrapped"]],
        "backward": observe_backward(degraded, reference),
        "state": [observe_state(recipe, *row) for row in recipe["state"]],
        "cotangents": observe_cotangents(recipe, degraded, reference),
        "recorded": [observe_recorded(*row, degraded, reference) for row in recipe["recorded"]],
        "shared": observe_shared(degraded, reference),
        "small": observe_small(recipe),
        "dtypes": [observe_dtype(recipe, name, degraded, reference) for name in recipe["dtypes"]],
    }


def observe_recipe(raw):
    recipe = load_recipe(raw, "scoring-context-recipe-v2")
    return {**receipt("scoring-context-observation-v3", raw, torchmetrics=torchmetrics.__version__),
            "observed": observe(recipe)}


if __name__ == "__main__":
    run(observe_recipe, __doc__)

"""Observe TwoFModel merging a subclass and running inside torch.func, without verdicts."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import pickle
import platform
import sys
from pathlib import Path

import torch
import torchmetrics

from torch2fmodel import TwoFModel


def _attempt(action):
    """Return (value, None), or (None, exception type name)."""
    try:
        return action(), None
    except Exception as exc:
        return None, type(exc).__name__


class _WithWorst(TwoFModel):
    def __init__(self):
        super().__init__()
        self.add_state("worst", default=torch.tensor(100.0, dtype=torch.float64),
                       dist_reduce_fx="min")


def observe_merge(recipe, incoming_total_dtype):
    receiver, source = _WithWorst(), _WithWorst()
    for metric, key in ((receiver, "receiver"), (source, "source")):
        metric.sum_score.fill_(recipe[key]["sum"])
        metric.total.fill_(recipe[key]["total"])
        metric.worst.fill_(recipe[key]["worst"])
    source.total = source.total.to(getattr(torch, incoming_total_dtype))
    _, error = _attempt(lambda: receiver.merge_state(source))
    return {
        "error": error,
        "sum": receiver.sum_score.item(),
        "total": receiver.total.item(),
        "worst": receiver.worst.item(),
    }


def observe_transform(recipe, transform, operation):
    clip = torch.zeros(recipe["samples"], dtype=torch.float64)
    source = TwoFModel()
    source.update(clip, clip)
    metric = TwoFModel()
    metric.persistent(True)
    metric.update(clip, clip)
    donor = TwoFModel()
    donor.persistent(True)
    donor.update(clip, clip)
    donor.update(clip, clip)
    checkpoint = donor.state_dict()
    # A parent module loads through the metric's hook, not its load_state_dict.
    parent = torch.nn.ModuleDict({"metric": metric})
    nested = {f"metric.{name}": value for name, value in checkpoint.items()}
    made = []

    def sync_unsync():
        # One process stands in for two ranks that hold the same totals.
        metric.sync(dist_sync_fn=lambda value, group=None: [value, value.clone()],
                    distributed_available=lambda: True)
        if not metric._is_synced:
            raise AssertionError("sync did nothing")
        metric.unsync()

    operations = {
        "construct": lambda: made.append(TwoFModel()),
        "update": lambda: metric.update(clip, clip),
        "forward": lambda: metric(clip, clip),
        "compute": lambda: metric.compute(),
        "reset": lambda: metric.reset(),
        "merge_state": lambda: metric.merge_state(source),
        "to_cpu": lambda: metric.to("cpu"),
        "load_state_dict": lambda: metric.load_state_dict(checkpoint),
        "nested_load_state_dict": lambda: parent.load_state_dict(nested),
        "sync_unsync": sync_unsync,
        "refused_unsync": lambda: metric.unsync(),  # Nothing is synced.
    }
    raised = []

    def body(value):
        raised.append(_attempt(operations[operation])[1])
        return value * 2

    zero = torch.tensor(0.0, dtype=torch.float64)
    if transform == "grad":
        derivative = torch.func.grad(body)(zero)
    elif transform == "jvp":
        derivative = torch.func.jvp(body, (zero,), (torch.ones_like(zero),))[1]
    else:
        raise ValueError(f"unsupported transform {transform!r}")

    error = raised[0]
    if operation == "construct" and made:
        metric = made[0]
        error = error or _attempt(lambda: metric.update(clip, clip))[1]
    wrapped = torch._C._functorch.is_functorch_wrapped_tensor
    states = [metric.sum_score, metric.total, *metric._defaults.values(),
              metric._computed, metric._forward_cache]
    leaked = any(wrapped(state) for state in states if isinstance(state, torch.Tensor))
    _, deepcopy_error = _attempt(lambda: copy.deepcopy(metric))
    _, pickle_error = _attempt(lambda: pickle.dumps(metric))
    total, _ = _attempt(lambda: metric.total.item())
    if operation == "reset":
        # An empty metric has no mean. Fill it again, after the state was observed.
        _attempt(lambda: metric.update(clip, clip))
    mean, mean_error = _attempt(lambda: metric.compute().numpy().item())
    return {
        "transform": transform,
        "operation": operation,
        "derivative": derivative.item(),
        "raised": error,
        "wrapped_state": leaked,
        "deepcopy_error": deepcopy_error,
        "pickle_error": pickle_error,
        "total": total,
        "mean": mean,
        "mean_error": mean_error,
    }


def observe(recipe):
    if recipe["schema"] != "metric-subclass-transforms-recipe-v1":
        raise ValueError("unsupported metric-subclass-transforms schema")
    return {
        "subclass_merge": observe_merge(recipe, "int64"),
        "subclass_merge_float_total": observe_merge(recipe, "float64"),
        "transforms": [observe_transform(recipe, transform, operation)
                       for transform in recipe["transforms"]
                       for operation in recipe["operations"]],
    }


def observe_recipe(raw):
    return {
        "schema": "metric-subclass-transforms-observation-v1",
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchmetrics": torchmetrics.__version__,
        "torch2fmodel_version": importlib.metadata.version("torch2fmodel"),
        "observed": observe(json.loads(raw)),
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

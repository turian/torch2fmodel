"""Copy TwoFModel subclasses that change their copied state, inside torch.func, without verdicts."""

import copy
from pathlib import Path
import sys

import torch
import torchmetrics

from torch2fmodel import TwoFModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import f64_bits, load_recipe, receipt, run


class _Slots(TwoFModel):
    """Return a pair of dicts as state, as Python does for a class with __slots__."""

    __slots__ = ("extra",)

    def __getstate__(self):
        return super().__getstate__(), {"extra": self.extra}

    def __setstate__(self, state):
        super().__setstate__(state[0])
        self.extra = state[1]["extra"]


class _NewDict(TwoFModel):
    def __reduce_ex__(self, protocol):
        make, arguments, state, *rest = super().__reduce_ex__(protocol)
        return make, arguments, dict(state), *rest


def observe_copy(recipe, kind, transform):
    metric = {"slots": _Slots, "new_dict": _NewDict}[kind]()
    if kind == "slots":
        metric.extra = 7
    metric.sum_score.fill_(recipe["sum"])
    metric.total.fill_(recipe["total"])
    copies = []

    def body(value):
        copies.append(copy.deepcopy(metric))
        return value * 2

    row = {"kind": kind, "transform": transform, "error": None, "state": None}
    try:
        (body if transform == "none" else getattr(torch.func, transform)(body))(torch.ones(()))
    except Exception as exc:
        return {**row, "error": f"{type(exc).__name__}: {exc}"}
    states = copies[0].sum_score, copies[0].total
    wrapped = any(map(torch._C._functorch.is_functorch_wrapped_tensor, states))
    return {**row, "state": {"sum": f64_bits(states[0]), "total": states[1].item(),
                             "wrapped": wrapped}}


def observe_recipe(raw):
    recipe = load_recipe(raw, "metric-copies-recipe-v1")
    return {
        **receipt("metric-copies-observation-v1", raw, torchmetrics=torchmetrics.__version__),
        "copies": [observe_copy(recipe, *row) for row in recipe["copies"]],
    }


if __name__ == "__main__":
    run(observe_recipe, __doc__)

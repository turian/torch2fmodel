"""Observe TwoFModel around manual syncs and interrupted calls, without verdicts.

One process stands in for two ranks: the recipe supplies the other rank's totals.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import itertools
import json
import platform
import sys
import threading
from pathlib import Path

import torch
import torchmetrics

import torch2fmodel.metric
from torch2fmodel import TwoFModel


class _Interrupting(torch.Tensor):
    def detach(self):
        raise KeyboardInterrupt


class _InterruptingItems(dict):
    def items(self):
        yield next(iter(super().items()))
        raise KeyboardInterrupt


def _modes():
    return torch.is_inference_mode_enabled(), torch.is_grad_enabled()


def _interrupted_call(call, stop):
    """Interrupt one call inside an inference_mode block, at one traced line of the metric or grad_mode."""
    files = {torch2fmodel.metric.__file__, torch.autograd.grad_mode.__file__}
    seen = 0
    record = {}

    def trace(frame, event, arg):
        nonlocal seen
        if frame.f_code.co_filename not in files:
            return None
        if event in ("call", "line", "return"):
            seen += 1
            if seen == stop:
                sys.settrace(None)
                raise KeyboardInterrupt
        return trace

    def run():
        kept = None
        with torch.inference_mode():
            sys.settrace(trace)
            try:
                call()
            except KeyboardInterrupt as error:
                kept = error  # A console keeps the last traceback too.
            finally:
                sys.settrace(None)
            record["inside"] = _modes()
        record["after"] = _modes()
        record["interrupted"] = kept is not None
        kept = None
        gc.collect()
        record["released"] = _modes()

    # Both modes belong to a thread, so a leak cannot reach the next run.
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    return seen, record


def _interrupt_sweep(call):
    counts = {"stops": 0, "interrupted": 0, "wrong_inside": 0, "wrong_after_block": 0, "wrong_after_release": 0}
    _interrupted_call(call, 0)  # One-time imports and caches.
    for stop in itertools.count(1):
        seen, record = _interrupted_call(call, stop)
        if seen < stop:
            return counts
        counts["stops"] += 1
        counts["interrupted"] += record["interrupted"]
        counts["wrong_inside"] += record["inside"] != (True, False)
        counts["wrong_after_block"] += record["after"] != (False, True)
        counts["wrong_after_release"] += record["released"] != (False, True)


def observe(recipe):
    if recipe["schema"] != "metric-sync-reset-recipe-v2":
        raise ValueError("unsupported metric-sync-reset schema")

    def gather(value, group=None):
        other = recipe["other"]["sum" if value.is_floating_point() else "total"]
        return [value, torch.tensor(other, dtype=value.dtype)]

    def state(spec):
        return {
            "sum_score": torch.tensor(spec["sum"], dtype=torch.float64),
            "total": torch.tensor(spec["total"], dtype=torch.int64),
        }

    def fresh(**options):
        metric = TwoFModel(distributed_available_fn=lambda: True, dist_sync_fn=gather, **options)
        metric.persistent(True)
        metric.load_state_dict(state(recipe["local"]))
        return metric

    def totals(metric):
        return {"sum": metric.sum_score.item(), "total": metric.total.item()}

    metric = fresh()
    automatic = [metric.compute().item(), metric.compute().item()]

    metric = fresh(sync_on_compute=False)
    local_first = {"local": metric.compute().item()}
    metric.sync(dist_sync_fn=gather)
    local_first["synced"] = metric.compute().item()

    metric = fresh(sync_on_compute=False)
    metric.sync(dist_sync_fn=gather)
    synced_first = {"synced": [metric.compute().item(), metric.compute().item()], "unsync_error": None}
    try:
        metric.unsync()
    except Exception as exc:
        synced_first["unsync_error"] = type(exc).__name__
    synced_first["local"] = metric.compute().item()

    metric = fresh()
    # TorchMetrics clears the sum, then asks for the default count.
    metric._defaults["total"] = torch.tensor(0).as_subclass(_Interrupting)
    try:
        metric.reset()
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    reset = {"interrupted": interrupted, **totals(metric)}

    metric = fresh()
    metric.sync(dist_sync_fn=gather)
    # TorchMetrics restores the sum, then the count.
    metric._cache = _InterruptingItems(metric._cache)
    try:
        metric.unsync()
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    unsync = {"interrupted": interrupted, **totals(metric)}

    clip = torch.linspace(-0.5, 0.5, recipe["samples"])
    donor = fresh()
    donor.load_state_dict(state(recipe["other"]))
    changes = {
        "update": lambda metric: metric.update(clip, clip),
        "merge_state": lambda metric: metric.merge_state(donor),
        "load_state_dict": lambda metric: metric.load_state_dict(state(recipe["other"])),
    }
    while_synced = {}
    for name, change in changes.items():
        metric = fresh()
        metric.sync(dist_sync_fn=gather)
        try:
            change(metric)
            error = None
        except Exception as exc:
            error = type(exc).__name__
        metric.unsync()
        while_synced[name] = {"error": error, **totals(metric)}

    signal = torch.linspace(-0.5, 0.5, recipe["scored_samples"])
    interrupted_modes = {
        "construct": _interrupt_sweep(TwoFModel),
        "reset": _interrupt_sweep(lambda: TwoFModel().reset()),
        "update": _interrupt_sweep(lambda: TwoFModel().update(signal, signal)),
    }

    return {
        "interrupted_modes": interrupted_modes,
        "automatic": automatic,
        "local_first": local_first,
        "synced_first": synced_first,
        "interrupted_reset": reset,
        "interrupted_unsync": unsync,
        "while_synced": while_synced,
    }


def observe_recipe(raw):
    return {
        "schema": "metric-sync-reset-observation-v2",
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

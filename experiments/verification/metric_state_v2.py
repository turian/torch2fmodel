"""Observe installed TwoFModel state transitions from metric-state-recipe-v2 inputs."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import struct
import sys
from pathlib import Path

import torch
from torchmetrics import MetricCollection

from torch2fmodel import TwoFModel

_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
}


def tensor(spec):
    dtype = _DTYPES[spec["dtype"]]
    value = spec["value"]
    if isinstance(value, str):
        value = float(value)
    result = torch.tensor(value, dtype=dtype)
    if "shape" in spec:
        result = result.reshape(spec["shape"])
    return result


def state(spec):
    return {name: tensor(value) for name, value in spec.items()}


def seeded(spec):
    metric = TwoFModel()
    metric.sum_score = tensor(spec["sum_score"])
    metric.total = tensor(spec["total"])
    metric._update_count = spec["update_count"]
    if spec.get("populate_compute_cache"):
        metric.compute()
    return metric


def compute(t):
    if t is None:
        return None
    x = t.item()
    kind = "finite" if math.isfinite(x) else str(x)
    return dict(kind="+inf" if kind == "inf" else kind, bits=struct.pack(">d", x).hex(),
                value=x if math.isfinite(x) else None)


def totals(metric):
    return dict(sum_score_dtype=str(metric.sum_score.dtype), total_dtype=str(metric.total.dtype),
                sum_score=compute(metric.sum_score), total=metric.total.item())


def snapshot(metric):
    return dict(**totals(metric), update_count=metric._update_count,
                cached_compute=compute(metric._computed))


def attempt(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except Exception as exc:
        return dict(rejected=True, error={"type": type(exc).__name__, "message": str(exc)})
    return dict(rejected=False, error=None)


def merge(metric, incoming):
    # Construct inputs outside attempt(). Only the actual merge may record an error.
    spec = incoming["sum_score"]
    count = incoming["total"]
    total = count["value"] if count["kind"] == "python_int" else tensor(count)

    def apply(value):
        return attempt(metric.merge_state, {"sum_score": value, "total": total})

    kind = spec["kind"]
    if kind == "python_float":
        return apply(spec["value"])
    if kind == "forward_ad_dual":
        dtype = _DTYPES[spec["dtype"]]
        with torch.autograd.forward_ad.dual_level():
            return apply(torch.autograd.forward_ad.make_dual(
                torch.tensor(spec["primal"], dtype=dtype), torch.tensor(spec["tangent"], dtype=dtype)
            ))
    value = tensor(spec)
    if kind == "functorch_vmap":
        outcomes = []

        def transform(wrapped):
            outcomes.append(apply(wrapped))
            return wrapped

        torch.vmap(transform)(value.reshape(1))
        outcome, = outcomes
        return outcome
    if kind == "requires_grad_tensor":
        value.requires_grad_()
    elif kind == "sparse_coo":
        value = value.to_sparse()
    elif kind == "nested_tensor":
        value = torch.nested.nested_tensor([value], dtype=value.dtype)
    elif kind != "tensor":
        raise ValueError(kind)
    return apply(value)


def merge_cases(spec):
    rows = []
    for case in spec["cases"]:
        metric = seeded(spec["prior_state"])
        before = snapshot(metric)
        outcome = merge(metric, case["incoming"])
        rows.append(dict(name=case["name"], before=before, merge=outcome, after=snapshot(metric)))
    return rows


def load_case(prior, checkpoint, *, strict=True, buffer=None):
    metric = seeded(prior)
    metric.persistent(True)
    if buffer is not None:
        metric.register_buffer(buffer, torch.zeros(()))
    before = snapshot(metric)
    result = attempt(metric.load_state_dict, state(checkpoint), strict=strict)
    return dict(before=before, load=result, after=snapshot(metric))


def strict_loads(spec):
    prior = spec["prior_state"]
    missing = spec["missing_buffer_key_checkpoint"]
    return dict(
        unexpected_key=load_case(prior, spec["unexpected_key_checkpoint"]),
        missing_buffer_key=load_case(prior, missing["state_dict"], buffer=missing["extra_buffer"]),
        empty_strict_true=load_case(prior, spec["empty_strict_true_checkpoint"]),
    )


def accumulation(spec, mono):
    update = spec["int64_max_update_overflow"]
    waveforms = tuple(t[:update["update_waveforms"], 0] for t in mono)
    rows = {}
    metric = seeded(update["prior_state"])
    before = snapshot(metric)
    op = attempt(metric.update, *waveforms)
    rows["int64_max_update_overflow"] = dict(before=before, operation=op, after=snapshot(metric))

    doubling = spec["self_merge_63x_doubling_overflow"]
    metric = seeded(doubling["seed_state"])
    successes = 0
    for _ in range(doubling["doublings"] - 1):
        metric.merge_state(metric)
        successes += 1
    if doubling["populate_compute_cache_before_last_merge"]:
        metric.compute()
    before = snapshot(metric)
    op = attempt(metric.merge_state, metric)
    rows["self_merge_63x_doubling_overflow"] = dict(
        successful_doublings=successes, before_63rd=before, merge_63rd=op, after_63rd=snapshot(metric)
    )

    overflow = spec["float64_sum_overflow"]
    metric = seeded(overflow["prior_state"])
    before = snapshot(metric)
    op = attempt(metric.merge_state, {
        "sum_score": torch.tensor(overflow["incoming_sum_score"], dtype=torch.float64),
        "total": torch.tensor(overflow["incoming_total"], dtype=torch.int64),
    })
    rows["float64_sum_overflow"] = dict(before=before, operation=op, after=snapshot(metric))

    partial = spec["partial_non_strict_load_rejection"]
    rows["partial_non_strict_load_rejection"] = {
        name: load_case(partial["prior_state"], case["state_dict"], strict=case["strict"])
        for name, case in partial.items() if name != "prior_state"
    }

    empty = spec["inconsistent_positive_sum_zero_total"]
    if empty["compute_order"] != "fresh_instance_per_operation_snapshot_before_compute":
        raise ValueError("unsupported empty-state recipe")
    prior = empty["prior_state"]
    metric = seeded(prior)
    row = dict(before=snapshot(metric), empty_compute=compute(metric.compute()))
    for name in ("load", "merge"):
        metric = seeded(prior)
        call = metric.load_state_dict if name == "load" else metric.merge_state
        row[name + "_inconsistent"] = attempt(call, state(empty["invalid_state"]))
        row["after_" + name] = snapshot(metric)
        row["compute_after_" + name] = compute(metric.compute())
    rows["inconsistent_positive_sum_zero_total"] = row
    return rows


def waveforms(spec):
    n = spec["mono_batch_shape"][-1]
    i = torch.arange(n)

    def square(period, amplitude):
        return (amplitude * (2 * ((i // period) % 2) - 1)).float() / 32768

    mono_t = torch.stack([square(29, 7000), square(31, 6400)])[:, None, :]
    mono_p = mono_t.clone()
    mono_p[0, 0, :1536] = square(11, 14000)[:1536]
    mono_p[1, 0, :1536] = square(13, 19000)[:1536]
    stereo_t = torch.stack([square(23, 8200), square(41, 6100),
                            square(37, 6000), square(53, 4500)]).reshape(2, 2, n)
    stereo_p = stereo_t.clone()
    stereo_p[:, 0, :1536] = torch.stack([square(9, 9500), square(7, 22000)])[:, :1536]
    stereo_p[:, 1, 1024:2560] = torch.stack([square(21, 6800), square(15, 16500)])[:, :1536]
    return (mono_p, mono_t), (stereo_p, stereo_t)


def collection(spec, batches, groups):
    def members():
        return {key: TwoFModel(**params) for key, params in spec["members"].items()}

    standalone = members()
    metrics = MetricCollection(members(), compute_groups=groups)
    for preds, target in batches:
        for metric in standalone.values():
            metric.update(preds, target)
        metrics.update(preds, target)
    out = metrics.compute()
    return dict(
        compute_groups=groups,
        compute_group_count=len(metrics.compute_groups),
        mono_batch_shape=list(batches[0][0].shape),
        stereo_batch_shape=list(batches[1][0].shape),
        standalone={k: dict(**totals(m), compute=compute(m.compute())) for k, m in standalone.items()},
        collection={k: dict(**totals(metrics[k]), compute=compute(out[k])) for k in standalone},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(args.wheel)
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    recipe = json.loads(raw)
    if recipe["schema"] != "metric-state-recipe-v2":
        raise ValueError("unsupported metric-state schema")
    spec = recipe["metric_collection_grouping"]
    batches = waveforms(spec)
    observation = dict(
        schema="metric-state-observation-v2",
        recipe_sha256=hashlib.sha256(raw).hexdigest(),
        torch2fmodel_version=importlib.metadata.version("torch2fmodel"),
        torch=str(torch.__version__),
        torchmetrics=importlib.metadata.version("torchmetrics"),
        python=platform.python_version(),
        wheel_sha256=hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
        observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        merge_state_validation=merge_cases(recipe["merge_state_validation"]),
        checked_accumulation=accumulation(recipe["checked_accumulation"], batches[0]),
        strict_load_atomicity=strict_loads(recipe["strict_load_atomicity"]),
        metric_collection_grouping=collection(spec, batches, spec["compute_groups"]),
    )
    print(json.dumps(observation, allow_nan=False))


if __name__ == "__main__":
    main()

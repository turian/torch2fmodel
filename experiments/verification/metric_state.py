"""Observe installed TwoFModel state_dict loading, updates, and merge_state without verdicts."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import struct
import sys
import warnings

import torch
import torchmetrics
import torch2fmodel as product


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint64": torch.uint64,
    "bool": torch.bool,
    "complex64": torch.complex64,
}


def encode_f64(value: float) -> dict[str, object]:
    x = float(value)
    bits = f"{struct.unpack('>Q', struct.pack('>d', x))[0]:016x}"
    if math.isnan(x):
        return {"value": None, "bits": bits, "kind": "nan"}
    if math.isinf(x):
        return {"value": None, "bits": bits, "kind": "+inf" if x > 0 else "-inf"}
    return {"value": x, "bits": bits, "kind": "finite"}


def encode_error(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def decode_scalar(raw):
    if isinstance(raw, str):
        if raw == "nan":
            return float("nan")
        if raw == "+inf":
            return float("inf")
        if raw == "-inf":
            return float("-inf")
        raise ValueError(f"Unsupported scalar token: {raw!r}")
    if isinstance(raw, list):
        return [decode_scalar(item) for item in raw]
    return raw


def build_state_entry(spec: dict[str, object]):
    dtype_name = spec["dtype"]
    value = decode_scalar(spec["value"])
    if dtype_name == "python_float":
        return float(value)
    if dtype_name not in _DTYPES:
        raise ValueError(f"Unsupported dtype in recipe: {dtype_name!r}")
    dtype = _DTYPES[dtype_name]
    if dtype == torch.complex64:
        if isinstance(value, list):
            value = [complex(v) for v in value]
        else:
            value = complex(value)
    return torch.tensor(value, dtype=dtype)


def snapshot_state(metric: product.TwoFModel, *, include_compute: bool) -> dict[str, object]:
    out: dict[str, object] = {
        "sum_score_dtype": str(metric.sum_score.dtype),
        "total_dtype": str(metric.total.dtype),
        "sum_score": encode_f64(metric.sum_score.double().item())
        if metric.sum_score.numel() == 1 and metric.sum_score.is_floating_point()
        else None,
        "total": int(metric.total.item())
        if metric.total.numel() == 1 and not metric.total.is_floating_point()
        else None,
    }
    if include_compute:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            computed = metric.compute()
        out["compute"] = encode_f64(computed.double().item())
    return out


def observe_case(case: dict[str, object]) -> dict[str, object]:
    metric = product.TwoFModel()
    if case.get("persistent", True):
        metric.persistent(True)
    silent_samples = int(case.get("silent_samples", 4096))
    silent = torch.zeros(silent_samples, dtype=torch.float64)
    for _ in range(int(case.get("initial_silent_updates", 0))):
        metric.update(silent, silent)

    pre_load = snapshot_state(metric, include_compute=bool(case.get("call_pre_load_compute", False)))
    state_dict = {key: build_state_entry(spec) for key, spec in case["state_dict"].items()}
    assign = bool(case.get("assign", False))

    load_error = None
    try:
        metric.load_state_dict(state_dict, assign=assign)
    except Exception as exc:
        load_error = encode_error(exc)

    post_load = snapshot_state(metric, include_compute=False)

    update_error = None
    post_update = None
    if load_error is None and case.get("run_silent_update", False):
        try:
            metric.update(silent, silent)
            post_update = snapshot_state(metric, include_compute=True)
        except Exception as exc:
            update_error = encode_error(exc)

    merge_obs = None
    if load_error is None and update_error is None and case.get("run_merge_state", False):
        receiver = product.TwoFModel()
        try:
            receiver.merge_state(metric)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                merged_compute = receiver.compute()
            merge_obs = {
                "error": None,
                "sum_score_dtype": str(receiver.sum_score.dtype),
                "total_dtype": str(receiver.total.dtype),
                "sum_score": encode_f64(receiver.sum_score.double().item()),
                "total": int(receiver.total.item()),
                "compute": encode_f64(merged_compute.double().item()),
            }
        except Exception as exc:
            merge_obs = {
                "error": encode_error(exc),
                "sum_score_dtype": None,
                "total_dtype": None,
                "sum_score": None,
                "total": None,
                "compute": None,
            }

    return {
        "id": case["id"],
        "pre_load": pre_load,
        "load_error": load_error,
        "post_load": post_load,
        "update_error": update_error,
        "post_update": post_update,
        "merge_state": merge_obs,
    }


def observe_recipe(raw_bytes: bytes) -> dict[str, object]:
    recipe = json.loads(raw_bytes.decode("utf-8"))
    if recipe.get("schema") != "metric-state-recipe-v1":
        raise ValueError(f"Unsupported recipe schema: {recipe.get('schema')!r}")
    return {
        "schema": "metric-state-observation-v1",
        "recipe_sha256": sha256(raw_bytes).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchmetrics": torchmetrics.__version__,
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": [observe_case(case) for case in recipe["cases"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, default=None)
    parser.add_argument("--commit", help="source commit the caller built the wheel from, recorded as given")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    check_installation(args.wheel)
    torch.set_num_threads(1)
    raw = sys.stdin.buffer.read()
    observation = observe_recipe(raw)
    observation["observer_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    if args.wheel is not None:
        observation["wheel_sha256"] = sha256(args.wheel.read_bytes()).hexdigest()
    if args.commit is not None:
        observation["source_commit"] = args.commit
    print(json.dumps(observation, allow_nan=False))


if __name__ == "__main__":
    main()

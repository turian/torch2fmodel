"""Observe metric totals, weighted means, scores, retained frames and bin weights, without verdicts.

The verifier evaluates its Lean definitions on the same inputs. Floats travel as
the 16 hex digits of their binary64 encoding, so neither side rounds an input.
"""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import struct
import sys

import torch
from torch2fmodel import TwoFModel
from torch2fmodel.excitation import _excitation_constants
from torch2fmodel.frames import mcgill_frames
from torch2fmodel.reducers import avg_mod_diff_1b
from torch2fmodel.score import score_from_features


def _hex(x):
    return struct.pack(">d", x).hex()


def _floats(words):
    return torch.tensor([struct.unpack(">d", bytes.fromhex(word))[0] for word in words], dtype=torch.float64)


def _state(total):
    return {"sum_score": torch.tensor(float(total[0]), dtype=torch.float64),
            "total": torch.tensor(total[1], dtype=torch.int64)}


def _metric(case):
    """Run each step on one metric. A sync ends the case, and this process is its first rank."""
    metric = TwoFModel()
    metric.persistent(True)
    rejected = []
    for step in case["steps"]:
        name, totals = step["step"], step["totals"]
        try:
            if name == "load":
                metric.load_state_dict(_state(totals[0]))
            elif name == "merge":
                metric.merge_state(_state(totals[0]))
            elif name == "reset":
                metric.reset()
            elif name == "sync":
                ranks = [_state(total) for total in totals]

                def gather(value, group=None):
                    return [rank["sum_score" if value.is_floating_point() else "total"] for rank in ranks]

                options = {"distributed_available_fn": lambda: True, "dist_sync_fn": gather}
                metric = TwoFModel(**options)
                metric.persistent(True)
                metric.load_state_dict(ranks[0])
                metric.sync(dist_sync_fn=gather)
            else:
                raise AssertionError(name)
            rejected.append(None)
        # load_state_dict() reports a rejected state as RuntimeError.
        except (OverflowError, RuntimeError, ValueError) as exc:
            rejected.append(type(exc).__name__)
    seen = {"rejected": rejected, "sum": _hex(metric.sum_score.item()), "total": metric.total.item()}
    if metric._is_synced:
        metric.unsync()
    # The ordinary compute() synchronizes by itself when the case has ranks.
    try:
        mean = metric.compute().item()
        seen["mean"] = "nan" if mean != mean else _hex(mean)
    except OverflowError as exc:
        seen["mean"] = type(exc).__name__
    return seen


def _weighted(case):
    x, w, dw = (_floats(case[key])[None] for key in ("x", "w", "dw"))

    def mean(w):
        return avg_mod_diff_1b(x, w, warmup_frames=24)

    leaf = w.clone().requires_grad_()
    value = mean(leaf)
    gradient, = torch.autograd.grad(value, leaf)
    _, tangent = torch.func.jvp(mean, (w,), (dw,))
    return {"mean": _hex(value.item()), "gradient": [_hex(g) for g in gradient[0].tolist()],
            "tangent": _hex(tangent.item())}


def _score(case):
    result = score_from_features(*_floats(case["features"]))
    return {"raw": _hex(result.raw.item()), "clipped": _hex(result.clipped.item())}


def _frames(case):
    pcm = torch.zeros((2, case["samples"]), dtype=torch.int16)
    for channel, runs in enumerate(case["runs"]):
        for start, stop, level in runs:
            pcm[channel, start:stop] = level
    result = mcgill_frames(pcm)
    return {"start": result.bounds[0], "end": result.bounds[1], "retained": result.frames.tolist()}


def _bin(case):
    constants = _excitation_constants("cpu")
    bins = constants.band_bins[case["band"]] == case["bin"]
    return {"weight": _hex((constants.band_weights[case["band"]] * bins).sum().item())}


OBSERVE = {"metric": _metric, "weighted": _weighted, "score": _score, "frames": _frames, "bin": _bin}


def observe_recipe(raw):
    recipe = json.loads(raw)
    if recipe["schema"] != "exact-models-recipe-v1":
        raise ValueError(f"Unsupported recipe {recipe['schema']!r}")
    return {
        "schema": "exact-models-observation-v1",
        "recipe_sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch2fmodel_version": metadata.version("torch2fmodel"),
        "results": [{"id": case["id"], "kind": case["kind"], **OBSERVE[case["kind"]](case)}
                    for case in recipe["cases"]],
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

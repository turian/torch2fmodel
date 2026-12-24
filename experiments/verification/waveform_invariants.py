"""Run verifier-supplied waveform calls through the installed scorer and report bits."""
import argparse
import json
from pathlib import Path
import struct
import sys

import torch
from torch2fmodel import TwoFModel
from torch2fmodel.batch import features_batch, score_batch
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.waveform import features, score


def bits(value):
    return struct.pack(">d", value.item()).hex()


def row(feature, scored, lane=()):
    return dict(avg_mod_diff_1b=bits(feature.avg_mod_diff_1b[lane]), adb_b=bits(feature.adb_b[lane]),
                raw=bits(scored.raw[lane]), clipped=bits(scored.clipped[lane]))


def observe(call, signals):
    pairs = [(signals[reference], signals[estimate]) for reference, estimate in call["pairs"]]
    if call["api"] == "scalar":
        rows = []
        for reference, estimate in pairs:
            plan = mcgill_read_plan(reference)
            rows.append(row(features(reference, estimate), score(reference, estimate))
                        | dict(bounds=list(plan.bounds), retained=[plan.retained.start, plan.retained.stop]))
        return rows
    if call["api"] == "batch":
        reference, estimate = (torch.stack(side) for side in zip(*pairs, strict=True))
        chunk = dict(chunk_frames=call["chunk_frames"])
        feature = features_batch(reference, estimate, **chunk)
        scored = score_batch(reference, estimate, **chunk)
        return [row(feature, scored, i) for i in range(len(pairs))]
    if call["api"] == "metric":
        metric = TwoFModel(channel_dim=0)
        for reference, estimate in pairs:
            metric.update(estimate.double() / 32768, reference.double() / 32768)
        first = bits(metric.compute())
        metric.reset()
        reference, estimate = pairs[0]
        metric.update(estimate.double() / 32768, reference.double() / 32768)
        return [dict(clipped=first), dict(clipped=bits(metric.compute()))]
    raise ValueError(f"Unknown api {call['api']!r}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    check_installation(parser.parse_args().wheel)
    torch.set_num_threads(1)
    recipe = json.load(sys.stdin)
    signals = {name: torch.tensor(channels, dtype=torch.int16)
               for name, channels in recipe["signals"].items()}
    results = {}
    for call in recipe["calls"]:
        try:
            results[call["id"]] = dict(rows=observe(call, signals))
        except ValueError as error:
            results[call["id"]] = dict(error=str(error))
    print(json.dumps(dict(schema="waveform-invariants-observation-v1", results=results,
                          torch=torch.__version__)))

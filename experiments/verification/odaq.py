"""Stream the installed wheel's observations over private pipes.

We give this process waveforms only. `odaq_original.py` runs the McGill driver in another one.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch2fmodel import batch, waveform


def emit(data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def plan_data(plan):
    return dict(bounds=plan.bounds, shape=list(plan.waveform_shape),
                warmup=plan.warmup_frames, stored=list(plan.retained), stop=plan.retained.stop)


@contextmanager
def instrument(tool, reader, stage, group, trace):
    """Record the precursor calls and return the original objects to the scorer."""
    batched, scalar = batch._batch_precursors, waveform._precursors
    lanes = None
    trace.update(calls=[], singles=[])

    def observe_batch(reference, test, **options):
        nonlocal lanes
        trace["calls"].append("batch")
        lanes = reference, test
        rows = batched(reference, test, **options)
        trace.update(
            plans=list(map(plan_data, rows.plans)),
            shapes=[list(x.shape) for x in (rows.retained_mask, rows.eligible_mask, rows.probability)],
            dtypes=[str(x.dtype) for x in (rows.retained_mask, rows.eligible_mask)],
            retained=rows.retained_mask.tolist(), eligible=rows.eligible_mask.tolist(),
            probability=rows.probability.tolist())
        return rows

    def observe_scalar(reference, test, **options):
        trace["calls"].append("scalar")
        i = len(trace["singles"])
        single = scalar(reference, test, **options)
        reads = list(single.plan.reads(reference))
        last = reads[-1]
        record = dict(plan=plan_data(single.plan), probability=single.probability.tolist(),
                      reads=[[r.sample_start, r.sample_start, r.retained_relative] for r in reads],
                      physical=last.physical_samples,
                      tail_nonzero=last.samples[:, last.physical_samples:].count_nonzero().item())
        if lanes is not None and i < len(group):
            for role, signal, source in zip(("reference", "estimate"), (reference, test), lanes):
                record[role] = dict(lane=signal.is_set_to(source[i]), dtype=str(signal.dtype),
                                    device=signal.device.type,
                                    staged=torch.equal(signal, tool.pcm(reader, stage, group[i], role)))
        trace["singles"].append(record)
        return single

    try:
        with patch.object(batch, "_batch_precursors", observe_batch), \
                patch.object(waveform, "_precursors", observe_scalar):
            yield
    finally:
        trace["restored"] = batch._batch_precursors is batched and waveform._precursors is scalar


def inputs(tool, reader, stage, group):
    return tuple(torch.stack([tool.pcm(reader, stage, p, role) for p in group])
                 for role in ("reference", "estimate"))


def scores(tool, reader, stage, group):
    # Use the pinned submodule call sequence and score conversion. Its compare()
    # also applies tolerances, so we return both measurements before that step.
    refs, tests = inputs(tool, reader, stage, group)
    multi = tool.values(batch.features_batch(refs, tests))
    rows = []
    for pair, ref, test, lane in zip(group, refs, tests, multi, strict=True):
        single = tool.values(waveform.features(ref, test))
        rows.append(dict(id=pair["id"], reference_sha256=pair["reference_sha256"],
                         estimate_sha256=pair["estimate_sha256"],
                         scalar=dict(zip(tool.LIMITS, single.tolist(), strict=True)),
                         batch=dict(zip(tool.LIMITS, lane.tolist(), strict=True))))
    return dict(rows=rows, device=multi.device.type, shape=list(multi.shape))


@torch.inference_mode()
def observe_group(tool, reader, stage, group):
    trace = {}
    with instrument(tool, reader, stage, group, trace):
        result = scores(tool, reader, stage, group)
    return result | trace


def study(tool, request):
    inputs = Path(request["inputs"])
    reader = tool.load_reader(Path("reader.py"))
    emit(dict(torch=torch.__version__))
    for group in reader.batches(json.loads(input())["pairs"]):
        emit(observe_group(tool, reader, inputs, group))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installation import check_installation

    product, wheel = map(Path, sys.argv[1:])
    check_installation(wheel)
    # Import the installed scorer first. Only the score adapter's folder joins the import path.
    sys.path.insert(1, str(product.resolve() / "experiments" / "odaq"))
    import score_stage as tool
    emit(dict(wheel=tool.wheel_hash(wheel), limits=tool.LIMITS))
    request = json.loads(input())
    if request.get("synthetic"):
        from test_observation import synthetic
        synthetic(tool, sys.modules[__name__])
    else:
        study(tool, request)


if __name__ == "__main__":
    main()

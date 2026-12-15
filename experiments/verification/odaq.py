"""Stream installed-wheel and original McGill observations over private pipes."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import wave

import torch
from torch2fmodel import batch, waveform


def emit(data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def save_wav(path, signal):
    raw = array("h", signal.T.reshape(-1).tolist()).tobytes()
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", ""))
        f.writeframes(raw)
    with wave.open(str(path), "rb") as f:
        if f.getnframes() != signal.shape[1] or f.readframes(f.getnframes()) != raw:
            raise ValueError("WAV round trip")


def reference(tool, reader, stage, pair, source, shims, observe):
    with TemporaryDirectory() as work:
        root = Path(work)
        save_wav(root / "pair-ref.wav", tool.pcm(reader, stage, pair, "reference"))
        save_wav(root / "pair-test.wav", tool.pcm(reader, stage, pair, "estimate"))
        row, _ = observe("pair", root, source, shims, root)
        scores = row["features_and_score"]
        return dict(pair=[pair["reference_sha256"], pair["estimate_sha256"]],
                    bounds=row["bounds"], warmup=row["warmup"], stored=row["stored"],
                    reads=row["reads"], detected=row["pc_mask"],
                    avg_mod_diff_1b=scores["avg_mod_diff1"], adb_b=scores["adb"],
                    raw=scores["raw"], clipped=scores["clipped"])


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
    # Use the pinned public call sequence and score conversion. Its compare()
    # also applies tolerances, so we return both measurements before that step.
    refs, tests = inputs(tool, reader, stage, group)
    multi = tool.values(tool.twof.features_batch(refs, tests))
    rows = []
    for pair, ref, test, lane in zip(group, refs, tests, multi, strict=True):
        single = tool.values(tool.twof.features(ref, test))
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


def study(tool, product, request):
    from evaluate import observe, prepare_observer
    from trace import ARCHIVES

    stage = Path(request["stage"])
    reader = tool.load_reader(Path("reader.py"))
    # The authenticated manifest also carries listener ratings. Keep only PCM inputs.
    fields = ("id", "samples_per_channel", "reference_sha256", "estimate_sha256")
    pairs = [{key: pair[key] for key in fields}
             for pair in reader.inventory(stage, request["manifest"])]
    emit(dict(pairs=pairs, python=sys.version.split()[0], torch=torch.__version__,
              octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
              ffmpeg=json.loads((stage / "manifest.json").read_text())["ffmpeg"],
              mcgill_archive_sha256=ARCHIVES["mcgill"][0],
              observer_revision=subprocess.check_output(
                  ["git", "-C", str(product), "rev-parse", "HEAD"], text=True).strip()))

    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=request["workers"]) as pool:
        source, shims = prepare_observer(Path(tmp))

        def original(pair):
            return reference(tool, reader, stage, pair, source, shims, observe)

        selection = json.loads(input())
        pending = [pool.submit(original, p) for p in selection["pilot"]]
        for group in reader.batches(selection["pairs"]):
            emit(observe_group(tool, reader, stage, group))
        emit([job.result() for job in pending])
        for line in sys.stdin:
            emit(list(pool.map(original, json.loads(line))))


def main():
    if not sys.flags.isolated or sys.byteorder != "little":
        raise RuntimeError("isolated little-endian interpreter required")
    product, wheel = map(Path, sys.argv[1:])
    # Import the installed scorer first. Only experiment folders join the import path.
    experiments = product.resolve() / "experiments"
    sys.path[:0] = [str(experiments / "odaq"), str(experiments / "frozen-challenge")]
    import score_stage as tool
    emit(dict(wheel=tool.wheel_hash(wheel), limits=tool.LIMITS))
    request = json.loads(input())
    if request.get("synthetic"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_observation import synthetic
        synthetic(tool, sys.modules[__name__])
    else:
        study(tool, product, request)


if __name__ == "__main__":
    main()

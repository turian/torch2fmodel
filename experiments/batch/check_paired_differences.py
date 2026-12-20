"""Compare experimental CPU and CUDA slopes against each other and unmodified 0.9.5."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch
import torch2fmodel as twof
from torch2fmodel import batch, waveform
from torch2fmodel.score import score_from_features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_tied_gradients import errors, require_identical
from paired_differences import adjusted, same_power, windows
from probe_gradients import asymmetric
from verify import mixed_fixture


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def tone(hz, scale):
    t = torch.arange(32768, dtype=torch.float64) / 48000
    noise = torch.randn(t.shape, generator=torch.Generator().manual_seed(3), dtype=t.dtype)
    ref = (0.3 * torch.sin(2 * math.pi * hz * t) * 32768).round().short()[None, None]
    return ref, ref.double() * .5 * (1 + scale * noise)


def run(pair, *, batched, experiment, skip=None):
    ref, test = pair
    x = test.clone().requires_grad_()
    scope = adjusted(ref, test, batched=batched, skip=skip) if experiment else nullcontext()
    with scope:
        features = batch.features_batch(ref, x) if batched else waveform.features(ref[0], x[0])
        scores = score_from_features(*features)
    values = torch.stack((*features, *scores)).detach().cpu()
    derivatives = {}
    for key, output in zip(("AvgModDiff1B", "ADBB", "raw"), (*features, scores.raw), strict=True):
        grad, = torch.autograd.grad(output.flatten()[0], x, retain_graph=key != "raw")
        if grad[1:].count_nonzero() or not grad.isfinite().all():
            raise ValueError("Cross-lane or nonfinite derivative")
        derivatives[key] = grad[0].cpu()
    return values, derivatives


def compare(actual, expected):
    return {k: errors(actual[k], expected[k]) for k in expected}


def check(label, pair, *, off_tie=False, omissions=(), normalized=False):
    device_pairs = (pair, tuple(x.cuda() for x in pair))
    native, candidate = [], []
    for batched, inputs in enumerate(device_pairs):
        baseline, original = run(inputs, batched=batched, experiment=False)
        observed, changed = run(inputs, batched=batched, experiment=True)
        require_identical(label, observed, baseline)
        if off_tie:
            for k in original:
                require_identical(k, changed[k], original[k])
        native.append(original)
        candidate.append(changed)
    trials = {}
    for site in omissions:
        arms = [run(p, batched=b, experiment=True, skip=site)[1] for b, p in enumerate(device_pairs)]
        trials[site] = errors(arms[1]["raw"], arms[0]["raw"])["failed"]
    report = compare(candidate[1], candidate[0])
    if normalized:
        report["normalized_raw"] = errors(candidate[1]["raw"] * 32768, candidate[0]["raw"] * 32768)
    emit(case=label, native=compare(native[1], native[0]), candidate=report,
         cpu_change=compare(candidate[0], native[0]), cuda_change=compare(candidate[1], native[1]),
         omitted_raw_failures=trials)
    if any(row["failed"] for row in report.values()):
        raise ValueError(f"{label} failed paired comparison")
    if omissions:
        if min(trials.values()) == 0:
            raise ValueError(f"{label} omission failed to expose a discrepancy")
        for batched, inputs in enumerate(device_pairs):
            _, restored = run(inputs, batched=batched, experiment=False)
            for k in restored:
                require_identical(k, restored[k], native[batched][k])
    return [x["raw"].flatten() for x in native + candidate]


def public_cost(pair, device):
    ref, test = (x[:1].to(device) for x in pair)
    target, preds = ref.double() / 32768, (test / 32768).requires_grad_()
    timings = {False: [], True: []}
    peaks = {False: [], True: []}

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for rep in range(4):
        for experimental in (False, True):
            sync()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
            start = time.perf_counter()
            scope = adjusted(ref, test, batched=True) if experimental else nullcontext()
            with scope:
                value = twof.two_f_model(preds, target, channel_dim=-2)
            grad, = torch.autograd.grad(value.sum(), preds)
            sync()
            elapsed = time.perf_counter() - start
            if rep:
                timings[experimental].append(elapsed)
                if device == "cuda":
                    peaks[experimental].append(torch.cuda.max_memory_allocated() - initial)
            if not grad.isfinite().all():
                raise ValueError("Nonfinite public gradient")
            if not experimental:
                expected = value.detach()
            else:
                require_identical("public score", value, expected)
            del value, grad
    emit(device=device, public_seconds=[statistics.median(v) for v in timings.values()],
         cuda_peak_bytes=[max(v, default=None) for v in peaks.values()])


def main():
    torch.set_num_threads(1)
    emit(torch=torch.__version__, gpu=torch.cuda.get_device_name(), version=twof.__version__)
    sustained = tuple(x[:2] for x in mixed_fixture())
    frames = windows(sustained[1], 0, 64)
    matches = same_power(frames[1:], frames[:-1]).nonzero()
    if [[i + 1, ch] for i, ch in matches.tolist()] != [[18, 0], [26, 1], [55, 0]]:
        raise ValueError("Unexpected signed reversal witnesses")
    altered = frames[18, 0].clone()
    altered[1] = torch.nextafter(altered[1], torch.zeros_like(altered[1]))
    if same_power(altered, frames[17, 0]):
        raise ValueError("Accepted a one-ULP change as an exact signed reversal")
    check("sustained", sustained, omissions=("envelope", "modulation"))
    check("asymmetric", asymmetric(), off_tie=True)
    for hz in (750, 751, 187.5):
        gradients = []
        for scale in (0., 1e-12, -1e-12):
            skip = ("temporal",) if hz == 750 and not scale else ()
            gradients.append(check(f"{hz} Hz, {scale}", tone(hz, scale),
                                   off_tie=hz == 751, omissions=skip, normalized=True))
        for i, j in ((0, 1), (1, 2)):
            emit(hz=hz, pair=[i, j], cosines=[float((a @ b) / (a.norm() * b.norm()))
                 for a, b in zip(gradients[i], gradients[j], strict=True)])
    for device in ("cpu", "cuda"):
        public_cost(sustained, device)
    print("PAIRED_DIFFERENCES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

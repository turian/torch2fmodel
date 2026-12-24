"""Does the scalar CPU gradient that we compare CUDA with depend on the CPU's instructions?

We compute the sustained clip's scalar raw-score gradient in one process per
ATEN_CPU_CAPABILITY value (PyTorch's own kernels) and per MKL_CBWR value (MKL,
which serves the FFT and chooses its instructions separately), and compare every pair, then compare each with an
ordinary batch call on --device. One-sided slopes show whether the score has one
derivative where two gradients differ most.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import torch

import torch2fmodel
from torch2fmodel import batch, waveform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import mixed_fixture  # noqa: E402

SETTINGS = (*(("ATEN_CPU_CAPABILITY", x) for x in ("default", "avx2", "avx512")),
            *(("MKL_CBWR", x) for x in ("COMPATIBLE", "AVX2", "AVX512")))
STEPS = 1., 1e-1, 1e-2, 1e-3


def emit(kind, **report):
    print(kind, json.dumps(report, allow_nan=False), flush=True)


def fixture():
    return [x[:2] for x in mixed_fixture()]


def scalar_gradient():
    reference, test = (x[0] for x in fixture())
    test.requires_grad_()
    raw = waveform.score(reference, test).raw
    return raw.item(), torch.autograd.grad(raw, test)[0]


def batch_gradient(device):
    """The batch call that users make, with no stage replaced."""
    reference, test = (x.to(device) for x in fixture())
    test.requires_grad_()
    raw = batch.score_batch(reference, test).raw
    gradient, = torch.autograd.grad(raw[0], test)
    if gradient[1].count_nonzero():
        raise ValueError("The other clip received a gradient")
    return raw[0].item(), gradient[0].cpu()


def compare(expected, actual):
    """Count every way in which two gradients differ, at the release tolerance."""
    for gradient in (expected, actual):
        if not gradient.isfinite().all():
            raise ValueError("Nonfinite gradient")
    error = (actual - expected).abs()
    failed = error > 1e-10 + 1e-6 * expected.abs()
    worst = [int(i) for i in torch.unravel_index(error.argmax(), error.shape)]
    a, b = expected.flatten(), actual.flatten()
    return dict(failed=int(failed.sum()), failed_per_channel=failed.sum(-1).tolist(),
                failed_with_opposite_sign=int((failed & (expected * actual < 0)).sum()),
                failed_with_actual_zero=int((failed & (actual == 0)).sum()),
                failed_with_expected_zero=int((failed & (expected == 0)).sum()),
                failed_in_first_2048=int(failed[:, :2048].sum()),
                max_abs=error.max().item(), worst=worst, expected=expected[tuple(worst)].item(),
                actual=actual[tuple(worst)].item(), peak=[a.abs().max().item(), b.abs().max().item()],
                relative_norm=float((a - b).norm() / a.norm()), cosine=float(a @ b / (a.norm() * b.norm())))


def one_sided_slopes(channel, sample):
    reference, test = (x[0] for x in fixture())
    with torch.no_grad():
        center = waveform.score(reference, test).raw.item()
        rows = []
        for step in STEPS:
            slopes = []
            for sign in (-1, 1):
                moved = test.clone()
                moved[channel, sample] += sign * step
                slopes.append((waveform.score(reference, moved).raw.item() - center) / (sign * step))
            rows.append(dict(step=step, below=slopes[0], above=slopes[1]))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--scalar-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.scalar_out:
        raw, gradient = scalar_gradient()
        torch.save((torch.backends.cpu.get_cpu_capability(), raw, gradient), args.scalar_out)
        return

    gradients = {}
    with tempfile.TemporaryDirectory() as directory:
        for variable, requested in SETTINGS:
            out = Path(directory) / f"{variable}-{requested}"
            package = Path(torch2fmodel.__file__).resolve().parents[1]
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--scalar-out", str(out)], check=True,
                           env={**os.environ, variable: requested, "PYTHONPATH": str(package)})
            used, raw, gradient = torch.load(out, weights_only=True)
            # ATEN can silently ignore an unsupported request, so we record the kernels it used.
            gradients[f"scalar {variable}={requested} (ATEN used {used})"] = raw, gradient
    gradients[f"batch {args.device}"] = batch_gradient(args.device)
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    emit("HOST", cpu=cpu, torch=torch.__version__, native=torch.backends.cpu.get_cpu_capability(),
         gpu=torch.cuda.get_device_name() if args.device == "cuda" else None)
    for name, (raw, gradient) in gradients.items():
        emit("GRADIENT", name=name, raw=raw.hex(), peak=gradient.abs().max().item(),
             zeros=[int(n) for n in (gradient == 0).sum(-1)],
             sha256=hashlib.sha256(gradient.contiguous().numpy().tobytes()).hexdigest())
    for (first, (_, a)), (second, (_, b)) in itertools.combinations(gradients.items(), 2):
        result = compare(a, b)
        emit("PAIR", expected=first, actual=second, **result)
        if result["failed"]:
            channel, sample = result["worst"]
            emit("SLOPES", index=[channel, sample], values=one_sided_slopes(channel, sample))


if __name__ == "__main__":
    main()

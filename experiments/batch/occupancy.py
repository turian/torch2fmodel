"""Replay the mixed-activity CPU cost check from https://github.com/turian/torch2fmodel/issues/307.

Run on a worker with uv run --locked python -I experiments/batch/occupancy.py.
We count 2048-sample FFT windows across both streams and report live tensor
storage saved for backward. Score agreement here covers only these waveforms.
"""

import platform
import weakref
from importlib.metadata import version
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel.batch import score_batch
from torch2fmodel.read_plan import mcgill_read_plan

# Python and Torch from .python-version and uv.lock. Saved-byte counts depend on the build.
REFERENCE_RUNTIME = ("3.12.12", "2.13.0+cpu")


def inputs(stops):
    t = torch.arange(128 * 1024)
    wave = 200 * (2 * ((t // 24) % 2) - 1)
    detail = 2 * ((t // 13) % 2) - 1
    ref = torch.stack([(wave + 8 * detail) * (t < n * 1024) for n in stops]).short()[:, None]
    pred = torch.stack([wave + (16 + i) * detail for i in range(len(stops))]).double()[:, None]
    planned = [mcgill_read_plan(row).retained for row in ref]
    if [(p.start, p.stop) for p in planned] != [(0, n) for n in stops]:
        raise AssertionError(f"Expected frame stops {stops} from origin, planned {planned}")
    return ref, pred


def measure(label, ref, pred, sizes, expected_windows):
    groups = list(zip(ref.split(sizes), pred.split(sizes), strict=True))

    def score():
        rows = [score_batch(r, p, sample_rate=48000, chunk_frames=16) for r, p in groups]
        return torch.stack([torch.cat(field) for field in zip(*rows, strict=True)])

    windows = 0
    rfft = torch.fft.rfft

    def observe(x, *args, **kwargs):
        nonlocal windows
        result = rfft(x, *args, **kwargs)
        if x.shape[-1] != 2048 or kwargs.get("dim") != -1 or result.shape[-1] != 1025:
            raise AssertionError(f"Unexpected FFT layout {x.shape} -> {result.shape}")
        windows += x.numel() // 2048
        return result

    with torch.no_grad(), patch.object(torch.fft, "rfft", observe):
        scores = score()
    if windows != expected_windows:
        raise AssertionError(f"{label} {sizes} expected {expected_windows} FFT windows, got {windows}")

    # Keep all output graphs live together. Count aliases (including inputs)
    # once per backing allocation, excluding graph metadata and allocator caches.
    live = weakref.WeakValueDictionary()

    def pack(x):
        saved = x.detach()
        live[id(saved)] = saved
        return saved

    for _, p in groups:
        p.requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        graph = score()
    torch.testing.assert_close(graph.detach(), scores, rtol=0, atol=0)
    stores = (x.untyped_storage() for x in live.values())
    saved_bytes = sum({s.data_ptr(): s.nbytes() for s in stores}.values())
    if windows and not saved_bytes:
        raise AssertionError(f"{label} {sizes} no live tensors saved for backward")
    print(f"{label} groups={sizes} fft_windows={windows} saved_bytes={saved_bytes} "
          f"raw={scores[0].tolist()} clipped={scores[1].tolist()}")
    return scores


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"python={platform.python_version()} torch={torch.__version__} "
          f"torch2fmodel={version('torch2fmodel')} cpu threads=1 chunk_frames=16")
    reference = (platform.python_version(), torch.__version__) == REFERENCE_RUNTIME
    print(f"reference_runtime=python-{REFERENCE_RUNTIME[0]} torch-{REFERENCE_RUNTIME[1]} "
          f"this_run_uses_it={reference}; compare saved_bytes only between runs that do")

    # Raw scores printed to eight significant digits in the 0.9.1 probe.
    for label, stops, grouped_windows, raw in (
        ("mixed", (128, 32, 0, 0), 320, [83.288692, 71.642638, 118.53089, 118.53089]),
        ("full", (128,) * 4, 1024, [83.288692, 81.518162, 79.35868, 78.037916]),
        ("silent", (0,), 0, [118.53089]),
    ):
        ref, pred = inputs(stops)
        batch = measure(label, ref, pred, (len(stops),), grouped_windows)
        torch.testing.assert_close(batch[0], torch.tensor(raw, dtype=torch.float64), rtol=0, atol=5e-6)
        torch.testing.assert_close(batch[1], batch[0].clamp(0, 100), rtol=0, atol=0)
        if len(stops) == 4:
            grouped = measure(label, ref, pred, (1, 1, 2), grouped_windows)
            torch.testing.assert_close(grouped, batch, rtol=0, atol=0)


if __name__ == "__main__":
    main()

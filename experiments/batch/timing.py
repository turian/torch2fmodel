"""Time fixed-length waveform scoring. Run with PYTHONPATH=.:experiments/first-slice."""
import argparse
import json
import statistics
import time

import torch

from waveform.gradient import load_pair
from torch2fmodel import score, score_batch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(device, repeats, operation):
    operation()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        synchronize(device)
        durations.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return statistics.median(durations), peak


def benchmark(device, sizes, chunks, repeats):
    reference, test = load_pair()
    print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
                          hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                          samples=reference.size(-1), channels=reference.size(0),
                          cpu_threads=torch.get_num_threads(), repeats=repeats)), flush=True)
    for size in sizes:
        references = torch.stack([reference.roll(i * 13, -1) for i in range(size)])
        tests = torch.stack([test.roll(i * 13, -1) for i in range(size)])
        if device.type == "cuda":
            seconds, _ = measure(device, repeats, lambda: (references.to(device), tests.to(device)))
            print(json.dumps(dict(batch=size, host_to_device_seconds=seconds)), flush=True)
        refs, clips = references.to(device), tests.to(device)
        for backward in (False, True):
            def evaluate(method, chunk):
                x = clips.detach().requires_grad_(backward)
                with torch.set_grad_enabled(backward):
                    if method == "batch":
                        value = score_batch(refs, x, chunk_frames=chunk).raw
                    elif method == "serial_batch1":
                        value = torch.cat([score_batch(r[None], t[None], chunk_frames=chunk).raw
                                           for r, t in zip(refs, x, strict=True)])
                    else:
                        value = torch.stack([score(r, t).raw for r, t in zip(refs, x, strict=True)])
                    if backward:
                        value.sum().backward()
                return value.detach(), x.grad

            methods = [(method, chunk) for chunk in chunks for method in ("serial_batch1", "batch")]
            if device.type == "cpu":
                methods.insert(0, ("historical_cpu", None))
            for method, chunk in methods:
                def run():
                    return evaluate(method, chunk)

                values, grads = run()
                if not values.isfinite().all() or (backward and (grads is None or not grads.isfinite().all())):
                    raise ValueError(f"Nonfinite score or gradient for {size=} {method=} {chunk=}")
                del values, grads
                seconds, peak = measure(device, repeats, run)
                print(json.dumps(dict(batch=size, method=method, chunk_frames=chunk, backward=backward,
                                      median_seconds=seconds, clips_per_second=size / seconds,
                                      peak_allocated_bytes=peak)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--chunks", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.sizes + args.chunks + [args.repeats]) < 1:
        parser.error("sizes, chunks and repeats must be positive")
    torch.set_num_threads(1)
    benchmark(torch.device(args.device), args.sizes, args.chunks, args.repeats)

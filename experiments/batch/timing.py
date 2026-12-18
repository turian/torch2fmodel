"""Time fixed-length waveforms with an installed scorer and PYTHONPATH=experiments/first-slice."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import zipfile

import torch
import torch2fmodel

from waveform.gradient import load_pair
from torch2fmodel.batch import score_batch
from torch2fmodel.waveform import score


def cpu_model():
    if sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text().splitlines():
                label, _, value = line.partition(":")
                if label.strip() == "model name":
                    return value.strip()
    return platform.processor() or None


def cuda_driver():
    # nvidia-smi reports the host driver, independent of CUDA_VISIBLE_DEVICES order.
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                                 "--format=csv,noheader"], capture_output=True,
                                text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    versions = set(result.stdout.split())
    return versions.pop() if len(versions) == 1 else None


def wheel_digest(wheel):
    if wheel is None:
        return None
    root = Path(torch2fmodel.__file__).resolve().parent
    sources = {p.relative_to(root.parent).as_posix(): p for p in root.rglob("*.py")}
    archive_bytes = Path(wheel).read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        names = [name for name in archive.namelist()
                 if name.startswith("torch2fmodel/") and name.endswith(".py")]
        if sorted(names) != sorted(sources) or any(
            sources[name].read_bytes() != archive.read(name) for name in names
        ):
            raise ValueError("Wheel Python sources differ from the imported torch2fmodel")
    return hashlib.sha256(archive_bytes).hexdigest()


def tensor_digest(value):
    # load_pair requires little endian. Hash the actual channel-major operands
    # in bounded chunks without requiring NumPy in the installed environment.
    h = hashlib.sha256()
    for part in value.contiguous().view(torch.uint8).flatten().split(64 * 1024):
        h.update(bytes(part.tolist()))
    return h.hexdigest()


def peak_rss_bytes():
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else 1024 * peak
    return None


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
    return durations, peak


def benchmark(device, sizes, chunks, repeats, *, wheel=None):
    reference, test = load_pair()
    cuda = device.type == "cuda"
    lane_roll_samples = 13
    quota = Path("/sys/fs/cgroup/cpu.max")
    print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
                          python=platform.python_version(), system=platform.system(),
                          architecture=platform.machine(), cpu_model=cpu_model(),
                          logical_cpus=os.cpu_count(), cpu_threads=torch.get_num_threads(),
                          cpu_interop_threads=torch.get_num_interop_threads(),
                          cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                          cgroup_root_cpu_max=quota.read_text().strip() if quota.is_file() else None,
                          hardware=torch.cuda.get_device_name(device) if cuda else "cpu",
                          gpu_driver=cuda_driver() if cuda else None,
                          gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory if cuda else None,
                          host_exclusivity="unverified", wheel_sha256=wheel_digest(wheel),
                          samples=reference.size(-1), channels=reference.size(0), sample_rate=48000,
                          reference_dtype=str(reference.dtype), test_dtype=str(test.dtype),
                          reference_sha256=tensor_digest(reference), test_sha256=tensor_digest(test),
                          lane_roll_samples=lane_roll_samples, repeats=repeats, warmups=1, score_preflight_calls=1, timer="perf_counter",
                          synchronize_after_each=cuda)), flush=True)
    for size in sizes:
        references = torch.stack([reference.roll(i * lane_roll_samples, -1) for i in range(size)])
        tests = torch.stack([test.roll(i * lane_roll_samples, -1) for i in range(size)])
        if device.type == "cuda":
            durations, _ = measure(device, repeats, lambda: (references.to(device), tests.to(device)))
            print(json.dumps(dict(batch=size, host_to_device_seconds=statistics.median(durations),
                                  host_to_device_samples_seconds=durations)), flush=True)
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
                durations, peak = measure(device, repeats, run)
                seconds = statistics.median(durations)
                print(json.dumps(dict(batch=size, method=method, chunk_frames=chunk, backward=backward,
                                      median_seconds=seconds, clips_per_second=size / seconds,
                                      samples_seconds=durations, peak_allocated_bytes=peak,
                                      process_lifetime_peak_rss_bytes=peak_rss_bytes())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--chunks", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--wheel", type=Path, help="Hash this archive after comparing its Python sources to the imported scorer")
    args = parser.parse_args()
    if min(args.sizes + args.chunks + [args.repeats]) < 1:
        parser.error("sizes, chunks and repeats must be positive")
    torch.set_num_threads(1)
    benchmark(torch.device(args.device), args.sizes, args.chunks, args.repeats, wheel=args.wheel)

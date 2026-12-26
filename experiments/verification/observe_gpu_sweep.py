"""Measure one installed wheel on the CPU and one CUDA device.

verify2fmodel pins this file, supplies every input and judges the record. We
print what the wheel returned and hold no expected value or tolerance.

Usage: python -I observe_gpu_sweep.py WHEEL < inputs
Standard input holds little-endian float32 triples of one-second 48 kHz
signals: reference, degraded and the direction for the gradient.
"""
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import sysconfig
from zipfile import ZipFile

import torch

SAMPLES = 48_000


def installed_wheel(wheel, site):
    """Return the wheel digest after comparing every installed file with it."""
    with ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.startswith("torch2fmodel/") and not n.endswith("/")]
        actual = [p.relative_to(site).as_posix() for p in (site / "torch2fmodel").rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts]
        if not names or sorted(names) != sorted(actual):
            raise RuntimeError("wheel and installed package inventories differ")
        for name in names:
            if archive.read(name) != (site / name).read_bytes():
                raise RuntimeError(f"wheel and installed file differ at {name}")
    return sha256(wheel.read_bytes()).hexdigest()


def measure(waves):
    """Score (cases, 3, samples) one case at a time, then as a reversed batch."""
    from torch2fmodel import two_f_model_details

    def call(reference, degraded, direction):
        degraded = degraded.clone().requires_grad_()
        out = two_f_model_details(reference=reference, degraded=degraded)
        (gradient,) = torch.autograd.grad(out.raw.sum(), degraded)
        columns = {name: getattr(out, name).detach().reshape(-1).tolist()
                   for name in ("raw", "clipped", "avg_mod_diff_1b", "adb_b", "active_frames")}
        columns["slope"] = (gradient.double() * direction).sum(-1).reshape(-1).tolist()
        rows = [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]
        return str(out.raw.device), rows

    singles = [call(*case) for case in waves]
    device, batch = call(*waves.flip(0).unbind(1))
    return {
        "device": device,
        "single": [row for _, rows in singles for row in rows],
        "reversed_batch": batch,
    }


def nvrtc_mapped():
    return "libnvrtc" in Path("/proc/self/maps").read_text()


def observe(wheel, raw):
    site = Path(sysconfig.get_path("purelib")).resolve()
    wheel_hash = installed_wheel(wheel, site)
    import torch2fmodel

    if Path(torch2fmodel.__file__).resolve() != site / "torch2fmodel/__init__.py":
        raise RuntimeError("torch2fmodel must be imported from the installation")
    waves = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(-1, 3, SAMPLES)
    device = torch.cuda.current_device()
    gpu_waves = waves.cuda(device)
    before = nvrtc_mapped()
    torch.cuda.reset_peak_memory_stats(device)
    held = torch.cuda.memory_allocated(device)
    gpu = measure(gpu_waves)
    peak = torch.cuda.max_memory_allocated(device) - held
    after = nvrtc_mapped()
    properties = torch.cuda.get_device_properties(device)
    return {
        "schema": "torch2fmodel-gpu-sweep-v1",
        "observer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": sha256(raw).hexdigest(),
        "wheel_sha256": wheel_hash,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "gpu_bytes": properties.total_memory,
        "nvrtc_mapped": {"before_scoring": before, "after_scoring": after},
        "gpu_peak_bytes": peak,
        "cpu": measure(waves),
        "gpu": gpu,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated or sys.byteorder != "little":
        raise SystemExit("usage on little-endian hosts: python -I observe_gpu_sweep.py WHEEL < inputs")
    torch.set_num_threads(1)
    print(json.dumps(observe(Path(sys.argv[1]), sys.stdin.buffer.read()), allow_nan=False, sort_keys=True))

# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Compact Modal L4 CUDA audit for torch2fmodel.

Runs outside the installed torch2fmodel package. Without ``--run``, host mode
only stages the requested commit archive and prints the plan without allocating
a GPU. Inside a CUDA environment, ``--worker`` executes the full audit suite:

1. Device-independent constants parity (CPU vs CUDA, strictly 0 ULP, with
   planted 1-ULP and signed-zero negative controls).
2. ``compute-sanitizer --tool initcheck`` under
   ``PYTORCH_NO_CUDA_MEMORY_CACHING=1`` (with planted uninitialized
   ``torch.empty`` negative control; custom-kernel ``memcheck``, ``racecheck``,
   and ``synccheck`` are documented as not applicable because ``torch2fmodel``
   uses pure PyTorch ATen/cuFFT operations with zero custom CUDA kernels).
3. ``torch.use_deterministic_algorithms(True)`` +
   ``torch.utils.deterministic.fill_uninitialized_memory = True`` NaN-fill
   uninitialized-read pass (asserting 0-ULP bitwise match to the default run).
4. Heterogeneous-batch ``0 * NaN`` masked-backward isolation across 200
   heterogeneous CUDA batches (silent, short <0.5 s, sub-boundary -75 dBFS,
   clipped +-1.0, single-silent-channel stereo, and normal clips), verifying
   forward, 1st-order VJP, and 2nd-order HVP against singleton CUDA calls.
5. ``TwoFModel`` CUDA lifecycle and dtype-cast hardening verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

# pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime, Python 3.12, CUDA 13.0.3.
IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
PACKAGES = (
    "torchmetrics==1.9.0",
    "packaging==26.4",
    "uv-build==0.13.8",
)
RATE = 48_000


def _full_commit(revision: str) -> str:
    repo = Path(__file__).resolve().parents[1]
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError(f"Expected a 40-character commit SHA, got {sha!r}")
    return sha


def stage(commit: str, directory: Path) -> Path:
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Supply a full 40-character lowercase commit")
    archive = directory / "source.tar.gz"
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(archive), commit],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    return archive


def modal_run(args: argparse.Namespace, archive: Path) -> int:
    import modal

    image = (
        modal.Image.from_registry(IMAGE)
        .env({"PIP_BREAK_SYSTEM_PACKAGES": "1", "DEBIAN_FRONTEND": "noninteractive"})
        .run_commands(
            "set -eu; "
            "apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && "
            "curl -fsSL --proto =https -o /tmp/cuda-keyring.deb "
            "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && "
            "dpkg -i /tmp/cuda-keyring.deb && rm -f /tmp/cuda-keyring.deb && "
            "apt-get update && apt-get install -y --no-install-recommends cuda-sanitizer-13-0 && "
            "ln -sf /usr/local/cuda-13.0/bin/compute-sanitizer /usr/local/bin/compute-sanitizer && "
            "rm -rf /var/lib/apt/lists/*"
        )
        .pip_install(*PACKAGES)
        .add_local_file(archive, remote_path="/inputs/source.tar.gz")
    )
    app = modal.App("torch2fmodel-cuda-audit")
    worker_flags = ["--worker", "--batches", str(args.batches)]

    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create(
            "sleep",
            str(args.timeout),
            app=app,
            image=image,
            gpu=args.gpu,
            cpu=(4, 4),
            memory=(16384, 16384),
            timeout=args.timeout,
        )
        try:
            print(
                f"CUDA_AUDIT_MODAL app={app.app_id} sandbox={sandbox.object_id} "
                f"modal={modal.__version__} gpu={args.gpu} image={IMAGE} commit={args.commit}",
                flush=True,
            )
            script = (
                "set -eu; exec 2>&1; "
                "mkdir -p /tmp/repo; cd /tmp/repo; tar xzf /inputs/source.tar.gz; "
                "python -m pip install -q --no-deps --no-build-isolation --no-index -e .; "
                f"exec python -u tools/cuda_audit.py {' '.join(shlex.quote(f) for f in worker_flags)}"
            )
            process = sandbox.exec("sh", "-c", script)
            for line in process.stdout:
                print(line, end="", flush=True)
            return process.wait()
        finally:
            sandbox.terminate()


def _run_initcheck_control_child() -> int:
    import torch

    assert torch.cuda.is_available(), "CUDA required for initcheck control"
    # PYTORCH_NO_CUDA_MEMORY_CACHING=1 ensures torch.empty calls cudaMalloc directly.
    uninit = torch.empty(16, dtype=torch.float32, device="cuda")
    out = (uninit + 1.0).sum()
    torch.cuda.synchronize()
    print(f"INITCHECK_CONTROL_SUM {out.item()}", flush=True)
    return 0


def _run_initcheck_workload_child() -> int:
    import torch
    import torch2fmodel as twof

    assert torch.cuda.is_available(), "CUDA required for initcheck workload"
    g = torch.Generator().manual_seed(189)
    n = 8192
    t = torch.arange(n, dtype=torch.float64) / RATE
    normal_ref = (0.2 * torch.sin(2 * math.pi * 600.0 * t) + 0.03 * torch.randn(n, generator=g, dtype=torch.float64))
    normal_ref = (normal_ref.clamp(-1.0, 1.0) * 32768.0).round().clamp(-32768.0, 32767.0) / 32768.0
    normal_pred = (normal_ref + 0.05 * torch.randn(n, generator=g, dtype=torch.float64)).clamp(-1.0, 1.0)

    silent = torch.zeros(n, dtype=torch.float64)
    sub_b = torch.full((n,), 10.0 ** (-75.0 / 20.0), dtype=torch.float64)
    clipped = (normal_ref * 4.0).clamp(-1.0, 1.0)

    # Stereo heterogeneous batch: [normal, silent, sub-boundary, single-silent-channel, clipped]
    target = torch.stack([
        torch.stack((normal_ref, normal_ref * 0.8)),
        torch.stack((silent, silent)),
        torch.stack((sub_b, sub_b)),
        torch.stack((normal_ref, silent)),
        torch.stack((normal_ref, normal_ref)),
    ]).cuda()
    preds = torch.stack([
        torch.stack((normal_pred, normal_pred * 0.85)),
        torch.stack((silent, silent)),
        torch.stack((sub_b * 0.5, sub_b * 0.5)),
        torch.stack((normal_pred, silent)),
        torch.stack((clipped, clipped)),
    ]).cuda().requires_grad_(True)

    scores = twof.two_f_model(preds, target, channel_dim=-2, chunk_frames=3)
    g1, = torch.autograd.grad(scores.sum(), preds, create_graph=True)
    hvp, = torch.autograd.grad((g1 * 0.1).sum(), preds)
    assert torch.isfinite(scores).all().item()
    assert torch.isfinite(g1).all().item()
    assert torch.isfinite(hvp).all().item()

    # Exercise TwoFModel CUDA lifecycle under initcheck.
    metric = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(device="cuda", dtype=torch.bfloat16)
    metric.half()
    val = metric(preds.detach().clone().requires_grad_(True), target)
    val.backward()
    mean = metric.compute()
    assert torch.isfinite(mean).all().item()
    metric.reset()

    torch.cuda.synchronize()
    print(f"INITCHECK_WORKLOAD_OK scores={scores.detach().cpu().tolist()}", flush=True)
    return 0


def _run_sanitizer_initcheck(child_flag: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    cmd = [
        "compute-sanitizer",
        "--tool",
        "initcheck",
        "--error-exitcode=42",
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        child_flag,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    elapsed = round(time.perf_counter() - t0, 3)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    summary_lines = [
        line.strip()
        for line in combined.splitlines()
        if any(
            marker in line
            for marker in (
                "ERROR SUMMARY:",
                "Uninitialized",
                "INITCHECK_CONTROL_SUM",
                "INITCHECK_WORKLOAD_OK",
            )
        )
    ]
    return {
        "returncode": proc.returncode,
        "seconds": elapsed,
        "summary_lines": summary_lines[:12],
        "tail": combined.splitlines()[-20:],
        "full_output": combined,
    }


def _scan_custom_cuda_kernels(package_dir: Path) -> list[str]:
    """Verify torch2fmodel contains zero custom CUDA/NVRTC kernel files."""
    hits: list[str] = []
    for path in sorted(package_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in (".cu", ".cuh", ".ptx", ".cubin"):
            hits.append(str(path.relative_to(package_dir.parent)))
            continue
        if path.suffix == ".py":
            text = path.read_text(encoding="utf-8")
            if "__global__" in text or "nvrtc" in text or "_cuda_load_module" in text:
                hits.append(str(path.relative_to(package_dir.parent)))
    return hits


def _make_heterogeneous_batch(
    batch_idx: int,
    device: Any,
) -> tuple[Any, Any, list[str], int]:
    """Build one seeded heterogeneous CUDA batch packing all 6 corner-case classes."""
    import torch

    g = torch.Generator().manual_seed(40_000 + batch_idx)
    stereo = (batch_idx % 2) == 0
    channels = 2 if stereo else 1
    # Mix short (<0.5 s, i.e., <24,576 samples) and modulation-eligible (>=0.5 s) lengths.
    length_choices = (2048, 4096, 8192, 12288, 16384, 26624, 28672, 32768)
    length = length_choices[batch_idx % len(length_choices)]
    chunk_choices = (1, 3, 7, 16, 64)
    chunk_frames = chunk_choices[batch_idx % len(chunk_choices)]
    # Mix float64 (75%) and float32 (25%) inputs.
    dtype = torch.float32 if (batch_idx % 4 == 3) else torch.float64

    t = torch.arange(length, dtype=torch.float64) / RATE

    def quantize_ref(x: Any) -> Any:
        return (x.clamp(-1.0, 1.0) * 32768.0).round().clamp(-32768.0, 32767.0) / 32768.0

    def normal_wave(freq_base: float, amp: float, dist_scale: float) -> tuple[Any, Any]:
        refs, preds = [], []
        for c in range(channels):
            f1 = freq_base * (1.0 + 0.31 * c)
            f2 = f1 * 2.13
            r = amp * (0.65 * torch.sin(2 * math.pi * f1 * t + 0.5 * c) + 0.35 * torch.sin(2 * math.pi * f2 * t))
            r = quantize_ref(r + 0.025 * torch.randn(length, generator=g, dtype=torch.float64))
            p = (r + dist_scale * torch.randn(length, generator=g, dtype=torch.float64)).clamp(-1.0, 1.0)
            refs.append(r)
            preds.append(p)
        return torch.stack(preds), torch.stack(refs)

    lanes_p, lanes_t, labels = [], [], []

    # 1. Silent (zero retained frames)
    z = torch.zeros((channels, length), dtype=torch.float64)
    lanes_p.append(z)
    lanes_t.append(z)
    labels.append("silent")

    # 2. Sub-boundary (-75 dBFS ~ 1.778e-4, ~5.8 PCM counts, below McGill 5-sample sum > 200 gate)
    sub_amp = 10.0 ** (-75.0 / 20.0)
    sub_t = quantize_ref(sub_amp * torch.sin(2 * math.pi * 1000.0 * t).expand(channels, -1))
    sub_p = (sub_t + 0.5 * sub_amp * torch.randn((channels, length), generator=g, dtype=torch.float64)).clamp(-1.0, 1.0)
    lanes_p.append(sub_p)
    lanes_t.append(sub_t)
    labels.append("sub_boundary_-75dBFS")

    # 3. Short-activity clip (<0.5 s active region inside the batch length)
    short_p, short_t = normal_wave(510.0 + (batch_idx % 7) * 85.0, 0.22, 0.07)
    active_end = min(length, 4096)
    if active_end < length:
        short_t = short_t.clone()
        short_p = short_p.clone()
        short_t[:, active_end:] = 0.0
        short_p[:, active_end:] = 0.0
    lanes_p.append(short_p)
    lanes_t.append(short_t)
    labels.append("short_lt_0.5s")

    # 4. Clipped +-1.0 (hard-clipped predictions hitting exact -1.0 and +1.0 endpoints)
    clip_p, clip_t = normal_wave(370.0 + (batch_idx % 5) * 120.0, 0.35, 0.12)
    clip_p = (clip_p * 3.5).clamp(-1.0, 1.0)
    clip_p[:, 0] = -1.0
    clip_p[:, 1] = 1.0
    lanes_p.append(clip_p)
    lanes_t.append(clip_t)
    labels.append("clipped_pm1")

    # 5. Single-silent-channel stereo (when stereo) or second active normal clip (when mono)
    if stereo:
        sc_p, sc_t = normal_wave(720.0 + (batch_idx % 9) * 60.0, 0.25, 0.08)
        silent_ch = batch_idx % 2
        sc_t = sc_t.clone()
        sc_p = sc_p.clone()
        sc_t[silent_ch] = 0.0
        sc_p[silent_ch] = 0.0
        lanes_p.append(sc_p)
        lanes_t.append(sc_t)
        labels.append("single_silent_channel_stereo")
    else:
        n2_p, n2_t = normal_wave(930.0 + (batch_idx % 6) * 110.0, 0.18, 0.09)
        lanes_p.append(n2_p)
        lanes_t.append(n2_t)
        labels.append("normal_extra")

    # 6. Normal active clip
    norm_p, norm_t = normal_wave(440.0 + (batch_idx % 11) * 75.0, 0.28, 0.06 + 0.02 * (batch_idx % 4))
    lanes_p.append(norm_p)
    lanes_t.append(norm_t)
    labels.append("normal")

    # Deterministic permutation per batch so inactive/active lanes interleave in every order.
    perm = torch.randperm(len(lanes_p), generator=g).tolist()
    preds = torch.stack([lanes_p[i] for i in perm]).to(device=device, dtype=dtype)
    target = torch.stack([lanes_t[i] for i in perm]).to(device=device, dtype=dtype)
    ordered_labels = [labels[i] for i in perm]
    return preds, target, ordered_labels, chunk_frames


def _eval_fwd_vjp_hvp(preds: Any, target: Any, tangent: Any, *, chunk_frames: int):
    import torch
    import torch2fmodel as twof

    x = preds.detach().clone().requires_grad_(True)
    y = twof.two_f_model(x, target, channel_dim=-2, chunk_frames=chunk_frames)
    g1, = torch.autograd.grad(y.sum(), x, create_graph=True)
    hvp, = torch.autograd.grad((g1 * tangent).sum(), x)
    return y.detach(), g1.detach(), hvp.detach()


def _worker_run(args: argparse.Namespace) -> int:
    import torch
    import torch2fmodel as twof

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "tests"))
    from test_cuda_metric import (
        ConstantsParityTests,
        TwoFModelCudaLifecycleTests,
        TwoFModelDtypeHardeningTests,
        bitwise_diff,
        compare_device_constants,
    )

    if not torch.cuda.is_available():
        raise SystemExit("BLOCKED: CUDA device unavailable")

    total_t0 = time.perf_counter()
    device = torch.device("cuda", torch.cuda.current_device())
    cpu = torch.device("cpu")

    san_ver = subprocess.run(
        ["compute-sanitizer", "--version"], capture_output=True, text=True, check=False
    )
    nvsmi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        import torchmetrics

        tm_version = torchmetrics.__version__
    except ImportError as exc:
        tm_version = repr(exc)

    try:
        cpu_isa = torch.backends.cpu.get_cpu_capability()
    except Exception:
        cpu_isa = "unknown"

    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "torchmetrics": tm_version,
        "cpu_isa": cpu_isa,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "nvidia_smi": nvsmi.stdout.strip(),
        "compute_sanitizer": " | ".join(
            line.strip() for line in san_ver.stdout.splitlines() if line.strip()
        ),
    }
    print("CUDA_AUDIT_ENV " + json.dumps(env_info), flush=True)

    sections: dict[str, dict[str, Any]] = {}
    all_ok = True

    def record(name: str, ok: bool, detail: dict[str, Any]) -> None:
        nonlocal all_ok
        if not ok:
            all_ok = False
        payload = {"section": name, "ok": ok, **detail}
        sections[name] = payload
        print("CUDA_AUDIT_SECTION " + json.dumps(payload), flush=True)

    # 1. Device-independent constants parity (strictly 0 ULP, planted negative controls)
    t0 = time.perf_counter()
    # Planted negative controls: 1-ULP f32, 1-ULP f64, and +0.0 vs -0.0.
    base32 = torch.tensor([0.0, 1.0], dtype=torch.float32)
    ulp32 = torch.tensor([0.0, torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()], dtype=torch.float32)
    neg_zero = torch.tensor([-0.0, 1.0], dtype=torch.float32)
    base64 = torch.tensor([1.0], dtype=torch.float64)
    ulp64 = torch.nextafter(base64, torch.tensor([2.0], dtype=torch.float64))
    ctrl_f32 = bitwise_diff(base32, ulp32)
    ctrl_sign = bitwise_diff(base32, neg_zero)
    ctrl_f64 = bitwise_diff(base64, ulp64)
    controls_ok = (
        ctrl_f32 is not None and ctrl_f32["max_ulp"] == 1
        and ctrl_sign is not None and ctrl_sign["first_lhs_hex"] == "0x00000000" and ctrl_sign["first_rhs_hex"] == "0x80000000"
        and ctrl_f64 is not None and ctrl_f64["max_ulp"] == 1
    )

    with torch.no_grad():
        inventory, const_mismatches = compare_device_constants(cpu, device)
    const_ok = controls_ok and len(const_mismatches) == 0
    record(
        "constants_parity",
        const_ok,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "controls_ok": controls_ok,
            "total_constants": len(inventory),
            "matched_0ulp_count": len(inventory) - len(const_mismatches),
            "mismatch_count": len(const_mismatches),
            "mismatches": const_mismatches,
        },
    )

    # 2. compute-sanitizer --tool initcheck under PYTORCH_NO_CUDA_MEMORY_CACHING=1
    t0 = time.perf_counter()
    custom_kernels = _scan_custom_cuda_kernels(repo_root / "torch2fmodel")
    ctrl_res = _run_sanitizer_initcheck("--initcheck-control")
    ctrl_out = ctrl_res["full_output"]
    ctrl_caught = (
        ctrl_res["returncode"] == 42
        and "uninitialized __global__ memory read" in ctrl_out.lower()
        and "ERROR SUMMARY: 0 errors" not in ctrl_out
    )
    work_res = _run_sanitizer_initcheck("--initcheck-workload")
    work_out = work_res["full_output"]
    work_clean = (
        work_res["returncode"] == 0
        and "ERROR SUMMARY: 0 errors" in work_out
        and "INITCHECK_WORKLOAD_OK" in work_out
    )
    initcheck_ok = len(custom_kernels) == 0 and ctrl_caught and work_clean
    record(
        "sanitizer_initcheck",
        initcheck_ok,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "custom_cuda_kernels_in_package": custom_kernels,
            "scope_note": (
                "torch2fmodel uses pure PyTorch ATen/cuFFT ops with zero custom CUDA/NVRTC kernels; "
                "custom-kernel memcheck, racecheck, and synccheck are not applicable."
            ),
            "planted_control": {
                "caught": ctrl_caught,
                "returncode": ctrl_res["returncode"],
                "seconds": ctrl_res["seconds"],
                "summary_lines": ctrl_res["summary_lines"][:6],
            },
            "workload": {
                "clean": work_clean,
                "returncode": work_res["returncode"],
                "seconds": work_res["seconds"],
                "summary_lines": work_res["summary_lines"][:6],
            },
        },
    )

    # 3. Deterministic algorithms + fill_uninitialized_memory=True NaN-fill pass
    t0 = time.perf_counter()
    det_preds, det_target, det_labels, det_chunk = _make_heterogeneous_batch(0, device)
    det_tangent = torch.full_like(det_preds, 0.1)
    base_y, base_g1, base_hvp = _eval_fwd_vjp_hvp(det_preds, det_target, det_tangent, chunk_frames=det_chunk)
    base_m = twof.TwoFModel(channel_dim=-2, chunk_frames=det_chunk).to(device)
    base_m.update(det_preds, det_target)
    base_mean = base_m.compute()

    saved_det = torch.are_deterministic_algorithms_enabled()
    saved_fill = torch.utils.deterministic.fill_uninitialized_memory
    nan_fill_control_ok = False
    det_matches = {}
    det_error = None
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        # Planted control: verify torch.empty actually fills with NaN under fill_uninitialized_memory=True.
        probe_empty = torch.empty(64, dtype=torch.float64, device=device)
        nan_fill_control_ok = bool(torch.isnan(probe_empty).all().item())

        det_y, det_g1, det_hvp = _eval_fwd_vjp_hvp(det_preds, det_target, det_tangent, chunk_frames=det_chunk)
        det_m = twof.TwoFModel(channel_dim=-2, chunk_frames=det_chunk).to(device)
        det_m.update(det_preds, det_target)
        det_mean = det_m.compute()
        det_matches = {
            "forward_bitwise": bitwise_diff(base_y, det_y) is None,
            "vjp_bitwise": bitwise_diff(base_g1, det_g1) is None,
            "hvp_bitwise": bitwise_diff(base_hvp, det_hvp) is None,
            "metric_compute_bitwise": bitwise_diff(base_mean, det_mean) is None,
            "all_finite": bool(
                torch.isfinite(det_y).all().item()
                and torch.isfinite(det_g1).all().item()
                and torch.isfinite(det_hvp).all().item()
                and torch.isfinite(det_mean).all().item()
            ),
        }
    except Exception as exc:  # noqa: BLE001
        det_error = f"{type(exc).__name__}: {exc}"
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = saved_fill
        torch.use_deterministic_algorithms(saved_det)

    det_ok = det_error is None and nan_fill_control_ok and all(det_matches.values())
    record(
        "deterministic_nan_fill",
        det_ok,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "nan_fill_empty_control_ok": nan_fill_control_ok,
            "lanes": det_labels,
            "matches": det_matches,
            "error": det_error,
        },
    )

    # 4. Heterogeneous-batch 0 * NaN masked-backward isolation across 200 CUDA batches
    t0 = time.perf_counter()
    # Planted negative control: IEEE 0.0 * NaN = NaN is live on CUDA.
    zero_times_nan = torch.zeros(1, dtype=torch.float64, device=device) * torch.tensor(
        [float("nan")], dtype=torch.float64, device=device
    )
    ieee_nan_control_ok = bool(torch.isnan(zero_times_nan).all().item())

    num_batches = args.batches
    total_lanes = 0
    inactive_lanes = 0
    nan_or_inf_batches = 0
    max_fwd_abs = 0.0
    max_vjp_abs = 0.0
    max_hvp_abs = 0.0
    class_counts: dict[str, int] = {}
    failures: list[dict[str, Any]] = []

    for b_idx in range(num_batches):
        preds, target, labels, chunk_frames = _make_heterogeneous_batch(b_idx, device)
        g_tan = torch.Generator().manual_seed(90_000 + b_idx)
        tangent = (0.05 * torch.randn(preds.shape, generator=g_tan, dtype=torch.float64)).to(
            device=device, dtype=preds.dtype
        )
        y_b, g1_b, hvp_b = _eval_fwd_vjp_hvp(preds, target, tangent, chunk_frames=chunk_frames)

        batch_finite = bool(
            torch.isfinite(y_b).all().item()
            and torch.isfinite(g1_b).all().item()
            and torch.isfinite(hvp_b).all().item()
        )
        if not batch_finite:
            nan_or_inf_batches += 1
            if len(failures) < 10:
                failures.append({"batch": b_idx, "reason": "nonfinite_batch_output", "labels": labels})
            continue

        is_f32 = preds.dtype == torch.float32
        fwd_atol = 4e-8
        vjp_atol, vjp_rtol = (1e-5, 1e-4) if is_f32 else (1e-9, 1e-6)
        hvp_atol, hvp_rtol = (1e-3, 1e-3) if is_f32 else (1e-7, 1e-5)

        for lane_i, label in enumerate(labels):
            total_lanes += 1
            class_counts[label] = class_counts.get(label, 0) + 1
            y_s, g1_s, hvp_s = _eval_fwd_vjp_hvp(
                preds[lane_i : lane_i + 1],
                target[lane_i : lane_i + 1],
                tangent[lane_i : lane_i + 1],
                chunk_frames=chunk_frames,
            )

            fwd_err = (y_b[lane_i] - y_s[0]).abs().item()
            vjp_err = (g1_b[lane_i] - g1_s[0]).abs().max().item()
            hvp_err = (hvp_b[lane_i] - hvp_s[0]).abs().max().item()
            max_fwd_abs = max(max_fwd_abs, fwd_err)
            max_vjp_abs = max(max_vjp_abs, vjp_err)
            max_hvp_abs = max(max_hvp_abs, hvp_err)

            if label in ("silent", "sub_boundary_-75dBFS"):
                inactive_lanes += 1
                if (
                    y_b[lane_i].item() != 100.0
                    or g1_b[lane_i].abs().max().item() != 0.0
                    or hvp_b[lane_i].abs().max().item() != 0.0
                ):
                    if len(failures) < 10:
                        failures.append({
                            "batch": b_idx,
                            "lane": lane_i,
                            "label": label,
                            "reason": "inactive_lane_bleed",
                            "score": y_b[lane_i].item(),
                            "vjp_max": g1_b[lane_i].abs().max().item(),
                            "hvp_max": hvp_b[lane_i].abs().max().item(),
                        })

            fwd_ok = fwd_err <= fwd_atol
            vjp_ok = bool(torch.allclose(g1_b[lane_i], g1_s[0], atol=vjp_atol, rtol=vjp_rtol))
            hvp_ok = bool(torch.allclose(hvp_b[lane_i], hvp_s[0], atol=hvp_atol, rtol=hvp_rtol))
            if not (fwd_ok and vjp_ok and hvp_ok):
                if len(failures) < 10:
                    failures.append({
                        "batch": b_idx,
                        "lane": lane_i,
                        "label": label,
                        "dtype": str(preds.dtype),
                        "chunk_frames": chunk_frames,
                        "fwd_err": fwd_err,
                        "vjp_err": vjp_err,
                        "hvp_err": hvp_err,
                        "vjp_scale": g1_s[0].abs().max().item(),
                        "hvp_scale": hvp_s[0].abs().max().item(),
                    })

    het_ok = ieee_nan_control_ok and nan_or_inf_batches == 0 and len(failures) == 0
    record(
        "heterogeneous_200_batches",
        het_ok,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "ieee_nan_control_ok": ieee_nan_control_ok,
            "batches": num_batches,
            "total_lanes": total_lanes,
            "inactive_lanes": inactive_lanes,
            "class_counts": class_counts,
            "nan_or_inf_batches": nan_or_inf_batches,
            "max_fwd_abs": max_fwd_abs,
            "max_vjp_abs": max_vjp_abs,
            "max_hvp_abs": max_hvp_abs,
            "failure_count": len(failures),
            "failures": failures,
        },
    )

    # 5. TwoFModel CUDA full lifecycle + dtype-cast hardening unittest suite
    t0 = time.perf_counter()
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TwoFModelDtypeHardeningTests),
        loader.loadTestsFromTestCase(TwoFModelCudaLifecycleTests),
        loader.loadTestsFromName(
            "test_constants_inventory_is_complete_and_deterministic_on_cpu", ConstantsParityTests
        ),
        loader.loadTestsFromName(
            "test_bitwise_comparator_catches_one_ulp_and_signed_zero", ConstantsParityTests
        ),
    ])
    result = unittest.TestResult()
    suite.run(result)
    metric_ok = result.wasSuccessful() and result.testsRun > 0
    record(
        "two_f_model_cuda_lifecycle",
        metric_ok,
        {
            "seconds": round(time.perf_counter() - t0, 3),
            "tests_run": result.testsRun,
            "failures": [f"{t}: {tb.splitlines()[-1]}" for t, tb in result.failures],
            "errors": [f"{t}: {tb.splitlines()[-1]}" for t, tb in result.errors],
            "skipped": [f"{t}: {reason}" for t, reason in result.skipped],
        },
    )

    total_seconds = round(time.perf_counter() - total_t0, 3)
    summary = {
        "all_ok": all_ok,
        "total_seconds": total_seconds,
        "section_results": {name: sec["ok"] for name, sec in sections.items()},
    }
    print("CUDA_AUDIT_SUMMARY " + json.dumps(summary), flush=True)
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default="HEAD", help="Git revision to stage for Modal host mode")
    parser.add_argument("--gpu", default="L4", help="Modal GPU SKU (default: L4)")
    parser.add_argument("--timeout", type=int, default=600, help="Modal sandbox timeout in seconds")
    parser.add_argument("--batches", type=int, default=200, help="Number of heterogeneous CUDA batches")
    parser.add_argument("--run", action="store_true", help="Allocate a metered Modal GPU sandbox")
    parser.add_argument("--worker", action="store_true", help="Execute directly inside a CUDA environment")
    parser.add_argument("--initcheck-control", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--initcheck-workload", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.initcheck_control:
        return _run_initcheck_control_child()
    if args.initcheck_workload:
        return _run_initcheck_workload_child()
    if args.worker:
        return _worker_run(args)

    args.commit = _full_commit(args.commit)
    with tempfile.TemporaryDirectory() as tmp:
        archive = stage(args.commit, Path(tmp))
        plan = {
            "mode": "modal_run" if args.run else "dry_run",
            "commit": args.commit,
            "archive_bytes": archive.stat().st_size,
            "gpu": args.gpu,
            "image": IMAGE,
            "batches": args.batches,
            "sections": [
                "constants_parity",
                "sanitizer_initcheck",
                "deterministic_nan_fill",
                "heterogeneous_200_batches",
                "two_f_model_cuda_lifecycle",
            ],
        }
        print("CUDA_AUDIT_PLAN " + json.dumps(plan), flush=True)
        if not args.run:
            return 0
        return modal_run(args, archive)


if __name__ == "__main__":
    raise SystemExit(main())

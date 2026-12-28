# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Systematic multi-GPU correctness audit harness and Modal L4:2 launcher for torch2fmodel.

Implements Pre-release P0.1-P0.6 of https://github.com/turian/torch2fmodel/issues/442
and the multi-version minimal PyTorch-only torch.ldexp reproducer for
https://github.com/turian/torch2fmodel/issues/435.

Modes:
  run           Execute P0 cells locally on a >=2-GPU CUDA machine (isolating
                IMA-capable cells in fresh subprocesses with strict timeouts).
  modal         Stage a Git commit into a digest-pinned Modal L4:2 sandbox and
                run the requested audit cells. Use --dry-run to inspect staging.
  ldexp-repro   Run the PyTorch-only reproducer across versions.
  _cell         Internal worker entrypoint for isolated subprocess cells.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

# Pinned container images (>= 14 days old as of 2026-12-18).
PINNED_IMAGES: dict[str, dict[str, str]] = {
    "2.13.0+cu126": {
        "image": "pytorch/pytorch@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4",
        "label": "2.13.0-cuda12.6-cudnn9-runtime",
    },
    "2.14.1+cu130": {
        "image": "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44",
        "label": "2.14.1-cuda13.0-cudnn9-runtime",
    },
    "2.15.0+cu132": {
        "image": "pytorch/pytorch@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5",
        "label": "2.15.0-cuda13.2-cudnn9-runtime",
    },
}
DEFAULT_IMAGE_KEY = "2.14.1+cu130"
PACKAGES = ("torchmetrics==1.9.0", "uv-build==0.13.13", "packaging==26.4")

# Approximate Modal L4 GPU list rate (US$/GPU-second, rounded up in reporting).
L4_USD_PER_GPU_SEC = 0.000222
# Spend bound for one Modal allocation.
MAX_TIMEOUT = 900
ALL_CELLS = ("P0.1", "P0.2", "P0.3", "P0.4", "P0.5", "P0.6")
RATE = 48_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _raw_bits(tensor):
    import torch

    flat = tensor.detach().cpu().contiguous().reshape(-1)
    if flat.is_complex():
        flat = torch.view_as_real(flat).contiguous().reshape(-1)
    size = flat.element_size()
    if size == 8:
        return flat.view(torch.uint64)
    if size == 4:
        return flat.view(torch.uint32)
    if size == 2:
        return flat.view(torch.uint16)
    if size == 1:
        return flat.view(torch.uint8)
    raise TypeError(f"Unsupported element size {size} for {tensor.dtype}")


def _assert_bitwise_equal(lhs, rhs, label: str, *, require_finite: bool = True) -> None:
    import torch

    if lhs.dtype != rhs.dtype:
        raise AssertionError(f"{label}: dtype mismatch {lhs.dtype} vs {rhs.dtype}")
    if lhs.shape != rhs.shape:
        raise AssertionError(f"{label}: shape mismatch {lhs.shape} vs {rhs.shape}")
    if require_finite and (lhs.is_floating_point() or lhs.is_complex()):
        if not (torch.isfinite(lhs).all().item() and torch.isfinite(rhs).all().item()):
            raise AssertionError(f"{label}: non-finite value in bitwise comparison")
    lhs_bits = _raw_bits(lhs)
    rhs_bits = _raw_bits(rhs)
    diff = lhs_bits != rhs_bits
    if diff.any().item():
        idx = int(diff.nonzero(as_tuple=False)[0].item())
        raise AssertionError(
            f"{label}: bitwise mismatch at flat index {idx} "
            f"(lhs=0x{int(lhs_bits[idx].item()):x}, rhs=0x{int(rhs_bits[idx].item()):x})"
        )


def _assert_finite_close(observed: float, expected: float, *, tol: float, label: str) -> None:
    """Assert finite numeric agreement within tolerance; never let NaN/Inf pass silently."""
    if not isinstance(observed, (int, float)) or isinstance(observed, bool):
        raise AssertionError(f"{label}: expected finite numeric observed value, got {observed!r}")
    if not isinstance(expected, (int, float)) or isinstance(expected, bool):
        raise AssertionError(f"{label}: expected finite numeric expected value, got {expected!r}")
    if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not math.isfinite(tol) or tol < 0.0:
        raise AssertionError(f"{label}: invalid tolerance {tol!r}")
    if not math.isfinite(observed) or not math.isfinite(expected):
        raise AssertionError(
            f"{label}: non-finite value (observed={observed!r}, expected={expected!r})"
        )
    diff = abs(float(observed) - float(expected))
    if not math.isfinite(diff) or diff > tol:
        raise AssertionError(
            f"{label}: mismatch {observed!r} vs {expected!r} (abs_diff={diff!r} > tol={tol!r})"
        )


def _max_int64_abs_diff(a, b) -> int:
    """Return exact max(|a - b|) over full int64 tensors without signed 64-bit overflow."""
    import torch

    diff_mask = a != b
    if not diff_mask.any().item():
        return 0
    ad = a[diff_mask]
    bd = b[diff_mask]
    hi = torch.maximum(ad, bd)
    lo = torch.minimum(ad, bd)
    # Exact split: x = 2 * (x >> 1) + (x & 1) for all two's-complement int64 values.
    # Since hi >= lo, (hi >> 1) - (lo >> 1) is in [0, 2^63 - 1], never overflowing int64.
    h_diff = (hi >> 1) - (lo >> 1)
    r_diff = (hi & 1) - (lo & 1)
    max_h = h_diff.max()
    # Because r_diff in {-1, 0, 1}, any element with h_diff <= max_h - 1 has
    # 2 * h_diff + r_diff <= 2 * max_h - 1 <= 2 * max_h + r_diff' for every r_diff' in {-1, 0, 1}.
    max_r = r_diff[h_diff == max_h].max()
    return 2 * int(max_h.item()) + int(max_r.item())


def _max_ulp_diff(lhs, rhs) -> int:
    """Compute exact full-tensor ULP (or integer step) distance across all elements and dtypes."""
    import torch

    if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape:
        raise AssertionError(f"shape/dtype mismatch: {lhs.shape}/{lhs.dtype} vs {rhs.shape}/{rhs.dtype}")
    if lhs.numel() == 0:
        return 0

    lf = lhs.detach().cpu().contiguous().reshape(-1)
    rf = rhs.detach().cpu().contiguous().reshape(-1)
    if lf.is_complex():
        lf = torch.view_as_real(lf).contiguous().reshape(-1)
        rf = torch.view_as_real(rf).contiguous().reshape(-1)

    if lf.is_floating_point():
        if not (torch.isfinite(lf).all().item() and torch.isfinite(rf).all().item()):
            raise ValueError(f"Non-finite values in _max_ulp_diff for dtype {lhs.dtype}")
        if lf.dtype == torch.float64:
            la = lf.view(torch.int64)
            rb = rf.view(torch.int64)
            diff_mask = la != rb
            if not diff_mask.any().item():
                return 0
            la_d = la[diff_mask]
            rb_d = rb[diff_mask]
            # Order-preserving bijection of finite IEEE-754 binary64 into signed int64:
            # non-negative -> [0, 2^63 - 1], negative -> [-2^63, -1] (+0.0 -> 0, -0.0 -> -1).
            oa = torch.where(la_d < 0, (-1) - (la_d & 0x7FFFFFFFFFFFFFFF), la_d)
            ob = torch.where(rb_d < 0, (-1) - (rb_d & 0x7FFFFFFFFFFFFFFF), rb_d)
            return _max_int64_abs_diff(oa, ob)
        if lf.dtype == torch.float32:
            la = lf.view(torch.int32)
            rb = rf.view(torch.int32)
            diff_mask = la != rb
            if not diff_mask.any().item():
                return 0
            u_a = la[diff_mask].to(torch.int64) & 0xFFFFFFFF
            u_b = rb[diff_mask].to(torch.int64) & 0xFFFFFFFF
            sign_mask = 1 << 31
            full_mask = 0xFFFFFFFF
            oa = torch.where((u_a & sign_mask) != 0, (~u_a) & full_mask, u_a | sign_mask)
            ob = torch.where((u_b & sign_mask) != 0, (~u_b) & full_mask, u_b | sign_mask)
            return int((oa - ob).abs().max().item())
        if lf.dtype in (torch.float16, torch.bfloat16):
            la = lf.view(torch.int16)
            rb = rf.view(torch.int16)
            diff_mask = la != rb
            if not diff_mask.any().item():
                return 0
            u_a = la[diff_mask].to(torch.int64) & 0xFFFF
            u_b = rb[diff_mask].to(torch.int64) & 0xFFFF
            sign_mask = 1 << 15
            full_mask = 0xFFFF
            oa = torch.where((u_a & sign_mask) != 0, (~u_a) & full_mask, u_a | sign_mask)
            ob = torch.where((u_b & sign_mask) != 0, (~u_b) & full_mask, u_b | sign_mask)
            return int((oa - ob).abs().max().item())
        raise TypeError(f"Unsupported floating dtype for _max_ulp_diff: {lhs.dtype}")

    if lf.dtype == torch.bool:
        return int((lf != rf).any().item())

    if lf.dtype == torch.int64:
        return _max_int64_abs_diff(lf, rf)

    if getattr(torch, "uint64", None) is not None and lf.dtype == torch.uint64:
        sign_bit = torch.tensor(-(1 << 63), dtype=torch.int64)
        oa = torch.bitwise_xor(lf.view(torch.int64), sign_bit)
        ob = torch.bitwise_xor(rf.view(torch.int64), sign_bit)
        return _max_int64_abs_diff(oa, ob)

    if getattr(torch, "uint16", None) is not None and lf.dtype == torch.uint16:
        la = lf.view(torch.int16).to(torch.int64) & 0xFFFF
        rb = rf.view(torch.int16).to(torch.int64) & 0xFFFF
        return int((la - rb).abs().max().item())

    if getattr(torch, "uint32", None) is not None and lf.dtype == torch.uint32:
        la = lf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        rb = rf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        return int((la - rb).abs().max().item())

    small_int_dtypes = (torch.int8, torch.uint8, torch.int16, torch.int32)
    if lf.dtype in small_int_dtypes:
        la = lf.to(torch.int64)
        rb = rf.to(torch.int64)
        diff_mask = la != rb
        if not diff_mask.any().item():
            return 0
        return int((la[diff_mask] - rb[diff_mask]).abs().max().item())

    raise TypeError(f"Unsupported dtype for _max_ulp_diff: {lhs.dtype}")


def _alloc_count(device_index: int) -> int:
    import torch

    stats = torch.cuda.memory_stats(device_index)
    return int(stats.get("allocation.all.allocated", 0))


def _cuda_cache_tables() -> tuple[tuple[str, Any], ...]:
    from torch2fmodel import batch, excitation, power, temporal

    return (
        ("noise_weight", batch._noise_weight_cuda),
        ("spread_lower", excitation._spread_lower_cuda),
        ("basic_upper_base", excitation._basic_upper_base_cuda),
        ("excitation_constants", excitation._excitation_constants_cuda),
        ("calibrated_window", power._calibrated_window_cuda),
        ("basic_retention", temporal._basic_retention_cuda),
    )


def _pinned_entry_count(cache: Any) -> int:
    lock = getattr(cache, "_lock", None)
    if lock is not None:
        with lock:
            return len(getattr(cache, "_pinned", ()))
    return len(getattr(cache, "_pinned", ()))


def _cuda_cache_state_snapshot(tables: tuple[tuple[str, Any], ...] | None = None) -> dict[str, dict[str, int]]:
    """Capture both resident GPU cache sizes and retained pinned CPU copy counts."""
    entries = _cuda_cache_tables() if tables is None else tables
    return {
        "gpu_entries": {name: int(cache.cache_info().currsize) for name, cache in entries},
        "pinned_entries": {name: _pinned_entry_count(cache) for name, cache in entries},
    }


def _classify_cuda_cache_state(snapshot: dict[str, dict[str, int]]) -> str:
    """Classify cache state into 'process-cold', 'warm-pinned / cold-CUDA', 'fully warm', or 'mixed'."""
    gpu_counts = list(snapshot["gpu_entries"].values())
    pinned_counts = list(snapshot["pinned_entries"].values())
    if not gpu_counts or len(gpu_counts) != len(pinned_counts):
        raise ValueError(f"Invalid CUDA cache snapshot: {snapshot!r}")
    all_gpu_zero = all(v == 0 for v in gpu_counts)
    all_gpu_warm = all(v > 0 for v in gpu_counts)
    all_pinned_zero = all(v == 0 for v in pinned_counts)
    all_pinned_warm = all(v > 0 for v in pinned_counts)
    if all_gpu_zero and all_pinned_zero:
        return "process-cold"
    if all_gpu_zero and all_pinned_warm:
        return "warm-pinned / cold-CUDA"
    if all_gpu_warm and all_pinned_warm:
        return "fully warm"
    return "mixed"


def _clear_all_cuda_caches() -> None:
    for _, fn in _cuda_cache_tables():
        fn.cache_clear()


def _make_non_saturated_pcm_batch(*, stereo: bool = True, length: int = 32_768, seed: int = 4420):
    """Deterministic [B=3, C, T] PCM16/float64 batch with active + silent lanes."""
    import torch

    g = torch.Generator().manual_seed(seed + int(stereo))
    channels = 2 if stereo else 1
    t = torch.arange(length, dtype=torch.float64) / RATE

    def quantize(x):
        return (x.clamp(-1.0, 1.0) * 32768.0).round().clamp(-32768.0, 32767.0).to(torch.int16)

    refs, tests = [], []
    # Lane 0: active harmonic signal with moderate distortion.
    ch_r0, ch_t0 = [], []
    for c in range(channels):
        f = 440.0 * (1.0 + 0.35 * c)
        r_norm = 0.25 * torch.sin(2 * math.pi * f * t + 0.4 * c) + 0.12 * torch.sin(
            2 * math.pi * (2.3 * f) * t
        )
        r_i16 = quantize(r_norm + 0.03 * torch.randn(length, generator=g, dtype=torch.float64))
        t_f64 = (
            r_i16.double()
            + 650.0 * torch.sin(2 * math.pi * (1.7 * f) * t)
            + 300.0 * torch.randn(length, generator=g, dtype=torch.float64)
        ).clamp(-32768.0, 32767.0)
        ch_r0.append(r_i16)
        ch_t0.append(t_f64)
    refs.append(torch.stack(ch_r0))
    tests.append(torch.stack(ch_t0))

    # Lane 1: completely silent lane.
    refs.append(torch.zeros((channels, length), dtype=torch.int16))
    tests.append(torch.zeros((channels, length), dtype=torch.float64))

    # Lane 2: active multi-tone with stronger distortion in the second half.
    ch_r2, ch_t2 = [], []
    for c in range(channels):
        f = 780.0 * (1.0 + 0.25 * c)
        r_norm = 0.30 * torch.sin(2 * math.pi * f * t) + 0.15 * torch.cos(
            2 * math.pi * (1.5 * f) * t
        )
        r_i16 = quantize(r_norm + 0.02 * torch.randn(length, generator=g, dtype=torch.float64))
        t_f64 = r_i16.double().clone()
        t_f64[length // 2 :] = (
            t_f64[length // 2 :] * 0.72
            + 900.0 * torch.randn(length - length // 2, generator=g, dtype=torch.float64)
        ).clamp(-32768.0, 32767.0)
        ch_r2.append(r_i16)
        ch_t2.append(t_f64)
    refs.append(torch.stack(ch_r2))
    tests.append(torch.stack(ch_t2))

    return torch.stack(refs), torch.stack(tests)


def _make_distinct_norm_examples(count: int = 4, *, length: int = 32_768, seed: int = 4429):
    """Build `count` normalized stereo (preds, target) pairs with distinct non-saturated scores."""
    import torch

    g = torch.Generator().manual_seed(seed)
    t = torch.arange(length, dtype=torch.float64) / RATE
    preds_list, target_list = [], []
    distortions = [250.0, 900.0, 1800.0, 3200.0, 500.0, 1400.0]
    for i in range(count):
        amp_d = distortions[i % len(distortions)]
        ch_p, ch_t = [], []
        for c in range(2):
            f = (360.0 + 110.0 * i) * (1.0 + 0.3 * c)
            base = 0.28 * torch.sin(2 * math.pi * f * t + 0.5 * c) + 0.11 * torch.cos(
                2 * math.pi * (2.1 * f) * t
            )
            r_i16 = (
                ((base + 0.02 * torch.randn(length, generator=g, dtype=torch.float64)).clamp(-1.0, 1.0) * 32768.0)
                .round()
                .clamp(-32768.0, 32767.0)
                .to(torch.int16)
            )
            tgt = r_i16.double() / 32768.0
            prd = (
                (
                    r_i16.double()
                    + amp_d * torch.sin(2 * math.pi * (1.63 * f) * t)
                    + (0.4 * amp_d) * torch.randn(length, generator=g, dtype=torch.float64)
                )
                .clamp(-32768.0, 32767.0)
                / 32768.0
            )
            ch_t.append(tgt)
            ch_p.append(prd)
        target_list.append(torch.stack(ch_t))
        preds_list.append(torch.stack(ch_p))
    return torch.stack(preds_list), torch.stack(target_list)


def check_preflight() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PREFLIGHT FAILED: CUDA is not available")
    count = torch.cuda.device_count()
    if count < 2:
        raise RuntimeError(f"PREFLIGHT FAILED: expected >= 2 CUDA devices, got {count}")
    devices = []
    uuids = set()
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        uuid = str(getattr(props, "uuid", ""))
        if not uuid:
            raise RuntimeError(f"PREFLIGHT FAILED: missing UUID for cuda:{idx}")
        uuids.add(uuid)
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "cc": f"{props.major}.{props.minor}",
                "total_memory_mib": props.total_memory // (1024 * 1024),
                "uuid": uuid,
            }
        )
    if len(uuids) < 2:
        raise RuntimeError(f"PREFLIGHT FAILED: GPU UUIDs are not distinct: {devices}")

    driver = "unknown"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        driver = out.strip().splitlines()[0].strip()
    except Exception:
        pass

    info = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": driver,
        "device_count": count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": devices,
    }
    print("PREFLIGHT " + json.dumps(info, sort_keys=True), flush=True)
    return info


# ---------------------------------------------------------------------------
# P0.1: D0-D4 Device-Context Differential Sweep (Forward, VJP, HVP)
# ---------------------------------------------------------------------------


def _hvp_witness(first, repeat) -> dict[str, Any]:
    """Preserve the first and largest binary64 differences, including sign and scale."""
    import torch

    if first.shape != repeat.shape or first.dtype != torch.float64 or repeat.dtype != torch.float64:
        raise ValueError("Expected matching binary64 HVPs")
    a = first.detach().cpu().contiguous().view(torch.int64).flatten()
    b = repeat.detach().cpu().contiguous().view(torch.int64).flatten()
    indices = (a != b).nonzero().flatten().tolist()
    if not indices:
        return {"changed": 0}

    def ordered(bits: int) -> int:
        return bits if bits >= 0 else -1 - (bits & 0x7fffffffffffffff)

    def distance(i: int) -> int:
        return abs(ordered(int(a[i])) - ordered(int(b[i])))

    def row(i: int) -> dict[str, Any]:
        x, y = float(a[i].view(torch.float64)), float(b[i].view(torch.float64))
        return {"flat_index": i, "ulps": distance(i), "first": x.hex(), "repeat": y.hex(), "abs": abs(x - y)}

    return {"changed": len(indices), "first_change": row(indices[0]), "peak": row(max(indices, key=distance))}


def run_p0_1() -> dict[str, Any]:
    import torch
    import torch2fmodel as twof
    from torch2fmodel import batch as _twof_batch, score as _twof_score
    from torch2fmodel import modulation, reducers

    preflight = check_preflight()
    has_tm = importlib.util.find_spec("torchmetrics") is not None
    ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=True, length=32_768, seed=4421)
    target_cpu = ref_cpu.double() / 32768.0
    preds_cpu = (tst_cpu / 32768.0).clamp(-1.0, 1.0)
    g_tan = torch.Generator().manual_seed(4422)
    tan_tst_cpu = 0.05 * torch.randn(tst_cpu.shape, generator=g_tan, dtype=torch.float64)
    tan_prd_cpu = 0.02 * torch.randn(preds_cpu.shape, generator=g_tan, dtype=torch.float64)

    # Warm up both CUDA contexts and caches once so allocation counters measure
    # only per-call allocations and not one-time CUDA context initialization.
    det_prev = torch.are_deterministic_algorithms_enabled()
    det_enabled = False
    try:
        torch.use_deterministic_algorithms(True)
        # Verify forward + VJP + HVP work deterministically on CUDA.
        with torch.cuda.device(0):
            _r0 = ref_cpu[:1, :, :4096].to("cuda:0")
            _t0 = tst_cpu[:1, :, :4096].to("cuda:0").requires_grad_(True)
            _s0 = _twof_batch.score_batch(_r0, _t0)
            _g0, = torch.autograd.grad(_s0.raw.sum(), _t0, create_graph=True)
            _h0, = torch.autograd.grad(_g0.sum(), _t0)
            torch.cuda.synchronize(0)
        det_enabled = True
    except Exception:
        torch.use_deterministic_algorithms(det_prev)
        det_enabled = False

    for d in (0, 1):
        with torch.cuda.device(d):
            _ = _twof_batch.score_batch(ref_cpu[:1, :, :4096].to(f"cuda:{d}"), tst_cpu[:1, :, :4096].to(f"cuda:{d}"))
            torch.cuda.synchronize(d)

    schedules = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    results: dict[str, Any] = {
        "cell": "P0.1",
        "preflight_uuids": [d["uuid"] for d in preflight["devices"][:2]],
        "deterministic_algorithms": det_enabled,
        "apis_checked": [],
        "schedules_checked": 0,
        "other_gpu_alloc_violations": [],
        "ambient_restore_checked": 0,
        "d4_checked": False,
        "negative_controls": {},
    }

    def _run_api_schedule(api: str, target_idx: int, sched: tuple[int, int, int]):
        dev = torch.device("cuda", target_idx)
        other = 1 - target_idx
        c_fwd, c_vjp, c_hvp = sched

        # Prepare inputs on target_idx while aligned so input transfer is not
        # attributed to the call under test.
        with torch.cuda.device(target_idx):
            ref = ref_cpu.to(dev)
            tst = tst_cpu.to(dev).requires_grad_(True)
            tan_tst = tan_tst_cpu.to(dev)
            tgt = target_cpu.to(dev)
            prd = preds_cpu.to(dev).requires_grad_(True)
            tan_prd = tan_prd_cpu.to(dev)
            feat_mod = torch.tensor([12.5, 48.2, 81.3], dtype=torch.float64, device=dev, requires_grad=True)
            feat_adb = torch.tensor([0.35, -0.15, 0.85], dtype=torch.float64, device=dev, requires_grad=True)
            tan_fm = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64, device=dev)
            tan_fa = torch.tensor([-0.05, 0.15, -0.1], dtype=torch.float64, device=dev)
            w_x = torch.tensor([[1.25, 2.5, 0.75, 3.0], [0.5, 4.0, 1.5, 2.0]], dtype=torch.float64, device=dev, requires_grad=True)
            w_w = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1e-120, 2e-120, 3e-120, 4e-120]], dtype=torch.float64, device=dev, requires_grad=True)
            tan_wx = torch.tensor([[0.1, -0.2, 0.3, -0.1], [0.2, 0.1, -0.3, 0.4]], dtype=torch.float64, device=dev)
            tan_ww = torch.tensor([[0.05, 0.1, -0.05, 0.2], [1e-121, -2e-121, 1e-121, 3e-121]], dtype=torch.float64, device=dev)
            es_t = torch.tensor([0.0, 1e-100, 1.5, 42.0], dtype=torch.float64, device=dev, requires_grad=True)
            tan_es = torch.tensor([0.1, 1e-101, -0.25, 0.5], dtype=torch.float64, device=dev)
            log_tot = torch.tensor([4.0, 6e-120], dtype=torch.float64, device=dev, requires_grad=True)
            tan_lt = torch.tensor([0.5, 1e-121], dtype=torch.float64, device=dev)
            metric = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev) if (api == "TwoFModel" and has_tm) else None
            torch.cuda.synchronize(target_idx)
            torch.cuda.synchronize(other)

        s0_before = torch.cuda.current_stream(0)
        s1_before = torch.cuda.current_stream(1)
        alloc_other_before = _alloc_count(other)

        torch.cuda.set_device(c_fwd)
        if api == "score_batch":
            out = _twof_batch.score_batch(ref, tst, chunk_frames=7)
            fwd_tensors = (out.raw, out.clipped)
            loss = out.raw.sum()
            inp, tan = (tst,), (tan_tst,)
        elif api == "features_batch":
            out = _twof_batch.features_batch(ref, tst, chunk_frames=7)
            fwd_tensors = (out.avg_mod_diff_1b, out.adb_b)
            loss = (out.avg_mod_diff_1b + out.adb_b).sum()
            inp, tan = (tst,), (tan_tst,)
        elif api == "two_f_model":
            out = twof.two_f_model(prd, tgt, channel_dim=-2, chunk_frames=7)
            fwd_tensors = (out,)
            loss = out.sum()
            inp, tan = (prd,), (tan_prd,)
        elif api == "score_from_features":
            out = _twof_score.score_from_features(feat_mod, feat_adb)
            fwd_tensors = (out.raw, out.clipped)
            # Square raw so both avg_mod_diff_1b and linear adb_b have nonzero 2nd derivatives.
            loss = out.raw.square().sum()
            inp, tan = (feat_mod, feat_adb), (tan_fm, tan_fa)
        elif api == "TwoFModel":
            assert metric is not None
            out = metric(prd, tgt)
            comp = metric.compute()
            fwd_tensors = (out, comp)
            loss = out
            inp, tan = (prd,), (tan_prd,)
        elif api == "_SafePow03":
            out = modulation._SafePow03.apply(es_t)
            fwd_tensors = (out,)
            loss = out.sum()
            inp, tan = (es_t,), (tan_es,)
        elif api == "_WeightedChannelMean":
            out = reducers._WeightedChannelMean.apply(w_x, w_w)
            fwd_tensors = (out,)
            loss = out.sum()
            inp, tan = (w_x, w_w), (tan_wx, tan_ww)
        elif api == "_SafeLog10Mean":
            out = reducers._SafeLog10Mean.apply(log_tot, log_tot.detach() / 3.0)
            fwd_tensors = (out,)
            loss = out.sum()
            inp, tan = (log_tot,), (tan_lt,)
        else:
            raise ValueError(api)

        if torch.cuda.current_device() != c_fwd:
            raise AssertionError(f"{api} T={target_idx} sched={sched}: fwd leaked current_device")
        if torch.cuda.current_stream(0) != s0_before or torch.cuda.current_stream(1) != s1_before:
            raise AssertionError(f"{api} T={target_idx} sched={sched}: fwd leaked current_stream")

        # VJP
        torch.cuda.set_device(c_vjp)
        g1 = torch.autograd.grad(loss, inp, create_graph=True)
        if torch.cuda.current_device() != c_vjp:
            raise AssertionError(f"{api} T={target_idx} sched={sched}: vjp leaked current_device")

        # HVP
        torch.cuda.set_device(c_hvp)
        hvp_loss = sum((gi * ti).sum() for gi, ti in zip(g1, tan, strict=True))
        hvp = torch.autograd.grad(hvp_loss, inp)
        if torch.cuda.current_device() != c_hvp:
            raise AssertionError(f"{api} T={target_idx} sched={sched}: hvp leaked current_device")
        if torch.cuda.current_stream(0) != s0_before or torch.cuda.current_stream(1) != s1_before:
            raise AssertionError(f"{api} T={target_idx} sched={sched}: hvp leaked current_stream")

        torch.cuda.synchronize(target_idx)
        torch.cuda.synchronize(other)
        alloc_other_delta = _alloc_count(other) - alloc_other_before
        if alloc_other_delta != 0:
            results["other_gpu_alloc_violations"].append(
                {
                    "api": api,
                    "target": target_idx,
                    "schedule": list(sched),
                    "other_gpu": other,
                    "alloc_delta": alloc_other_delta,
                }
            )

        out_all = tuple(t.detach().clone() for t in (*fwd_tensors, *g1, *hvp))
        for t in out_all:
            if t.device != dev:
                raise AssertionError(f"{api} T={target_idx} sched={sched}: output on {t.device}, expected {dev}")
            if not torch.isfinite(t).all():
                raise AssertionError(f"{api} T={target_idx} sched={sched}: non-finite output")
        return len(fwd_tensors), len(g1), out_all

    api_list = [
        "score_batch",
        "features_batch",
        "two_f_model",
        "score_from_features",
        "_SafePow03",
        "_WeightedChannelMean",
        "_SafeLog10Mean",
    ]
    if has_tm:
        api_list.append("TwoFModel")

    results["hvp_ulp_summary"] = {}
    for api in api_list:
        results["apis_checked"].append(api)
        for target_idx in (0, 1):
            aligned_sched = (target_idx, target_idx, target_idx)
            n_fwd, n_vjp, baseline = _run_api_schedule(api, target_idx, aligned_sched)
            # Non-zero baseline check.
            for k, t in enumerate(baseline):
                if t.abs().max().item() == 0.0:
                    raise AssertionError(f"{api} T={target_idx}: baseline tensor {k} is all zeros!")
            # An aligned repeat measures jitter without identifying its cause.
            _, _, aligned_repeat = _run_api_schedule(api, target_idx, aligned_sched)
            hvp_start = n_fwd + n_vjp
            for k in range(hvp_start):
                _assert_bitwise_equal(
                    baseline[k], aligned_repeat[k], f"P0.1.{api}.T{target_idx}.aligned_repeat.idx{k}"
                )
            repeat_hvp_ulps = max(
                (_max_ulp_diff(baseline[k], aligned_repeat[k]) for k in range(hvp_start, len(baseline))),
                default=0,
            )
            max_shifted_hvp_ulps = 0
            trace = []
            for sched in schedules:
                _, _, cur = _run_api_schedule(api, target_idx, sched)
                for k in range(hvp_start):
                    _assert_bitwise_equal(baseline[k], cur[k], f"P0.1.{api}.T{target_idx}.{sched}.idx{k}")
                for k in range(hvp_start, len(baseline)):
                    ulps = _max_ulp_diff(baseline[k], cur[k])
                    if api == "score_batch":
                        trace.append({
                            "schedule": list(sched),
                            "vs_first": ulps,
                            "vs_repeat": _max_ulp_diff(aligned_repeat[k], cur[k]),
                        })
                    if ulps > max_shifted_hvp_ulps:
                        max_shifted_hvp_ulps = ulps
                    if repeat_hvp_ulps == 0:
                        _assert_bitwise_equal(baseline[k], cur[k], f"P0.1.{api}.T{target_idx}.{sched}.hvp{k}")
                    else:
                        if ulps > max(4, 2 * repeat_hvp_ulps):
                            raise AssertionError(
                                f"P0.1.{api}.T{target_idx}.{sched}.hvp{k}: ulps={ulps} exceeds "
                                f"same-GPU repeat bound (repeat_ulps={repeat_hvp_ulps})"
                            )
                        torch.testing.assert_close(
                            cur[k].cpu(), baseline[k].cpu(), atol=1e-13, rtol=1e-13
                        )
                results["schedules_checked"] += 1
            results["hvp_ulp_summary"][f"{api}.T{target_idx}"] = {
                "same_gpu_repeat_max_ulps": repeat_hvp_ulps,
                "shifted_max_ulps": max_shifted_hvp_ulps,
            }
            if api == "score_batch":
                results["hvp_ulp_summary"][f"{api}.T{target_idx}"].update(
                    aligned_witness=_hvp_witness(baseline[hvp_start], aligned_repeat[hvp_start]),
                    schedules=trace,
                )

    # Separate graph construction from the second backward pass. Run this
    # after the ordinary sweep so the diagnostic cannot warm its baseline.
    results["same_graph_hvp"] = {}
    for d in (0, 1):
        with torch.cuda.device(d):
            ref = ref_cpu.to(f"cuda:{d}")
            tst = tst_cpu.to(f"cuda:{d}").requires_grad_()
            out = _twof_batch.score_batch(ref, tst, chunk_frames=7)
            grad, = torch.autograd.grad(out.raw.sum(), tst, create_graph=True)
            product = (grad * tan_tst_cpu.to(tst.device)).sum()
            first, = torch.autograd.grad(product, tst, retain_graph=True)
            repeat, = torch.autograd.grad(product, tst)
            torch.testing.assert_close(first, repeat, atol=1e-13, rtol=1e-13)
            results["same_graph_hvp"][str(d)] = {
                "ulps": _max_ulp_diff(first, repeat), "witness": _hvp_witness(first, repeat),
            }

    # D3 + error-path ambient current_device / current_stream restoration.
    for target_idx in (0, 1):
        other = 1 - target_idx
        side_other = torch.cuda.Stream(device=other)
        side_target = torch.cuda.Stream(device=target_idx)
        with torch.cuda.stream(side_other), torch.cuda.stream(side_target), torch.cuda.device(other):
            # Error path 1: out-of-range sample in two_f_model
            bad_p = torch.full((1, 1, 2048), 2.0, dtype=torch.float64, device=f"cuda:{target_idx}")
            ok_t = torch.zeros((1, 1, 2048), dtype=torch.float64, device=f"cuda:{target_idx}")
            try:
                twof.two_f_model(bad_p, ok_t, channel_dim=-2)
                raise AssertionError("Expected ValueError on out-of-range two_f_model")
            except ValueError:
                pass
            if torch.cuda.current_device() != other:
                raise AssertionError("two_f_model error leaked current_device")
            if torch.cuda.current_stream(other) != side_other or torch.cuda.current_stream(target_idx) != side_target:
                raise AssertionError("two_f_model error leaked current_stream")

            # Error path 2: out-of-range test in score_batch
            bad_tst = torch.full((1, 1, 2048), 40000.0, dtype=torch.float64, device=f"cuda:{target_idx}")
            ok_ref = torch.zeros((1, 1, 2048), dtype=torch.int16, device=f"cuda:{target_idx}")
            try:
                _twof_batch.score_batch(ok_ref, bad_tst)
                raise AssertionError("Expected ValueError on out-of-range score_batch")
            except ValueError:
                pass
            if torch.cuda.current_device() != other:
                raise AssertionError("score_batch error leaked current_device")
            if torch.cuda.current_stream(other) != side_other or torch.cuda.current_stream(target_idx) != side_target:
                raise AssertionError("score_batch error leaked current_stream")

            # Error path 3: NaN in score_from_features
            nan_t = torch.tensor([float("nan")], dtype=torch.float64, device=f"cuda:{target_idx}")
            zero_t = torch.tensor([0.0], dtype=torch.float64, device=f"cuda:{target_idx}")
            try:
                _twof_score.score_from_features(nan_t, zero_t)
                raise AssertionError("Expected ValueError on NaN score_from_features")
            except ValueError:
                pass
            if torch.cuda.current_device() != other:
                raise AssertionError("score_from_features error leaked current_device")
            results["ambient_restore_checked"] += 3

    # D4: implicit torch.device("cuda") toggling 0 -> 1 -> 0.
    d4_outputs = []
    with torch.device("cuda"):
        for d in (0, 1, 0):
            torch.cuda.set_device(d)
            r = ref_cpu.to("cuda")
            t = tst_cpu.to("cuda")
            if r.device != torch.device("cuda", d):
                raise AssertionError(f"D4 setup failed: got {r.device}")
            sc = _twof_batch.score_batch(r, t, chunk_frames=7)
            if sc.raw.device != torch.device("cuda", d):
                raise AssertionError(f"D4 output on {sc.raw.device}, expected cuda:{d}")
            d4_outputs.append(sc.raw.detach().clone())
    _assert_bitwise_equal(d4_outputs[0], d4_outputs[1], "D4.0_vs_1")
    _assert_bitwise_equal(d4_outputs[0], d4_outputs[2], "D4.0_vs_0_again")
    results["d4_checked"] = True

    # Plant both mistakes inside a real shifted schedule. Perturb the
    # reported clipped score only so backward still uses the real raw score.
    from unittest.mock import patch
    original = _twof_score.score_from_features
    schedule = (0, 0, 0)
    _, _, clean = _run_api_schedule("score_from_features", 1, schedule)

    def misplaced_call(*args):
        score = original(*args)
        torch.empty((16,), dtype=torch.float64, device="cuda:0")
        changed = torch.nextafter(score.clipped.detach(), torch.full_like(score.clipped, float("inf")))
        return score._replace(clipped=changed)

    violations = results["other_gpu_alloc_violations"]
    prior = len(violations)
    with patch.object(_twof_score, "score_from_features", misplaced_call):
        _, _, changed = _run_api_schedule("score_from_features", 1, schedule)
    if len(violations) != prior + 1 or violations[-1]["alloc_delta"] <= 0:
        raise AssertionError("Planted other-GPU allocation control was NOT caught!")
    results["negative_controls"]["other_gpu_alloc_witness"] = violations.pop()
    results["negative_controls"]["other_gpu_alloc_caught"] = True
    try:
        _assert_bitwise_equal(clean[1], changed[1], "planted_1ulp")
    except AssertionError as exc:
        if "bitwise mismatch" not in str(exc):
            raise
        results["negative_controls"]["1_ulp_caught"] = True
    else:
        raise AssertionError("Planted 1-ULP control was NOT caught!")
    _, _, restored = _run_api_schedule("score_from_features", 1, schedule)
    _assert_bitwise_equal(clean[1], restored[1], "restored clipped score")

    if results["other_gpu_alloc_violations"]:
        raise AssertionError(
            f"P0.1 FAILED: other-GPU allocations detected: {results['other_gpu_alloc_violations']}"
        )

    torch.cuda.set_device(0)
    print("CELL_RESULT " + json.dumps(results, sort_keys=True), flush=True)
    return results


# ---------------------------------------------------------------------------
# P0.2: Two-Level Operator Census + Device-Shift Replay Oracle
# ---------------------------------------------------------------------------


# Views whose position arguments launch no kernel. The signature keeps only their sign, so
# a loop over indices does not add one replay per index.
_VIEW_POSITIONS = {"aten.select.int": (2,), "aten.slice.Tensor": (2, 3)}

# Allocation, conversion and view helpers. One is accepted unrecorded, and a call to one,
# even a recorded one, never shows that its caller only wraps other ops.
_IDLE_PROFILER_OPS = frozenset(
    {
        "aten::as_strided",  # recorded on the CPU, and called by CUDA gather and scatter
        "aten::empty",
        "aten::to",
        "aten::detach_",
        "aten::reshape",
        "aten::_reshape_alias",
        "aten::resolve_conj",  # a no-op unless its input is conjugated, when it calls ops
    }
)

# Backward formulas write these in place. Under TorchDispatchMode autograd runs the
# out-of-place twin, so the census records that and replays the in-place form on its operands.
_BACKWARD_IN_PLACE = {
    "aten.scatter.src": ("scatter_", "src"),
    "aten.scatter_add.default": ("scatter_add_", "default"),
    "aten.masked_fill.Scalar": ("masked_fill_", "Scalar"),  # MaximumBackward from Torch 2.14
}


def _signature(op_name: str, args: Any, kwargs: Any) -> tuple[Any, ...]:
    """Key one recorded call by everything that can change its CUDA path.

    Tensors keep dtype, shape, strides, byte alignment of the storage offset and which
    arguments share storage. Scalars keep their values.
    """
    import torch

    storages: dict[tuple[str, int], int] = {}

    def item(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            if x._is_zerotensor():  # an undefined gradient in double backward; no storage
                return ("Z", str(x.dtype), x.device.type, tuple(x.shape))
            storage = x.untyped_storage()
            key = (str(x.device), storage.data_ptr() if storage.nbytes() else -id(x))
            return (
                "T",
                str(x.dtype),
                x.device.type,
                tuple(x.shape),
                x.stride(),
                (x.storage_offset() * x.element_size()) % 64,
                storages.setdefault(key, len(storages)),
            )
        if isinstance(x, (list, tuple)):
            return (type(x).__name__, tuple(item(i) for i in x))
        if isinstance(x, torch.device):
            return ("D", x.type, x.index is None)  # without an index it means the current device
        if isinstance(
            x, (bool, int, float, str, type(None), torch.dtype, torch.layout, torch.memory_format)
        ):
            return (type(x).__name__, repr(x))
        return (type(x).__name__,)

    positions = _VIEW_POSITIONS.get(op_name, ())
    return (
        op_name,
        tuple(
            ("position", (a > 0) - (a < 0)) if i in positions and isinstance(a, int) else item(a)
            for i, a in enumerate(args)
        ),
        tuple((k, item(v)) for k, v in sorted(kwargs.items())),
    )


def _clone_call(args: Any, kwargs: Any) -> tuple[Any, Any]:
    """Copy a call's tensors, keeping strides, storage offsets and shared storage."""
    import torch
    from torch.utils._pytree import tree_map

    copies: dict[tuple[str, int], Any] = {}

    def clone(x: Any) -> Any:
        if not isinstance(x, torch.Tensor):
            return x
        if x._is_zerotensor():
            return torch.zeros(x.shape, dtype=x.dtype, device=x.device)
        if x.layout != torch.strided or not x.untyped_storage().nbytes():
            return x.detach().clone()
        storage = x.untyped_storage()
        key = (str(x.device), storage.data_ptr())
        if key not in copies:
            copies[key] = storage.clone()
        empty = torch.empty(0, dtype=x.dtype, device=x.device)
        return empty.set_(copies[key], x.storage_offset(), x.shape, x.stride())

    return tree_map(clone, args), tree_map(clone, kwargs)


def _unrecorded_profiler_ops(events: Any, recorded: set[str]) -> list[str]:
    """Return the profiler's ATen ops that the dispatch census did not record.

    A profiler event is covered when it, or an ATen call around it, was recorded, or when
    it calls ops outside ``_IDLE_PROFILER_OPS`` and all of those are covered. An inner
    helper such as ``aten::to`` says nothing about the work of the op around it, and an
    op that calls ``aten::as_strided`` directly is not a mere wrapper: ``unfold_backward``
    runs its own kernel on that view. The rest must be in ``_IDLE_PROFILER_OPS``, or be a
    write that autograd does in place and the census replays separately: the engine's
    gradient accumulation (``aten::add_``) and, inside a backward node, the in-place form
    of a recorded ``_BACKWARD_IN_PLACE`` op.
    """
    seen = {"aten::" + op.split(".")[1] for op in recorded if op.startswith("aten.")}
    in_place = {
        "aten::" + name for twin, (name, _) in _BACKWARD_IN_PLACE.items() if twin in recorded
    }
    events = list(events)
    children: dict[int, list[Any]] = {}
    for event in events:
        if event.cpu_parent is not None and event.name.startswith("aten::"):
            children.setdefault(id(event.cpu_parent), []).append(event)

    def ancestors(event: Any) -> Any:
        while event.cpu_parent is not None:
            event = event.cpu_parent
            yield event

    def accepted(event: Any) -> bool:
        if event.name == "aten::add_":
            parent = next(ancestors(event), None)
            return parent is not None and parent.name.startswith("autograd::engine::")
        return event.name in in_place and any(
            e.name.startswith("autograd::engine::") for e in ancestors(event)
        )

    def covered(event: Any) -> bool:
        # An accepted write covers what its kernel calls, such as CUDA scatter's as_strided.
        if any(e.name in seen or accepted(e) for e in (event, *ancestors(event))):
            return True
        calls = children.get(id(event), [])
        inner = [c for c in calls if c.name not in _IDLE_PROFILER_OPS]
        if inner and not any(c.name == "aten::as_strided" for c in calls):
            return all(map(covered, inner))
        return event.name in _IDLE_PROFILER_OPS

    return sorted({e.name for e in events if e.name.startswith("aten::") and not covered(e)})


def _backward_in_place_replays(aten_samples: dict[tuple[Any, ...], tuple[Any, Any, Any]]) -> Any:
    """Yield the in-place form of every recorded ``_BACKWARD_IN_PLACE`` call."""
    import torch

    for sig, (_, args, kwargs) in aten_samples.items():
        if sig[0] in _BACKWARD_IN_PLACE:
            name, overload = _BACKWARD_IN_PLACE[sig[0]]
            func = getattr(getattr(torch.ops.aten, name), overload)
            yield f"aten.{name}.{overload}", func, args, kwargs


def _retarget_devices(value: Any, device: Any) -> Any:
    """Point every recorded ``cuda:N`` argument at the replay device.

    A bare ``cuda`` means the current device, so the replay must see it unchanged.
    """
    import torch
    from torch.utils._pytree import tree_map

    return tree_map(
        lambda x: device if isinstance(x, torch.device) and x.type == "cuda" and x.index is not None else x,
        value,
    )


_MEMORY_FORMAT = "memory_format:torch."


def _replay_entries(aten_samples: dict[tuple[Any, ...], tuple[Any, Any, Any]]) -> list[dict[str, Any]]:
    """List every call to replay: the recorded ones, then autograd's in-place writes."""
    import torch
    from torch.utils._pytree import tree_map

    entries = [
        {"op": sig[0], "args": args, "kwargs": kwargs}
        for sig, (_, args, kwargs) in aten_samples.items()
    ]
    entries += [
        {"op": op_name, "args": args, "kwargs": kwargs}
        for op_name, _, args, kwargs in _backward_in_place_replays(aten_samples)
    ]
    # The engine accumulates gradients in place, which the census mode never sees.
    addends = [torch.linspace(0.1, 1.0, 64, dtype=torch.float64) for _ in range(2)]
    if torch.cuda.is_available():
        addends = [t.cuda() for t in addends]
    entries.append({"op": "aten.add_.Tensor", "args": tuple(addends), "kwargs": {}})

    # Python 3.12, which the CUDA image uses, cannot pickle a memory format, so name each one.
    def name(x: Any) -> Any:
        if isinstance(x, torch.memory_format):
            return _MEMORY_FORMAT + str(x).removeprefix("torch.")
        return x

    return tree_map(name, entries)


def _restore_storage(storage: Any, location: str, device: Any) -> Any:
    """Move a saved CUDA storage to ``device``; ``Storage.cuda`` takes only its index."""
    return storage.cuda(device.index) if location.startswith("cuda") else storage


def _load_entries(path: Path, device: Any) -> list[dict[str, Any]]:
    """Load recorded operands, moving CUDA storages to ``device`` with their layouts."""
    import torch
    from torch.utils._pytree import tree_map

    def named(x: Any) -> Any:
        if isinstance(x, str) and x.startswith(_MEMORY_FORMAT):
            return getattr(torch, x.removeprefix(_MEMORY_FORMAT))
        return x

    device = torch.device(device)
    entries = torch.load(
        path,
        map_location=lambda storage, location: _restore_storage(storage, location, device),
        weights_only=False,  # written by our own census subprocess
    )
    for entry in entries:
        entry["args"] = tree_map(named, _retarget_devices(entry["args"], device))
        entry["kwargs"] = tree_map(named, _retarget_devices(entry["kwargs"], device))
    return entries


def _check_p0_2_verdict(unrecorded: list[str], failed: list[dict[str, Any]]) -> None:
    if unrecorded:
        raise AssertionError(f"P0.2 FAILED: profiler ATen ops the census did not record: {unrecorded}")
    if failed:
        raise AssertionError(f"P0.2 FAILED: non-ldexp ops failed device-shift replay: {failed}")


def run_p0_2_census(census_out: Path) -> dict[str, Any]:
    """Capture Level-1 (TorchFunctionMode), Level-2 (TorchDispatchMode), and torch.profiler ops."""
    import torch
    from torch.overrides import TorchFunctionMode
    from torch.profiler import ProfilerActivity, profile
    from torch.utils._python_dispatch import TorchDispatchMode
    import torch2fmodel as twof
    from torch2fmodel import batch as _twof_batch, score as _twof_score
    from torch2fmodel import modulation, reducers

    check_preflight()
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)

    ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=True, length=32_768, seed=4423)
    target_cpu = ref_cpu.double() / 32768.0
    preds_cpu = (tst_cpu / 32768.0).clamp(-1.0, 1.0)
    tan_tst = (0.05 * torch.randn(tst_cpu.shape, generator=torch.Generator().manual_seed(4424), dtype=torch.float64)).to(dev)
    ref = ref_cpu.to(dev)
    tst_base = tst_cpu.to(dev)
    tgt = target_cpu.to(dev)
    prd_base = preds_cpu.to(dev)

    # Warm caches first so census covers steady-state compute ops cleanly, then also capture cold cache.
    _ = _twof_batch.score_batch(ref, tst_base, chunk_frames=7)
    torch.cuda.synchronize(0)

    from torch.utils._pytree import tree_flatten

    l1_ops: set[str] = set()
    aten_samples: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
    aten_op_names: set[str] = set()
    regimes_seen: dict[str, set[str]] = {"l1": set(), "l2": set()}
    current_regime = ["init"]

    class _L1Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if any(
                isinstance(a, torch.Tensor) and a.device.type == "cuda"
                for a in (*args, *kwargs.values())
            ):
                name = getattr(func, "__qualname__", getattr(func, "__name__", str(func)))
                l1_ops.add(f"{getattr(func, '__module__', '')}.{name}")
                regimes_seen["l1"].add(current_regime[0])
            return func(*args, **kwargs)

    class _L2Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = str(func)
            aten_op_names.add(op_name)
            flat, _ = tree_flatten((args, kwargs))
            has_cuda = any(
                (isinstance(a, torch.Tensor) and a.is_cuda)
                or (isinstance(a, torch.device) and a.type == "cuda")
                for a in flat
            )
            if has_cuda:
                regimes_seen["l2"].add(current_regime[0])
                sig = _signature(op_name, args, kwargs)
                if sig not in aten_samples:
                    # Copy the inputs before executing, which in-place ops overwrite.
                    aten_samples[sig] = (func, *_clone_call(args, kwargs))
            return func(*args, **kwargs)

    def _run_workloads():
        current_regime[0] = "no_grad"
        with torch.no_grad():
            _ = _twof_batch.score_batch(ref, tst_base, chunk_frames=7)
            _ = twof.two_f_model(prd_base, tgt, channel_dim=-2, chunk_frames=7)
        current_regime[0] = "inference_mode"
        with torch.inference_mode():
            _ = _twof_batch.score_batch(ref, tst_base, chunk_frames=7)
        current_regime[0] = "vjp"
        tst = tst_base.clone().requires_grad_(True)
        sc = _twof_batch.score_batch(ref, tst, chunk_frames=7)
        g1, = torch.autograd.grad(sc.raw.sum(), tst, create_graph=True)
        current_regime[0] = "hvp"
        _hvp, = torch.autograd.grad((g1 * tan_tst).sum(), tst)
        # Exercise custom autograd Functions directly too (including _WeightedChannelMean subnormal branch).
        wx = torch.tensor([[1.25, 2.5, 0.75, 3.0], [0.5, 4.0, 1.5, 2.0]], dtype=torch.float64, device=dev, requires_grad=True)
        ww = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1e-120, 2e-120, 3e-120, 4e-120]], dtype=torch.float64, device=dev, requires_grad=True)
        wy = reducers._WeightedChannelMean.apply(wx, ww)
        wgx, wgw = torch.autograd.grad(wy.sum(), (wx, ww), create_graph=True)
        _ = torch.autograd.grad((wgx * 0.1).sum() + (wgw * 0.1).sum(), (wx, ww))
        es = torch.tensor([0.0, 1e-100, 1.5, 42.0], dtype=torch.float64, device=dev, requires_grad=True)
        ey = modulation._SafePow03.apply(es)
        eg, = torch.autograd.grad(ey.sum(), es, create_graph=True)
        _ = torch.autograd.grad((eg * 0.1).sum(), es)
        torch.cuda.synchronize(0)

    with _L1Mode(), _L2Mode():
        _run_workloads()

    # Cross-check with torch.profiler (captures C++ autograd backward worker threads too!).
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        _run_workloads()
    events = list(prof.events())
    profiler_aten = {e.name for e in events if e.name.startswith("aten::")}
    if not profiler_aten:
        raise AssertionError("torch.profiler recorded no ATen op")

    # Planted backward violation control: custom autograd.Function executing a canary op
    # (torch.erfc, unused in torch2fmodel) inside backward().
    class _CanaryBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            return torch.erfc(x) * grad_out

    canary_l2: set[str] = set()
    canary_prof: set[str] = set()

    class _CanaryL2(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            canary_l2.add(str(func))
            return func(*args, **(kwargs or {}))

    cx = torch.tensor([0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True)
    with _CanaryL2():
        cy = _CanaryBackward.apply(cx)
        cy.sum().backward()
    cx2 = torch.tensor([0.5, 1.0], dtype=torch.float64, device=dev, requires_grad=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_c:
        cy2 = _CanaryBackward.apply(cx2)
        cy2.sum().backward()
    for evt in prof_c.key_averages():
        if evt.key.startswith("aten::"):
            canary_prof.add(evt.key)

    canary_in_l2 = any("erfc" in k for k in canary_l2)
    canary_in_prof = any("erfc" in k for k in canary_prof)
    if not canary_in_prof:
        raise AssertionError("Planted backward canary op was NOT seen by torch.profiler!")

    entries = _replay_entries(aten_samples)
    ops_file = census_out.with_suffix(".pt")
    torch.save(entries, ops_file)

    payload = {
        "l1_count": len(l1_ops),
        "l2_signature_count": len(aten_samples),
        "l2_unique_ops": sorted(aten_op_names),
        "profiler_aten_count": len(profiler_aten),
        "unrecorded_profiler_ops": _unrecorded_profiler_ops(events, aten_op_names),
        "regimes_seen": {k: sorted(v) for k, v in regimes_seen.items()},
        "planted_backward_canary": {
            "seen_by_dispatch_mode": canary_in_l2,
            "seen_by_profiler": canary_in_prof,
        },
        "replay_ops": [entry["op"] for entry in entries],
        "l1_names": sorted(l1_ops),
    }
    census_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = {k: v for k, v in payload.items() if k not in ("replay_ops", "l1_names")}
    print("P0_2_CENSUS " + json.dumps(summary, sort_keys=True), flush=True)
    return payload


def run_p0_2_replay_single(entry: dict[str, Any]) -> dict[str, Any]:
    """Replay one recorded ATen call on cuda:1 with current_device==0 under CUDA_LAUNCH_BLOCKING=1."""
    import torch

    op_str = entry["op"]
    ns_name, op_name, overload = op_str.split(".")
    op = getattr(getattr(getattr(torch.ops, ns_name), op_name), overload)

    # Warm contexts on both GPUs.
    with torch.cuda.device(0):
        _ = torch.ones(1, device="cuda:0")
    with torch.cuda.device(1):
        _ = torch.ones(1, device="cuda:1")
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    args_a, kwargs_a = _clone_call(entry["args"], entry["kwargs"])
    args_b, kwargs_b = _clone_call(entry["args"], entry["kwargs"])

    # Aligned oracle on cuda:1.
    try:
        with torch.cuda.device(1):
            oracle = op(*args_a, **kwargs_a)
            torch.cuda.synchronize(1)
    except Exception as exc:
        return {"op": op_str, "status": "FAILED_ALIGNED", "error": f"{type(exc).__name__}: {exc}"}

    # Shifted run: current_device == 0, operands on cuda:1.
    torch.cuda.set_device(0)
    before_alloc0 = _alloc_count(0)
    try:
        shifted = op(*args_b, **kwargs_b)
        torch.cuda.synchronize(1)
        torch.cuda.synchronize(0)
    except Exception as exc:
        return {"op": op_str, "status": "FAILED_EXCEPTION", "error": f"{type(exc).__name__}: {exc}"}
    after_alloc0 = _alloc_count(0)
    alloc0_delta = after_alloc0 - before_alloc0

    if torch.cuda.current_device() != 0:
        return {"op": op_str, "status": "FAILED_DEVICE_LEAK"}
    if alloc0_delta != 0:
        return {"op": op_str, "status": "FAILED_OTHER_ALLOC", "alloc0_delta": alloc0_delta}

    def _flatten(o):
        if isinstance(o, torch.Tensor):
            return [o]
        if isinstance(o, (tuple, list)):
            out = []
            for item in o:
                out.extend(_flatten(item))
            return out
        return []

    o_list = _flatten(oracle)
    s_list = _flatten(shifted)
    if len(o_list) != len(s_list):
        return {"op": op_str, "status": "FAILED_ARITY"}
    uninitialized = "empty" in op_name
    for idx, (ot, st) in enumerate(zip(o_list, s_list, strict=True)):
        if st.device != ot.device:
            return {"op": op_str, "status": "FAILED_OUT_DEVICE", "got": str(st.device), "expected": str(ot.device)}
        if uninitialized or ot.is_meta or ot._is_zerotensor():  # no values to compare
            continue
        try:
            _assert_bitwise_equal(ot, st, f"{op_str}[{idx}]", require_finite=False)
        except AssertionError as exc:
            return {"op": op_str, "status": "FAILED_VALUE_MISMATCH", "detail": str(exc)}
    return {"op": op_str, "status": "OK"}


def run_p0_2_control(kind: str) -> dict[str, Any]:
    """Isolated calibration controls for P0.2: 'ldexp' (must fail) and 'add' (must pass)."""
    import torch

    with torch.cuda.device(0):
        _ = torch.ones(1, device="cuda:0")
    with torch.cuda.device(1):
        ones = torch.ones(4, dtype=torch.float64, device="cuda:1")
        exps = torch.tensor([1, -3, 0, 5], dtype=torch.int64, device="cuda:1")
        expected_ldexp = torch.ldexp(ones, exps)
        expected_add = torch.ops.aten.add.Tensor(ones, ones)
        torch.cuda.synchronize(1)

    torch.cuda.set_device(0)
    if kind == "ldexp":
        try:
            out = torch.ldexp(ones, exps)
            torch.cuda.synchronize(1)
            if not torch.equal(out.cpu(), expected_ldexp.cpu()):
                return {
                    "control": "ldexp_unguarded",
                    "caught": True,
                    "mode": "wrong_values",
                    "got": out.cpu().tolist(),
                    "expected": expected_ldexp.cpu().tolist(),
                }
            return {"control": "ldexp_unguarded", "caught": False, "mode": "unexpected_pass"}
        except Exception as exc:
            return {
                "control": "ldexp_unguarded",
                "caught": True,
                "mode": "exception",
                "error": f"{type(exc).__name__}: {exc}",
            }
    elif kind == "add":
        before = _alloc_count(0)
        out = torch.ops.aten.add.Tensor(ones, ones)
        torch.cuda.synchronize(1)
        delta = _alloc_count(0) - before
        _assert_bitwise_equal(out, expected_add, "control_aten_add")
        if delta != 0:
            raise AssertionError(f"control aten.add allocated {delta} on cuda:0")
        return {"control": "aten_add", "passed": True, "alloc0_delta": delta}
    raise ValueError(kind)


def run_p0_2_orchestrated(workdir: Path) -> dict[str, Any]:
    """Run P0.2 census + isolated replay oracle + positive/negative controls."""
    census_file = workdir / "p0_2_census.json"
    env_block = {**os.environ, "CUDA_LAUNCH_BLOCKING": "1"}

    # 1. Run census in a clean subprocess.
    p = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), "_cell", "P0.2_census", "--out", str(census_file)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if p.stdout:
        print(p.stdout, end="", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"P0.2 census failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}")
    census = json.loads(census_file.read_text(encoding="utf-8"))

    # 2. Calibration controls in isolated subprocesses under CUDA_LAUNCH_BLOCKING=1.
    def _run_ctrl(kind: str) -> dict[str, Any]:
        cp = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), "_cell", f"P0.2_ctrl_{kind}"],
            capture_output=True,
            text=True,
            env=env_block,
            timeout=60,
        )
        for line in cp.stdout.splitlines():
            if line.startswith("CTRL_RESULT "):
                return json.loads(line.removeprefix("CTRL_RESULT "))
        raise RuntimeError(f"P0.2 control {kind} failed (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")

    ctrl_ldexp = _run_ctrl("ldexp")
    ctrl_add = _run_ctrl("add")
    if not ctrl_ldexp.get("caught"):
        raise AssertionError(f"Unguarded torch.ldexp now passes. Check whether upstream PyTorch fixed the device bug and reconsider the guard: {ctrl_ldexp}")
    if not ctrl_add.get("passed"):
        raise AssertionError(f"P0.2 clean control (aten.add) failed: {ctrl_add}")

    # 3. Replay all non-ldexp ops in crash-resumable batches: stop on first CUDA exception
    #    or process crash and resume from idx + 1 in a fresh subprocess (avoids O(N) spawns).
    ops = census["replay_ops"]
    ops_file = census_file.with_suffix(".pt")
    ldexp_indices = [i for i, op in enumerate(ops) if "ldexp" in op]
    non_ldexp_ops = [op for op in ops if "ldexp" not in op]

    replay_results: list[dict[str, Any]] = []
    offset = 0
    while offset < len(non_ldexp_ops):
        bp = subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "_cell",
                "P0.2_replay_batch",
                "--in",
                str(ops_file),
                "--index",
                str(offset),
            ],
            capture_output=True,
            text=True,
            env=env_block,
            timeout=90,
        )
        got_rows: list[dict[str, Any]] = []
        last_try = -1
        for line in bp.stdout.splitlines():
            if line.startswith("TRY_IDX "):
                last_try = int(line.split()[1])
            elif line.startswith("REPLAY_ROW "):
                got_rows.append(json.loads(line.removeprefix("REPLAY_ROW ")))
        if bp.returncode != 0 and last_try < 0:
            # No call started, so no op is to blame, and skipping one per process would take about an hour.
            earlier = [r for r in replay_results if r["status"] != "OK"]
            raise RuntimeError(f"P0.2 replay died before its first call (rc={bp.returncode}):\n{bp.stderr[-2000:]}"
                               f"\nEarlier failures: {earlier}")
        replay_results.extend(got_rows)
        if len(got_rows) == len(non_ldexp_ops) - offset and bp.returncode == 0:
            break
        # Either an exception stopped the batch early (already recorded in got_rows) or the process crashed on last_try.
        advanced = len(got_rows)
        if advanced < len(non_ldexp_ops) - offset and (bp.returncode != 0 or last_try >= advanced):
            # If the process crashed mid-op without printing REPLAY_ROW, record that op as FAILED_CRASH.
            if not got_rows or got_rows[-1].get("status") != "FAILED_EXCEPTION":
                crash_idx = offset + advanced
                replay_results.append(
                    {
                        "op": non_ldexp_ops[crash_idx],
                        "status": "FAILED_CRASH",
                        "rc": bp.returncode,
                        "stderr": bp.stderr[-300:],
                    }
                )
                advanced += 1
        offset += max(1, advanced)

    # Also replay recorded ldexp entries individually to verify they reproduce #435 unguarded.
    ldexp_replays = []
    for index in ldexp_indices:
        sp = subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "_cell",
                "P0.2_replay_one",
                "--in",
                str(ops_file),
                "--index",
                str(index),
            ],
            capture_output=True,
            text=True,
            env=env_block,
            timeout=30,
        )
        parsed = None
        for line in sp.stdout.splitlines():
            if line.startswith("REPLAY_ONE "):
                parsed = json.loads(line.removeprefix("REPLAY_ONE "))
        if parsed is None:
            parsed = {"op": ops[index], "status": "FAILED_CRASH", "rc": sp.returncode}
        ldexp_replays.append(parsed)

    passed = [r for r in replay_results if r["status"] == "OK"]
    failed = [r for r in replay_results if r["status"] != "OK"]

    summary = {
        "cell": "P0.2",
        "l1_count": census["l1_count"],
        "l2_signature_count": census["l2_signature_count"],
        "l2_unique_op_count": len(census["l2_unique_ops"]),
        "profiler_aten_count": census["profiler_aten_count"],
        "unrecorded_profiler_ops": census["unrecorded_profiler_ops"],
        "regimes_seen": census["regimes_seen"],
        "planted_backward_canary": census["planted_backward_canary"],
        "controls": {"ldexp_unguarded": ctrl_ldexp, "aten_add": ctrl_add},
        "replay_non_ldexp": {
            "passed": len(passed),
            "failed": len(failed),
            "failed_details": failed,
        },
        "replay_ldexp_unguarded": ldexp_replays,
    }
    print("CELL_RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    _check_p0_2_verdict(census["unrecorded_profiler_ops"], failed)
    # A replay that exits cleanly without a row would otherwise drop its op and pass.
    if [r["op"] for r in replay_results] != non_ldexp_ops:
        raise AssertionError(
            f"P0.2 FAILED: {len(replay_results)} replay rows for {len(non_ldexp_ops)} recorded ops"
        )
    return summary


# ---------------------------------------------------------------------------
# P0.3: Live Multi-GPU CUDA Graph Capture Correctness (All 6 sites)
# ---------------------------------------------------------------------------


def _table_calls(device):
    from torch2fmodel import batch, excitation, power, temporal

    return {
        "noise_weight": lambda: batch._noise_weight(device),
        "spread_lower": lambda: excitation._spread_lower(109, device),
        "basic_upper_base": lambda: excitation._basic_upper_base(device),
        "excitation_constants": lambda: excitation._excitation_constants(device),
        "calibrated_window": lambda: power._calibrated_window(device),
        "basic_retention_030": lambda: temporal._basic_retention(0.030, device),
        "basic_retention_050": lambda: temporal._basic_retention(0.050, device),
    }


def _run_p0_3_process_cold_check() -> dict[str, Any]:
    """Verify genuine process-cold capture raises the explicit warmup RuntimeError."""
    import torch

    check_preflight()
    dev1 = torch.device("cuda", 1)
    snap_before = _cuda_cache_state_snapshot()
    state_before = _classify_cuda_cache_state(snap_before)
    if state_before != "process-cold":
        raise AssertionError(
            f"Expected genuine process-cold CUDA cache state before first capture, "
            f"got {state_before!r} ({snap_before})"
        )

    s1 = torch.cuda.Stream(device=1)
    with torch.cuda.device(1), torch.cuda.stream(s1):
        _ = torch.ones(16, dtype=torch.float64, device=dev1) + 1.0
    s1.synchronize()

    g1 = torch.cuda.CUDAGraph()
    expected_phrase = "cannot be staged for the first time during CUDA graph capture"
    calls = _table_calls(dev1)
    rejected = {}
    marker = torch.zeros(1, device=dev1)
    torch.cuda.synchronize(1)
    torch.cuda.set_device(0)
    with torch.cuda.stream(s1):
        g1.capture_begin()
        try:
            with torch.cuda.device(0):
                for name, call in calls.items():
                    try:
                        call()
                    except RuntimeError as exc:
                        if expected_phrase not in str(exc) or "eager warmup call on CUDA" not in str(exc):
                            raise
                        rejected[name] = str(exc)
                    else:
                        raise AssertionError(f"{name}: first use during capture did not request warmup")
                    if torch.cuda.current_device() != 0:
                        raise AssertionError(f"{name}: rejection changed the current device")
            marker.add_(1)
        finally:
            g1.capture_end()
        g1.replay()
    s1.synchronize()
    if marker.item() != 1:
        raise AssertionError("Capture did not survive the warmup errors")
    snap_after = _cuda_cache_state_snapshot()
    state_after = _classify_cuda_cache_state(snap_after)
    result = {
        "ok": len(rejected) == 7 and state_after == "process-cold",
        "cache_state_before": state_before,
        "cache_state_after": state_after,
        "rejected": rejected,
        "marker": marker.item(),
        "state_before": snap_before,
        "state_after": snap_after,
    }
    if not result["ok"]:
        raise AssertionError(
            f"Genuine process-cold capture did not raise expected warmup RuntimeError: {result}"
        )
    return result


def _replay_after_eviction(device, stream, mode):
    """Exercise a real warm table and a planted borrowed-address control in one graph."""
    import torch
    from torch2fmodel import excitation

    cache = excitation._spread_lower_cuda
    cache.cache_clear()
    warm = excitation._spread_lower(109, device).remaining
    expected = torch.arange(109, 0, -1, device=device, dtype=torch.int64)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):
        graph.capture_begin()
        try:
            with torch.cuda.device(0):
                current = excitation._spread_lower(109, device).remaining
            observed = current.clone()
            borrowed = warm.clone()
        finally:
            graph.capture_end()
    del current

    with torch.cuda.device(device):
        graph.replay()
        _assert_bitwise_equal(observed, expected, f"{mode}.baseline")
        _assert_bitwise_equal(borrowed, expected, f"{mode}.control.baseline")
        if mode == "clear":
            cache.cache_clear()
        elif mode == "fifo":
            for n in range(1, cache.cache_info().maxsize + 1):
                excitation._spread_lower(n, device)
        else:
            raise ValueError(mode)
        with cache._lock:
            if (109, device) in cache._cache:
                raise AssertionError(f"{mode}: the captured key was not evicted")
        # Keep the old allocation alive so its reuse is deterministic and safe.
        # Overwrite exactly its bytes, then replay and restore both paths.
        warm.fill_(7)
        observed.zero_()
        graph.replay()
        _assert_bitwise_equal(observed, expected, f"{mode}.after_reuse")
        _assert_bitwise_equal(borrowed, torch.full_like(expected, 7), f"{mode}.control.after_reuse")
        result = dict(mode=mode, entries=cache.cache_info().currsize, observed=observed.tolist(),
                      borrowed=borrowed.tolist())
        warm.copy_(expected)
        observed.zero_()
        graph.replay()
        _assert_bitwise_equal(observed, expected, f"{mode}.restored")
        _assert_bitwise_equal(borrowed, expected, f"{mode}.control.restored")
        result["restored"] = borrowed.tolist()
    return result


def run_p0_3() -> dict[str, Any]:
    import torch

    check_preflight()
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    # First verify genuine process-cold capture in a fresh subprocess so both _cache and _pinned
    # are guaranteed empty regardless of any earlier calls in this process.
    cold_proc = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), "_cell", "P0.3_process_cold"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    process_cold_result: dict[str, Any] | None = None
    for line in cold_proc.stdout.splitlines():
        if line.startswith("P0_3_PROCESS_COLD "):
            process_cold_result = json.loads(line.removeprefix("P0_3_PROCESS_COLD "))
    if cold_proc.returncode != 0 or process_cold_result is None or not process_cold_result.get("ok"):
        raise AssertionError(
            f"P0.3 genuine process-cold capture check failed (rc={cold_proc.returncode}):\n"
            f"stdout:\n{cold_proc.stdout}\nstderr:\n{cold_proc.stderr}"
        )

    def _call_tables(target_dev):
        return {key: call() for key, call in _table_calls(target_dev).items()}

    # Aligned eager reference copies outlive all cache resets.
    with torch.cuda.device(1):
        ref_map = {
            key: tuple(t.detach().clone() for t in val) if isinstance(val, tuple) else val.detach().clone()
            for key, val in _call_tables(dev1).items()
        }
        torch.cuda.synchronize(1)

    def _assert_matches_ref(got_map, label: str):
        for k, ref_v in ref_map.items():
            got_v = got_map[k]
            if isinstance(ref_v, tuple):
                for i, (rv, gv) in enumerate(zip(ref_v, got_v, strict=True)):
                    if gv.device != dev1:
                        raise AssertionError(f"{label}.{k}[{i}] on {gv.device}, expected {dev1}")
                    _assert_bitwise_equal(rv, gv, f"{label}.{k}[{i}]")
            else:
                if got_v.device != dev1:
                    raise AssertionError(f"{label}.{k} on {got_v.device}, expected {dev1}")
                _assert_bitwise_equal(ref_v, got_v, f"{label}.{k}")

    report: dict[str, Any] = {
        "cell": "P0.3",
        "cuda1_capturing_current0": {
            "process_cold": process_cold_result,
        },
        "cuda0_capturing_eager_cuda1": {},
        "bare_query_negative_controls": {},
    }

    # Warmup streams on both devices (required by PyTorch before CUDA graph capture).
    s0 = torch.cuda.Stream(device=0)
    s1 = torch.cuda.Stream(device=1)
    with torch.cuda.device(0), torch.cuda.stream(s0):
        x0 = torch.ones(16, dtype=torch.float64, device=dev0)
        _ = x0 + 1.0
    s0.synchronize()
    with torch.cuda.device(1), torch.cuda.stream(s1):
        x1 = torch.ones(16, dtype=torch.float64, device=dev1)
        _ = x1 + 1.0
    s1.synchronize()

    # Case 3A: cuda:1 capturing on s1 while current_device == 0.
    # Because ref_map populated _pinned above, _clear_all_cuda_caches() produces
    # "warm-pinned / cold-CUDA" (NOT genuine "process-cold", which is verified separately above).
    for mode, expected_state in (
        ("fully_warm", "fully warm"),
        ("warm_pinned_cold_cuda", "warm-pinned / cold-CUDA"),
    ):
        if mode == "warm_pinned_cold_cuda":
            _clear_all_cuda_caches()
        else:
            with torch.cuda.device(1):
                _ = _call_tables(dev1)
                torch.cuda.synchronize(1)

        snap_before = _cuda_cache_state_snapshot()
        actual_state_before = _classify_cuda_cache_state(snap_before)
        if actual_state_before != expected_state:
            raise AssertionError(
                f"P0.3 Case 3A ({mode}): expected cache state {expected_state!r}, "
                f"got {actual_state_before!r} ({snap_before})"
            )

        g1 = torch.cuda.CUDAGraph()
        buf1 = torch.zeros(109, dtype=torch.float64, device=dev1)
        capture_err = None
        bare_seen_during_c1_cap = None
        guarded_seen_during_c1_cap = None
        torch.cuda.set_device(0)
        try:
            with torch.cuda.stream(s1):
                g1.capture_begin()
                try:
                    with torch.cuda.device(0):
                        bare_seen_during_c1_cap = bool(torch.cuda.is_current_stream_capturing())
                        with torch.cuda.device(1):
                            guarded_seen_during_c1_cap = bool(torch.cuda.is_current_stream_capturing())
                        got = _call_tables(dev1)
                        if torch.cuda.current_device() != 0:
                            raise AssertionError("P0.3 Case 3A leaked current_device")
                        with torch.cuda.device(1):
                            acc = (
                                got["noise_weight"]
                                + got["basic_upper_base"]
                                + got["excitation_constants"].center
                                + got["basic_retention_030"]
                                + got["basic_retention_050"]
                                + got["spread_lower"].lower_sum
                                + got["calibrated_window"][:109]
                            )
                            buf1.copy_(acc)
                finally:
                    g1.capture_end()
            with torch.cuda.device(1):
                g1.replay()
                torch.cuda.synchronize(1)
            expected_acc = (
                ref_map["noise_weight"]
                + ref_map["basic_upper_base"]
                + ref_map["excitation_constants"][0]
                + ref_map["basic_retention_030"]
                + ref_map["basic_retention_050"]
                + ref_map["spread_lower"][3]
                + ref_map["calibrated_window"][:109]
            )
            _assert_bitwise_equal(expected_acc, buf1, f"P0.3.3A.{mode}.replay")
        except Exception as exc:
            capture_err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

        snap_after = _cuda_cache_state_snapshot()
        report["cuda1_capturing_current0"][mode] = {
            "ok": capture_err is None,
            "error": capture_err,
            "cache_state_before": actual_state_before,
            "cache_state_after": _classify_cuda_cache_state(snap_after),
            "state_before": snap_before,
            "cache_sizes_after": snap_after["gpu_entries"],
            "pinned_sizes_after": snap_after["pinned_entries"],
        }
        if mode == "fully_warm":
            report["bare_query_negative_controls"]["cuda1_capturing_bare_returned"] = bare_seen_during_c1_cap
            report["bare_query_negative_controls"]["cuda1_capturing_guarded_returned"] = guarded_seen_during_c1_cap

    # Case 3B: cuda:0 capturing on s0 while eager calls run for cuda:1.
    for mode, expected_state, cap_mode in (
        ("fully_warm", "fully warm", "global"),
        ("warm_pinned_cold_cuda_relaxed", "warm-pinned / cold-CUDA", "relaxed"),
        ("warm_pinned_cold_cuda_cross_thread", "warm-pinned / cold-CUDA", "thread_local"),
    ):
        if mode.startswith("warm_pinned_cold_cuda"):
            _clear_all_cuda_caches()
        else:
            with torch.cuda.device(1):
                _ = _call_tables(dev1)
                torch.cuda.synchronize(1)

        snap_before = _cuda_cache_state_snapshot()
        actual_state_before = _classify_cuda_cache_state(snap_before)
        if actual_state_before != expected_state:
            raise AssertionError(
                f"P0.3 Case 3B ({mode}): expected cache state {expected_state!r}, "
                f"got {actual_state_before!r} ({snap_before})"
            )

        g0 = torch.cuda.CUDAGraph()
        buf0 = torch.zeros(16, dtype=torch.float64, device=dev0)
        bare_seen_during_c0_cap = None
        guarded_seen_during_c0_cap = None
        got1 = None
        torch.cuda.set_device(0)
        with torch.cuda.stream(s0):
            g0.capture_begin(capture_error_mode=cap_mode)
            try:
                buf0.copy_(x0 * 3.0)
                bare_seen_during_c0_cap = bool(torch.cuda.is_current_stream_capturing())
                with torch.cuda.device(1):
                    guarded_seen_during_c0_cap = bool(torch.cuda.is_current_stream_capturing())
                if mode == "warm_pinned_cold_cuda_cross_thread":
                    holder: dict[str, Any] = {}

                    def _t1():
                        try:
                            torch.cuda.set_device(0)
                            holder["got"] = _call_tables(dev1)
                            holder["dev"] = torch.cuda.current_device()
                        except Exception as exc:
                            holder["err"] = exc

                    th = threading.Thread(target=_t1)
                    th.start()
                    th.join(timeout=30)
                    if "err" in holder:
                        raise holder["err"]
                    if holder.get("dev") != 0:
                        raise AssertionError("P0.3 Case 3B cross-thread leaked current_device")
                    got1 = holder["got"]
                else:
                    got1 = _call_tables(dev1)
                    if torch.cuda.current_device() != 0:
                        raise AssertionError("P0.3 Case 3B leaked current_device")
            finally:
                g0.capture_end()
        g0.replay()
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        _assert_bitwise_equal(x0 * 3.0, buf0, f"P0.3.3B.{mode}.cuda0_replay")
        _assert_matches_ref(got1, f"P0.3.3B.{mode}.cuda1_eager")
        snap_after = _cuda_cache_state_snapshot()
        sizes = snap_after["gpu_entries"]
        if any(v < 1 for v in sizes.values()):
            raise AssertionError(f"P0.3 Case 3B ({mode}): cuda:1 cache was wrongly bypassed during cuda:0 capture: {sizes}")
        report["cuda0_capturing_eager_cuda1"][mode] = {
            "ok": True,
            "cache_state_before": actual_state_before,
            "cache_state_after": _classify_cuda_cache_state(snap_after),
            "state_before": snap_before,
            "cache_sizes_after": sizes,
            "pinned_sizes_after": snap_after["pinned_entries"],
        }
        if mode == "fully_warm":
            report["bare_query_negative_controls"]["cuda0_capturing_bare_returned"] = bare_seen_during_c0_cap
            report["bare_query_negative_controls"]["cuda0_capturing_guarded_returned"] = guarded_seen_during_c0_cap

    report["replay_after_eviction"] = [_replay_after_eviction(dev1, s1, mode) for mode in ("clear", "fifo")]

    # Verify planted bare-query controls actually inverted as expected!
    nc = report["bare_query_negative_controls"]
    if nc["cuda1_capturing_bare_returned"] is not False or nc["cuda1_capturing_guarded_returned"] is not True:
        raise AssertionError(f"P0.3 bare-query control 3A failed: {nc}")
    if nc["cuda0_capturing_bare_returned"] is not True or nc["cuda0_capturing_guarded_returned"] is not False:
        raise AssertionError(f"P0.3 bare-query control 3B failed: {nc}")

    print("CELL_RESULT " + json.dumps(report, sort_keys=True), flush=True)
    for mode in ("process_cold", "fully_warm", "warm_pinned_cold_cuda"):
        if not report["cuda1_capturing_current0"][mode]["ok"]:
            raise AssertionError(
                f"P0.3 FAILED on cuda:1 capture ({mode}): {report['cuda1_capturing_current0'][mode].get('error')}"
            )
    return report


# ---------------------------------------------------------------------------
# P0.4: Mixed-Device Input Guard (D5)
# ---------------------------------------------------------------------------


def run_p0_4() -> dict[str, Any]:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    import torch2fmodel as twof
    from torch2fmodel import batch as _twof_batch, score as _twof_score

    check_preflight()
    has_tm = importlib.util.find_spec("torchmetrics") is not None
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=False, length=4096, seed=4425)
    target_cpu = ref_cpu.double() / 32768.0
    preds_cpu = (tst_cpu / 32768.0).clamp(-1.0, 1.0)

    # Baseline on both GPUs before D5.
    base0 = _twof_batch.score_batch(ref_cpu.to(dev0), tst_cpu.to(dev0)).raw.detach().clone()
    base1 = _twof_batch.score_batch(ref_cpu.to(dev1), tst_cpu.to(dev1)).raw.detach().clone()
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    class _CudaOpCounter(TorchDispatchMode):
        def __init__(self):
            self.cuda_ops: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if any(isinstance(a, torch.Tensor) and a.device.type == "cuda" for a in (*args, *kwargs.values())):
                self.cuda_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    # Planted negative control: verify _CudaOpCounter catches an op launched before raising.
    planted_counter = _CudaOpCounter()
    with planted_counter:
        _ = torch.isfinite(torch.ones(4, device=dev1)).all()
    if not planted_counter.cuda_ops:
        raise AssertionError("P0.4 planted negative control: _CudaOpCounter failed to detect CUDA op!")

    cases: list[tuple[str, type[Exception], Any]] = [
        ("features_batch(cuda0,cuda1)", ValueError, lambda: _twof_batch.features_batch(ref_cpu.to(dev0), tst_cpu.to(dev1))),
        ("features_batch(cuda1,cuda0)", ValueError, lambda: _twof_batch.features_batch(ref_cpu.to(dev1), tst_cpu.to(dev0))),
        ("features_batch(cpu,cuda1)", ValueError, lambda: _twof_batch.features_batch(ref_cpu, tst_cpu.to(dev1))),
        ("features_batch(cuda1,cpu)", ValueError, lambda: _twof_batch.features_batch(ref_cpu.to(dev1), tst_cpu)),
        ("score_batch(cuda0,cuda1)", ValueError, lambda: _twof_batch.score_batch(ref_cpu.to(dev0), tst_cpu.to(dev1))),
        ("score_batch(cuda1,cuda0)", ValueError, lambda: _twof_batch.score_batch(ref_cpu.to(dev1), tst_cpu.to(dev0))),
        ("score_batch(cpu,cuda1)", ValueError, lambda: _twof_batch.score_batch(ref_cpu, tst_cpu.to(dev1))),
        ("score_batch(cuda1,cpu)", ValueError, lambda: _twof_batch.score_batch(ref_cpu.to(dev1), tst_cpu)),
        ("two_f_model(cuda0,cuda1)", ValueError, lambda: twof.two_f_model(preds_cpu.to(dev0), target_cpu.to(dev1), channel_dim=-2)),
        ("two_f_model(cuda1,cuda0)", ValueError, lambda: twof.two_f_model(preds_cpu.to(dev1), target_cpu.to(dev0), channel_dim=-2)),
        ("two_f_model(cpu,cuda1)", ValueError, lambda: twof.two_f_model(preds_cpu, target_cpu.to(dev1), channel_dim=-2)),
        ("two_f_model(cuda1,cpu)", ValueError, lambda: twof.two_f_model(preds_cpu.to(dev1), target_cpu, channel_dim=-2)),
        ("score_from_features(cuda0,cuda1)", ValueError, lambda: _twof_score.score_from_features(
            torch.tensor([10.0], dtype=torch.float64, device=dev0),
            torch.tensor([0.2], dtype=torch.float64, device=dev1),
        )),
        ("score_from_features(cuda1,cuda0)", ValueError, lambda: _twof_score.score_from_features(
            torch.tensor([10.0], dtype=torch.float64, device=dev1),
            torch.tensor([0.2], dtype=torch.float64, device=dev0),
        )),
        ("score_from_features(cpu,cuda1)", ValueError, lambda: _twof_score.score_from_features(
            torch.tensor([10.0], dtype=torch.float64),
            torch.tensor([0.2], dtype=torch.float64, device=dev1),
        )),
        ("score_from_features(cuda1,cpu)", ValueError, lambda: _twof_score.score_from_features(
            torch.tensor([10.0], dtype=torch.float64, device=dev1),
            torch.tensor([0.2], dtype=torch.float64),
        )),
    ]

    if has_tm:
        m0 = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev0)
        m1 = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev1)
        mc = twof.TwoFModel(channel_dim=-2, chunk_frames=7)
        cases.extend([
            ("TwoFModel(cuda0).update(cuda1,cuda1)", RuntimeError, lambda: m0.update(preds_cpu.to(dev1), target_cpu.to(dev1))),
            ("TwoFModel(cuda0).forward(cuda1,cuda1)", RuntimeError, lambda: m0(preds_cpu.to(dev1), target_cpu.to(dev1))),
            ("TwoFModel(cuda1).update(cuda0,cuda0)", RuntimeError, lambda: m1.update(preds_cpu.to(dev0), target_cpu.to(dev0))),
            ("TwoFModel(cpu).update(cuda1,cuda1)", RuntimeError, lambda: mc.update(preds_cpu.to(dev1), target_cpu.to(dev1))),
            ("TwoFModel(cuda0).update(cuda0,cuda1)", ValueError, lambda: m0.update(preds_cpu.to(dev0), target_cpu.to(dev1))),
            ("TwoFModel(cuda0).forward(cuda0,cuda1)", ValueError, lambda: m0(preds_cpu.to(dev0), target_cpu.to(dev1))),
        ])

    # Pre-materialize tensors outside _CudaOpCounter so only ops launched inside the API are counted!
    ref0, tst0 = ref_cpu.to(dev0), tst_cpu.to(dev0)
    ref1, tst1 = ref_cpu.to(dev1), tst_cpu.to(dev1)
    prd0, tgt0 = preds_cpu.to(dev0), target_cpu.to(dev0)
    prd1, tgt1 = preds_cpu.to(dev1), target_cpu.to(dev1)
    f0 = torch.tensor([10.0], dtype=torch.float64, device=dev0)
    f1 = torch.tensor([0.2], dtype=torch.float64, device=dev1)
    fc = torch.tensor([10.0], dtype=torch.float64)

    pre_cases: list[tuple[str, type[Exception], Any]] = [
        ("features_batch(cuda0,cuda1)", ValueError, lambda: _twof_batch.features_batch(ref0, tst1)),
        ("features_batch(cuda1,cuda0)", ValueError, lambda: _twof_batch.features_batch(ref1, tst0)),
        ("features_batch(cpu,cuda1)", ValueError, lambda: _twof_batch.features_batch(ref_cpu, tst1)),
        ("features_batch(cuda1,cpu)", ValueError, lambda: _twof_batch.features_batch(ref1, tst_cpu)),
        ("score_batch(cuda0,cuda1)", ValueError, lambda: _twof_batch.score_batch(ref0, tst1)),
        ("score_batch(cuda1,cuda0)", ValueError, lambda: _twof_batch.score_batch(ref1, tst0)),
        ("score_batch(cpu,cuda1)", ValueError, lambda: _twof_batch.score_batch(ref_cpu, tst1)),
        ("score_batch(cuda1,cpu)", ValueError, lambda: _twof_batch.score_batch(ref1, tst_cpu)),
        ("two_f_model(cuda0,cuda1)", ValueError, lambda: twof.two_f_model(prd0, tgt1, channel_dim=-2)),
        ("two_f_model(cuda1,cuda0)", ValueError, lambda: twof.two_f_model(prd1, tgt0, channel_dim=-2)),
        ("two_f_model(cpu,cuda1)", ValueError, lambda: twof.two_f_model(preds_cpu, tgt1, channel_dim=-2)),
        ("two_f_model(cuda1,cpu)", ValueError, lambda: twof.two_f_model(prd1, target_cpu, channel_dim=-2)),
        ("score_from_features(cuda0,cuda1)", ValueError, lambda: _twof_score.score_from_features(f0, f1)),
        ("score_from_features(cuda1,cuda0)", ValueError, lambda: _twof_score.score_from_features(f1, f0)),
        ("score_from_features(cpu,cuda1)", ValueError, lambda: _twof_score.score_from_features(fc, f1)),
        ("score_from_features(cuda1,cpu)", ValueError, lambda: _twof_score.score_from_features(f1, fc)),
    ]
    if has_tm:
        m0 = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev0)
        m1 = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev1)
        mc = twof.TwoFModel(channel_dim=-2, chunk_frames=7)
        pre_cases.extend([
            ("TwoFModel(cuda0).update(cuda1,cuda1)", RuntimeError, lambda: m0.update(prd1, tgt1)),
            ("TwoFModel(cuda0).forward(cuda1,cuda1)", RuntimeError, lambda: m0(prd1, tgt1)),
            ("TwoFModel(cuda1).update(cuda0,cuda0)", RuntimeError, lambda: m1.update(prd0, tgt0)),
            ("TwoFModel(cpu).update(cuda1,cuda1)", RuntimeError, lambda: mc.update(prd1, tgt1)),
            ("TwoFModel(cuda0).update(cuda0,cuda1)", ValueError, lambda: m0.update(prd0, tgt1)),
            ("TwoFModel(cuda0).forward(cuda0,cuda1)", ValueError, lambda: m0(prd0, tgt1)),
        ])

    torch.cuda.set_device(0)
    kernel_before_error: list[dict[str, Any]] = []
    for name, expected_exc, fn in pre_cases:
        counter = _CudaOpCounter()
        raised = False
        try:
            with counter:
                fn()
        except expected_exc:
            raised = True
        if not raised:
            raise AssertionError(f"P0.4 {name}: did NOT raise {expected_exc.__name__}")
        if torch.cuda.current_device() != 0:
            raise AssertionError(f"P0.4 {name}: leaked current_device")
        # For TwoFModel, _RestoreOnError copies state_dict (clone) before calling update();
        # only check zero CUDA ops for functional APIs (and check no scoring ops for metric).
        if not name.startswith("TwoFModel") and counter.cuda_ops:
            kernel_before_error.append({"case": name, "cuda_ops": counter.cuda_ops})

    # Verify metric states untouched after errors.
    if has_tm:
        if m0.total.item() != 0 or m1.total.item() != 0 or mc.total.item() != 0:
            raise AssertionError("P0.4: TwoFModel state mutated on D5 error!")

    # Verify zero CUDA context poisoning on both GPUs.
    after0 = _twof_batch.score_batch(ref0, tst0).raw.detach().clone()
    after1 = _twof_batch.score_batch(ref1, tst1).raw.detach().clone()
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    _assert_bitwise_equal(base0, after0, "P0.4.post_poison_cuda0")
    _assert_bitwise_equal(base1, after1, "P0.4.post_poison_cuda1")

    report = {
        "cell": "P0.4",
        "cases_checked": len(pre_cases),
        "planted_op_counter_caught": len(planted_counter.cuda_ops) > 0,
        "functional_ops_launched_before_error": kernel_before_error,
        "context_clean_after": True,
    }
    print("CELL_RESULT " + json.dumps(report, sort_keys=True), flush=True)
    if kernel_before_error:
        raise AssertionError(
            f"P0.4 FAILED: CUDA ops launched before rejecting mixed-device inputs: {kernel_before_error}"
        )
    return report


# ---------------------------------------------------------------------------
# P0.5: Side-Stream + Cold/Warm Cache + 8-Thread Barrier + Mid-Epoch .to + CVD=1,0
# ---------------------------------------------------------------------------


def _install_nosync_cache_mutant() -> None:
    """Omit just the publication barrier in the isolated mutant process."""
    import inspect
    import textwrap
    from torch2fmodel import reducers

    method = reducers._CudaTableCache.__call__
    source = textwrap.dedent(inspect.getsource(method))
    barrier = "stream.synchronize()"
    if source.count(barrier) != 1:
        raise AssertionError("Expected exactly one CUDA table upload barrier")
    namespace = {}
    exec(source.replace(barrier, "pass"), vars(reducers), namespace)
    reducers._CudaTableCache.__call__ = namespace["__call__"]


def run_p0_5_body(*, drop_cache_sync: bool = False) -> dict[str, Any]:
    import torch
    import torch2fmodel as twof
    from torch2fmodel import batch as _twof_batch, score as _twof_score

    preflight = check_preflight()
    if drop_cache_sync:
        _install_nosync_cache_mutant()
    has_tm = importlib.util.find_spec("torchmetrics") is not None
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=True, length=16_384, seed=4426)
    target_cpu = ref_cpu.double() / 32768.0
    preds_cpu = (tst_cpu / 32768.0).clamp(-1.0, 1.0)

    # Aligned baselines.
    with torch.cuda.device(0):
        base0 = _twof_batch.score_batch(ref_cpu.to(dev0), tst_cpu.to(dev0), chunk_frames=7).raw.detach().clone()
        t0_p = preds_cpu.to(dev0).requires_grad_(True)
        t0_out = twof.two_f_model(t0_p, target_cpu.to(dev0), channel_dim=-2, chunk_frames=7)
        t0_g, = torch.autograd.grad(t0_out.sum(), t0_p)
        torch.cuda.synchronize(0)
    with torch.cuda.device(1):
        base1 = _twof_batch.score_batch(ref_cpu.to(dev1), tst_cpu.to(dev1), chunk_frames=7).raw.detach().clone()
        t1_p = preds_cpu.to(dev1).requires_grad_(True)
        t1_out = twof.two_f_model(t1_p, target_cpu.to(dev1), channel_dim=-2, chunk_frames=7)
        t1_g, = torch.autograd.grad(t1_out.sum(), t1_p)
        torch.cuda.synchronize(1)

    # 5A: Side stream s1 on cuda:1 while current_device == 0, with delayed default_stream(1).
    sleep_cycles = 400_000_000
    s1 = torch.cuda.Stream(device=1)
    with torch.cuda.device(1):
        ref1 = ref_cpu.to(dev1)
        tst1 = tst_cpu.to(dev1)
        torch.cuda.synchronize(1)

    # Planted unsynchronized H2D negative control on delayed default_stream(1) vs s1:
    # Fill dst with sentinel 999.0; enqueue fixed GPU sleep + async H2D of 1.0 on default_stream(1);
    # read dst immediately on s1 without synchronization -> s1 observes 999.0 (stale!).
    if not drop_cache_sync:
        with torch.cuda.device(1):
            src_pinned = torch.ones((4096,), dtype=torch.float64, pin_memory=True)
            dst = torch.full((4096,), 999.0, dtype=torch.float64, device=dev1)
            probe = torch.empty_like(dst)
            torch.cuda.synchronize(1)
            def1 = torch.cuda.default_stream(1)
            with torch.cuda.stream(def1):
                torch.cuda._sleep(sleep_cycles)
                dst.copy_(src_pinned, non_blocking=True)
            with torch.cuda.stream(s1):
                probe.copy_(dst)
            s1.synchronize()
            def1.synchronize()
            stale_observed = bool((probe.cpu() == 999.0).all().item())
            final_copied = bool((dst.cpu() == 1.0).all().item())
            if not (stale_observed and final_copied):
                raise AssertionError(
                    f"P0.5 planted side-stream race control did not trigger as expected: "
                    f"stale={stale_observed}, final={final_copied}"
                )

    # Now test warm-pinned / cold-CUDA & fully warm cache on side stream s1 with delayed
    # default_stream(1) and current=0 (base1 above already populated _pinned).
    cache_states = []
    for mode, expected in (("warm_pinned_cold_cuda", "warm-pinned / cold-CUDA"), ("fully_warm", "fully warm")):
        if mode == "warm_pinned_cold_cuda":
            _clear_all_cuda_caches()
        observed = _classify_cuda_cache_state(_cuda_cache_state_snapshot())
        if observed != expected:
            raise AssertionError(f"P0.5 side-stream cache state {observed}, expected {expected}")
        cache_states.append(observed)
        mutant = drop_cache_sync and mode == "warm_pinned_cold_cuda"
        with torch.cuda.device(1):
            def1 = torch.cuda.default_stream(1)
            with torch.cuda.stream(def1):
                torch.cuda._sleep(sleep_cycles)
        torch.cuda.set_device(0)
        if mutant:
            print("P0_5_COLD_SIDE_STREAM_ENTER", flush=True)
        try:
            with torch.cuda.stream(s1), torch.cuda.device(0):
                if torch.cuda.current_device() != 0 or torch.cuda.current_stream(1) != s1:
                    raise AssertionError("P0.5 side-stream setup failed")
                sc = _twof_batch.score_batch(ref1, tst1, chunk_frames=7)
                if torch.cuda.current_device() != 0:
                    raise AssertionError(f"P0.5 side-stream ({mode}) leaked current_device")
                if torch.cuda.current_stream(1) != s1:
                    raise AssertionError(f"P0.5 side-stream ({mode}) leaked current_stream(1)")
            s1.synchronize()
            torch.cuda.synchronize(1)
            _assert_bitwise_equal(base1, sc.raw, f"P0.5.side_stream.{mode}")
        except (AssertionError, ValueError) as exc:
            if mutant and _is_expected_unsync_mutant_failure(type(exc).__name__, str(exc)):
                payload = {
                    "caught": True,
                    "stage": "side_stream_cold_check",
                    "mode": mode,
                    "exc_type": type(exc).__name__,
                    "message": str(exc),
                }
                print("P0_5_MUTANT_CAUGHT " + json.dumps(payload, sort_keys=True), flush=True)
            raise
        if mutant:
            print("P0_5_COLD_SIDE_STREAM_EXIT", flush=True)
            return {"cell": "P0.5_mutant_nosync", "unexpected_pass": True}

    # 5B: 8-thread multi-GPU barrier (cold caches, opposite current_device per thread).
    _clear_all_cuda_caches()
    barrier = threading.Barrier(8)
    thread_errors: list[str] = []
    thread_results: dict[int, tuple[Any, Any]] = {}

    def _worker(tid: int):
        try:
            target = 0 if tid < 4 else 1
            ambient = 1 - target
            dev = torch.device("cuda", target)
            torch.cuda.set_device(ambient)
            p_in = preds_cpu.to(dev).requires_grad_(True)
            t_in = target_cpu.to(dev)
            barrier.wait(timeout=30)
            out = twof.two_f_model(p_in, t_in, channel_dim=-2, chunk_frames=7)
            g, = torch.autograd.grad(out.sum(), p_in)
            torch.cuda.synchronize(target)
            if torch.cuda.current_device() != ambient:
                raise AssertionError(f"thread {tid}: current_device leaked to {torch.cuda.current_device()}")
            thread_results[tid] = (out.detach().clone(), g.detach().clone())
        except Exception:
            thread_errors.append(f"tid={tid}: {traceback.format_exc()}")

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=90)
    if thread_errors:
        raise AssertionError(f"P0.5 8-thread barrier failed: {thread_errors}")
    if len(thread_results) != 8:
        raise AssertionError(f"P0.5 8-thread barrier incomplete: {len(thread_results)}/8")
    for tid in range(8):
        ref_out, ref_g = (t0_out, t0_g) if tid < 4 else (t1_out, t1_g)
        _assert_bitwise_equal(ref_out, thread_results[tid][0], f"P0.5.thread{tid}.out")
        _assert_bitwise_equal(ref_g, thread_results[tid][1], f"P0.5.thread{tid}.grad")

    # 5C: TwoFModel .to("cuda:1") mid-epoch + cross-GPU merge_state.
    mid_epoch_ok = False
    if has_tm:
        ex_p, ex_t = _make_distinct_norm_examples(4, length=16_384, seed=4427)
        torch.cuda.set_device(0)
        ref_all = twof.two_f_model(ex_p.to(dev0), ex_t.to(dev0), channel_dim=-2, chunk_frames=7).mean()

        m = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev0)
        m.update(ex_p[:2].to(dev0), ex_t[:2].to(dev0))
        m.to(dev1)
        if m.sum_score.device != dev1 or m.total.device != dev1:
            raise AssertionError("P0.5 mid-epoch .to(cuda:1) failed to move state")
        if m.sum_score.dtype != torch.float64 or m.total.dtype != torch.int64:
            raise AssertionError("P0.5 mid-epoch .to(cuda:1) corrupted state dtypes")
        m.update(ex_p[2:].to(dev1), ex_t[2:].to(dev1))
        if torch.cuda.current_device() != 0:
            raise AssertionError("P0.5 mid-epoch update leaked current_device")
        comp = m.compute()
        if comp.device != dev1 or torch.cuda.current_device() != 0:
            raise AssertionError("P0.5 mid-epoch compute wrong device or leaked current_device")
        torch.testing.assert_close(comp.cpu(), ref_all.cpu(), atol=1e-12, rtol=0.0)
        m.reset()
        if m.sum_score.device != dev1 or m.sum_score.item() != 0.0 or m.total.item() != 0:
            raise AssertionError("P0.5 mid-epoch reset failed")
        m.update(ex_p[:1].to(dev1), ex_t[:1].to(dev1))
        comp2 = m.compute()
        ref_first = twof.two_f_model(ex_p[:1].to(dev1), ex_t[:1].to(dev1), channel_dim=-2, chunk_frames=7).mean()
        torch.testing.assert_close(comp2.cpu(), ref_first.cpu(), atol=1e-12, rtol=0.0)

        # Cross-GPU merge_state (both directions + state_dict form) under ambient 0 and 1.
        for ambient in (0, 1):
            torch.cuda.set_device(ambient)
            ma = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev0)
            mb = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(dev1)
            ma.update(ex_p[:1].to(dev0), ex_t[:1].to(dev0))
            mb.update(ex_p[1:].to(dev1), ex_t[1:].to(dev1))
            r0 = ma.clone()
            r0.merge_state(mb)
            r1 = mb.clone()
            r1.merge_state(ma)
            r1_dict = mb.clone()
            r1_dict.merge_state({"sum_score": ma.sum_score, "total": ma.total})
            if torch.cuda.current_device() != ambient:
                raise AssertionError(f"P0.5 cross-GPU merge_state leaked current_device under ambient={ambient}")
            if ma.total.item() != 1 or mb.total.item() != 3:
                raise AssertionError("P0.5 merge_state mutated source metric!")
            if r0.compute().device != dev0 or r1.compute().device != dev1 or r1_dict.compute().device != dev1:
                raise AssertionError("P0.5 merge_state changed receiver device!")
            torch.testing.assert_close(r0.compute().cpu(), ref_all.cpu(), atol=1e-12, rtol=0.0)
            torch.testing.assert_close(r1.compute().cpu(), ref_all.cpu(), atol=1e-12, rtol=0.0)
            torch.testing.assert_close(r1_dict.compute().cpu(), ref_all.cpu(), atol=1e-12, rtol=0.0)
        mid_epoch_ok = True

    torch.cuda.set_device(0)
    report = {
        "cell": "P0.5_body",
        "uuids": [d["uuid"] for d in preflight["devices"][:2]],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "side_stream_race_control_triggered": True,
        "side_stream_cold_warm_ok": True,
        "side_stream_cache_states": cache_states,
        "barrier_8_threads_ok": True,
        "mid_epoch_to_and_merge_ok": mid_epoch_ok,
    }
    print("P0_5_BODY " + json.dumps(report, sort_keys=True), flush=True)
    return report


_EXPECTED_UNSYNC_VALUE_ERROR_PHRASES = (
    "must be finite",
    "overflow the raw 2f score",
    "exceed the float64 range",
    "underflows float64",
)
_EXPECTED_UNSYNC_CUDA_FAULT_PHRASES = (
    "illegal memory access",
    "device-side assert",
    "cuda_error_assert",
    "cudaerrorillegaladdress",
    "misaligned address",
)
_DISALLOWED_MUTANT_CRASH_PHRASES = (
    "out of memory",
    "outofmemoryerror",
    "importerror",
    "modulenotfounderror",
    "preflight failed",
)


def _is_expected_unsync_mutant_failure(exc_type: str, message: str) -> bool:
    """Return True only for genuine cold side-stream race detection signatures."""
    lowered = message.lower()
    if exc_type == "AssertionError":
        return "P0.5.side_stream.warm_pinned_cold_cuda:" in message and (
            "bitwise mismatch" in lowered or "non-finite" in lowered
        )
    if exc_type == "ValueError":
        return any(phrase in lowered for phrase in _EXPECTED_UNSYNC_VALUE_ERROR_PHRASES)
    return False


def _verify_unsync_cache_mutant_result(
    returncode: int,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    """Verify the unsynchronized-cache mutant failed with an expected cold-block race signature.

    Accepts either:
    - a corroborated Python numerical/bitwise mismatch marker (`P0_5_MUTANT_CAUGHT`) emitted
      inside the cold side-stream block, or
    - a specific assert, illegal access or misaligned address signature with
      rc 1, -6, or 134 strictly between `P0_5_COLD_SIDE_STREAM_ENTER`
      and `P0_5_COLD_SIDE_STREAM_EXIT`.

    Always rejects exit 0, ImportError, OOM, preflight failures, SIGKILL, and failures
    outside the cold side-stream block.
    """
    if returncode == 0:
        raise AssertionError(
            "Unsynchronized-cache mutant was NOT caught by the real side-stream check (exit 0)!\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )

    stderr_lower = stderr.lower()
    for forbidden in _DISALLOWED_MUTANT_CRASH_PHRASES:
        if forbidden in stderr_lower:
            raise AssertionError(
                f"Unsynchronized-cache mutant hit disallowed crash ({forbidden!r}, rc={returncode}); "
                f"refusing to credit unrelated failure:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            )
    if returncode == -9:
        raise AssertionError(
            f"Unsynchronized-cache mutant was killed by SIGKILL (rc={returncode}); "
            f"refusing to credit external kill:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        )

    stdout_lines = stdout.splitlines()
    entered = any(line.strip() == "P0_5_COLD_SIDE_STREAM_ENTER" for line in stdout_lines)
    exited = any(line.strip() == "P0_5_COLD_SIDE_STREAM_EXIT" for line in stdout_lines)

    marker: dict[str, Any] | None = None
    for line in stdout_lines:
        if line.startswith("P0_5_MUTANT_CAUGHT "):
            raw_json = line.removeprefix("P0_5_MUTANT_CAUGHT ")
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                raise AssertionError(
                    f"Malformed P0_5_MUTANT_CAUGHT marker: {raw_json!r}"
                ) from exc
            if isinstance(parsed, dict):
                marker = parsed

    if not entered or exited:
        raise AssertionError(
            f"Unsynchronized-cache mutant failure occurred outside the cold side-stream block "
            f"(entered={entered}, exited={exited}, rc={returncode}):\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )

    if marker is not None:
        exc_type = marker.get("exc_type")
        message = marker.get("message")
        if (
            marker.get("caught") is not True
            or marker.get("stage") != "side_stream_cold_check"
            or marker.get("mode") != "warm_pinned_cold_cuda"
            or returncode != 1
            or not isinstance(exc_type, str)
            or not isinstance(message, str)
            or not _is_expected_unsync_mutant_failure(exc_type, message)
        ):
            raise AssertionError(
                f"Unsynchronized-cache mutant reported an unexpected failure signature: {marker!r}"
            )
        expected_trace_line = f"{exc_type}: {message}"
        if expected_trace_line not in stderr:
            raise AssertionError(
                f"Unsynchronized-cache mutant stderr does not corroborate marker {expected_trace_line!r}:\n"
                f"stderr:\n{stderr}"
            )
        return {
            "caught": True,
            "detection_kind": "python_check",
            "returncode": returncode,
            "exc_type": exc_type,
            "message": message,
            "stage": marker["stage"],
        }

    # Unsynchronized H2D of int64 index tables frequently triggers a sticky CUDA fault
    # (e.g. device-side assert / illegal memory access / SIGABRT rc=-6) inside the cold block.
    if returncode in (1, -6, 134):
        for phrase in _EXPECTED_UNSYNC_CUDA_FAULT_PHRASES:
            if phrase in stderr_lower:
                return {
                    "caught": True,
                    "detection_kind": "cuda_fault",
                    "returncode": returncode,
                    "matched_phrase": phrase,
                    "stage": "side_stream_cold_check",
                }

    raise AssertionError(
        f"Unsynchronized-cache mutant subprocess exited non-zero (rc={returncode}) "
        f"without an expected Python or CUDA-fault race signature (refusing to credit arbitrary crash):\n"
        f"stdout:\n{stdout}\nstderr:\n{stderr}"
    )


def run_p0_5_orchestrated() -> dict[str, Any]:
    """Run P0.5 in default GPU order AND under CUDA_VISIBLE_DEVICES=1,0."""
    def _run_env(cvd: str | None) -> dict[str, Any]:
        env = dict(os.environ)
        if cvd is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = cvd
        p = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).resolve()), "_cell", "P0.5_body"],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        if p.returncode != 0:
            raise RuntimeError(f"P0.5 (CVD={cvd}) failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}")
        for line in p.stdout.splitlines():
            if line.startswith("P0_5_BODY "):
                return json.loads(line.removeprefix("P0_5_BODY "))
        raise RuntimeError(f"P0.5 (CVD={cvd}) missing output:\n{p.stdout}\n{p.stderr}")

    default_res = _run_env(None)
    swapped_res = _run_env("1,0")
    if swapped_res["uuids"] != list(reversed(default_res["uuids"])):
        raise AssertionError(
            f"CUDA_VISIBLE_DEVICES=1,0 did not swap GPU UUIDs: default={default_res['uuids']}, swapped={swapped_res['uuids']}"
        )

    # Planted mutant negative control: omit stream.synchronize() from _CudaTableCache.__call__
    # in an isolated subprocess and verify the real cold side-stream check catches the race
    # with the exact expected failure signature (refusing arbitrary crashes like ImportError/OOM).
    # This isolated negative control can deliberately trigger a GPU error
    # (including Xid 43). Correlate health alerts with the cold-block markers.
    mp_res = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), "_cell", "P0.5_mutant_nosync"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    mutant_verification = _verify_unsync_cache_mutant_result(
        mp_res.returncode, mp_res.stdout, mp_res.stderr
    )
    err_tail = (mp_res.stderr or mp_res.stdout).strip().splitlines()[-3:]

    summary = {
        "cell": "P0.5",
        "default_order": default_res,
        "swapped_order_1_0": swapped_res,
        "uuids_swapped": True,
        "unsync_cache_mutant_caught": mutant_verification["caught"],
        "unsync_cache_mutant_rc": mp_res.returncode,
        "unsync_cache_mutant_signature": mutant_verification,
        "unsync_cache_mutant_tail": err_tail,
    }
    print("CELL_RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# P0.6: 2-Rank Real NCCL DDP Smoke (mp.spawn, backend="nccl", 60s watchdog)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _p0_6_worker(rank: int, world_size: int, port: int, out_path: str) -> None:
    import torch
    import torch.distributed as dist
    import torch2fmodel as twof
    from torch2fmodel import batch as _twof_batch, score as _twof_score

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

    dev = torch.device("cuda", rank)
    ex_p, ex_t = _make_distinct_norm_examples(4, length=16_384, seed=4428)

    # First check: LOCAL_RANK=1 WITHOUT torch.cuda.set_device(1)!
    # Keep current_device == 0 on rank 1 BEFORE init_process_group and throughout scenario 5.
    torch.cuda.set_device(0)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    rank_report: dict[str, Any] = {"rank": rank}
    try:
        # Scenario 5 FIRST while rank 1 still has current_device == 0!
        # Rank 0 takes example 0; rank 1 takes examples 1..3 (unequal!).
        m_noset = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=True).to(dev)
        if rank == 0:
            m_noset.update(ex_p[:1].to(dev), ex_t[:1].to(dev))
        else:
            m_noset.update(ex_p[1:].to(dev), ex_t[1:].to(dev))
        comp_noset = m_noset.compute()
        rank_report["no_set_device_current_device_after"] = torch.cuda.current_device()
        rank_report["no_set_device_compute"] = float(comp_noset.item())
        rank_report["no_set_device_dtypes"] = [str(m_noset.sum_score.dtype), str(m_noset.total.dtype)]
        if rank == 1 and torch.cuda.current_device() != 0:
            raise AssertionError(
                f"Rank 1 without set_device(1) leaked current_device to {torch.cuda.current_device()}"
            )

        # Now set each rank to its own device for standard DDP scenarios.
        torch.cuda.set_device(rank)

        # Scenario 1: Equal batches (2 on rank 0, 2 on rank 1).
        m_eq = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=True).to(dev)
        if rank == 0:
            m_eq.update(ex_p[:2].to(dev), ex_t[:2].to(dev))
        else:
            m_eq.update(ex_p[2:].to(dev), ex_t[2:].to(dev))
        # Cast to float16/float32 via .float() to verify float64/int64 preservation under DDP.
        m_eq.float()
        rank_report["equal_dtypes_before"] = [str(m_eq.sum_score.dtype), str(m_eq.total.dtype)]
        comp_eq = m_eq.compute()
        rank_report["equal_compute"] = float(comp_eq.item())
        rank_report["equal_dtypes_after"] = [str(m_eq.sum_score.dtype), str(m_eq.total.dtype)]

        # Scenario 2: Unequal batches (1 on rank 0, 3 on rank 1) + sync_on_compute=False check.
        m_uneq = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=True).to(dev)
        m_nosync = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=False).to(dev)
        if rank == 0:
            m_uneq.update(ex_p[:1].to(dev), ex_t[:1].to(dev))
            m_nosync.update(ex_p[:1].to(dev), ex_t[:1].to(dev))
        else:
            m_uneq.update(ex_p[1:].to(dev), ex_t[1:].to(dev))
            m_nosync.update(ex_p[1:].to(dev), ex_t[1:].to(dev))
        rank_report["unequal_compute"] = float(m_uneq.compute().item())
        rank_report["nosync_compute"] = float(m_nosync.compute().item())

        # Scenario 3: Empty rank 0 (0 updates on rank 0, 2 on rank 1).
        m_e0 = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=True).to(dev)
        if rank == 1:
            m_e0.update(ex_p[2:].to(dev), ex_t[2:].to(dev))
        rank_report["empty_rank0_compute"] = float(m_e0.compute().item())

        # Scenario 4: Empty rank 1 (2 on rank 0, 0 updates on rank 1).
        m_e1 = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=True).to(dev)
        if rank == 0:
            m_e1.update(ex_p[:2].to(dev), ex_t[:2].to(dev))
        rank_report["empty_rank1_compute"] = float(m_e1.compute().item())

        # Scenario 6: reset() + second-epoch recompute.
        m_eq.reset()
        rank_report["reset_state"] = [float(m_eq.sum_score.item()), int(m_eq.total.item())]
        if rank == 0:
            m_eq.update(ex_p[1:2].to(dev), ex_t[1:2].to(dev))
        else:
            m_eq.update(ex_p[3:4].to(dev), ex_t[3:4].to(dev))
        rank_report["epoch2_compute"] = float(m_eq.compute().item())

        # Planted negative control: CPU-state metric under NCCL must fail cleanly!
        m_cpu = twof.TwoFModel(channel_dim=-2, chunk_frames=7, sync_on_compute=True)
        m_cpu.update(ex_p[:1], ex_t[:1])
        cpu_failed = False
        cpu_err = None
        try:
            _ = m_cpu.compute()
        except RuntimeError as exc:
            if "cpu" not in str(exc).lower() or "backend" not in str(exc).lower():
                raise
            cpu_failed = True
            cpu_err = f"{type(exc).__name__}: {exc}"
        rank_report["planted_cpu_state_nccl_failed"] = cpu_failed
        rank_report["planted_cpu_state_nccl_error"] = cpu_err

        dist.barrier()
    finally:
        dist.destroy_process_group()

    Path(f"{out_path}.rank{rank}.json").write_text(json.dumps(rank_report, indent=2), encoding="utf-8")


def _verify_distributed_rank_results(
    r0: dict[str, Any],
    r1: dict[str, Any],
    refs: dict[str, float],
    *,
    tol: float = 1e-11,
) -> None:
    """Validate two-rank distributed metric outputs, rejecting NaN/Inf before any comparison."""
    required_refs = ("ref_all", "ref_first2", "ref_last2", "ref_r0_1", "ref_r1_3", "ref_epoch2")
    for key in required_refs:
        val = refs.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise AssertionError(f"Distributed reference {key!r} is non-finite or invalid: {val!r}")

    unweighted_mean = 0.5 * (refs["ref_r0_1"] + refs["ref_r1_3"])
    unweighted_gap = abs(unweighted_mean - refs["ref_all"])
    if not math.isfinite(unweighted_gap) or unweighted_gap < 1.0:
        raise AssertionError(
            f"Unweighted-mean negative control invalid or not distinct enough: gap={unweighted_gap!r}"
        )

    for rk_name, rk in (("rank0", r0), ("rank1", r1)):
        _assert_finite_close(
            rk["no_set_device_compute"], refs["ref_all"], tol=tol, label=f"P0.6 {rk_name} no_set_device"
        )
        _assert_finite_close(
            rk["equal_compute"], refs["ref_all"], tol=tol, label=f"P0.6 {rk_name} equal"
        )
        _assert_finite_close(
            rk["unequal_compute"], refs["ref_all"], tol=tol, label=f"P0.6 {rk_name} unequal"
        )
        _assert_finite_close(
            rk["empty_rank0_compute"], refs["ref_last2"], tol=tol, label=f"P0.6 {rk_name} empty_rank0"
        )
        _assert_finite_close(
            rk["empty_rank1_compute"], refs["ref_first2"], tol=tol, label=f"P0.6 {rk_name} empty_rank1"
        )
        _assert_finite_close(
            rk["epoch2_compute"], refs["ref_epoch2"], tol=tol, label=f"P0.6 {rk_name} epoch2"
        )
        reset_state = rk["reset_state"]
        if (
            not isinstance(reset_state, list)
            or len(reset_state) != 2
            or not isinstance(reset_state[0], (int, float))
            or isinstance(reset_state[0], bool)
            or not math.isfinite(reset_state[0])
            or reset_state[0] != 0.0
            or isinstance(reset_state[1], bool)
            or reset_state[1] != 0
        ):
            raise AssertionError(f"P0.6 {rk_name} reset_state wrong: {reset_state!r}")
        if rk["equal_dtypes_before"] != ["torch.float64", "torch.int64"]:
            raise AssertionError(f"P0.6 {rk_name} dtypes_before wrong: {rk['equal_dtypes_before']}")
        if rk["equal_dtypes_after"] != ["torch.float64", "torch.int64"]:
            raise AssertionError(f"P0.6 {rk_name} dtypes_after wrong: {rk['equal_dtypes_after']}")
        if rk["planted_cpu_state_nccl_failed"] is not True:
            raise AssertionError(f"P0.6 {rk_name}: planted CPU-state NCCL control did NOT fail!")

    _assert_finite_close(
        r0["nosync_compute"], refs["ref_r0_1"], tol=tol, label="P0.6 rank0 sync_on_compute=False"
    )
    _assert_finite_close(
        r1["nosync_compute"], refs["ref_r1_3"], tol=tol, label="P0.6 rank1 sync_on_compute=False"
    )


def run_p0_6() -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp
    import torch2fmodel as twof
    from torch2fmodel import batch as _twof_batch, score as _twof_score

    check_preflight()
    ex_p, ex_t = _make_distinct_norm_examples(4, length=16_384, seed=4428)
    with torch.cuda.device(0):
        all_scores = twof.two_f_model(ex_p.to("cuda:0"), ex_t.to("cuda:0"), channel_dim=-2, chunk_frames=7).cpu()
    if not torch.isfinite(all_scores).all().item():
        raise AssertionError(f"P0.6 single-GPU reference scores contain non-finite values: {all_scores.tolist()}")
    refs = {
        "ref_all": float(all_scores.mean().item()),
        "ref_first2": float(all_scores[:2].mean().item()),
        "ref_last2": float(all_scores[2:].mean().item()),
        "ref_r0_1": float(all_scores[:1].mean().item()),
        "ref_r1_3": float(all_scores[1:].mean().item()),
        "ref_epoch2": float(torch.stack([all_scores[1], all_scores[3]]).mean().item()),
    }

    # Planted unweighted-mean negative control: verify (mean_r0 + mean_r1)/2 differs from true weighted mean.
    unweighted_mean = 0.5 * (refs["ref_r0_1"] + refs["ref_r1_3"])
    unweighted_gap = abs(unweighted_mean - refs["ref_all"])
    if not math.isfinite(unweighted_gap) or unweighted_gap < 1.0:
        raise AssertionError(
            f"P0.6 unweighted-mean negative control not distinct enough: gap={unweighted_gap!r} "
            f"(scores={all_scores.tolist()})"
        )

    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        out_base = str(Path(tmp) / "nccl")
        mp.spawn(_p0_6_worker, args=(2, port, out_base), nprocs=2, join=True)
        r0 = json.loads(Path(f"{out_base}.rank0.json").read_text(encoding="utf-8"))
        r1 = json.loads(Path(f"{out_base}.rank1.json").read_text(encoding="utf-8"))

    _verify_distributed_rank_results(r0, r1, refs, tol=1e-11)
    try:
        _verify_distributed_rank_results({**r0, "unequal_compute": unweighted_mean}, r1, refs)
    except AssertionError as exc:
        if "rank0 unequal: mismatch" not in str(exc):
            raise
    else:
        raise AssertionError("Accepted a mean of rank means on unequal partitions")

    summary = {
        "cell": "P0.6",
        "single_gpu_scores": all_scores.tolist(),
        "ref_all": refs["ref_all"],
        "unweighted_mean_control": {"unweighted": unweighted_mean, "gap_from_weighted": unweighted_gap},
        "rank0": r0,
        "rank1": r1,
    }
    print("CELL_RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Minimal PyTorch-only torch.ldexp Reproducer (#435, zero torch2fmodel imports)
# ---------------------------------------------------------------------------

LDEXP_MINIMAL_SCRIPT = """import os, torch
print("VERSION", torch.__version__, "CUDA", torch.version.cuda, "BLOCKING", os.environ.get("CUDA_LAUNCH_BLOCKING", "0"))
print("GPUS", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() >= 2

# 1. Allocate tensors on cuda:1 with cuda:1 current, compute reference.
with torch.cuda.device(1):
    x64 = torch.ones(4, dtype=torch.float64, device="cuda:1")
    x32 = torch.ones(4, dtype=torch.float32, device="cuda:1")
    e = torch.tensor([1, -3, 0, 5], dtype=torch.int64, device="cuda:1")
    ref64 = torch.ldexp(x64, e)
    ref32 = torch.ldexp(x32, e)
    torch.cuda.synchronize(1)

# 2. Switch ambient current device to cuda:0, call torch.ldexp on cuda:1 tensors.
torch.cuda.set_device(0)
failed = False
for label, x, ref in (("float64", x64, ref64), ("float32", x32, ref32)):
    try:
        out = torch.ldexp(x, e)
        torch.cuda.synchronize(1)
        match = torch.equal(out.cpu(), ref.cpu())
        print(f"UNGUARDED_{label} values={out.cpu().tolist()} expected={ref.cpu().tolist()} match={match}")
        failed |= not match
    except Exception as exc:
        failed = True
        print(f"UNGUARDED_{label} EXCEPTION={type(exc).__name__}: {exc}")

# 3. Workaround: device guard + pow comparison (in fresh check if context survived).
try:
    with torch.cuda.device(1):
        g64 = torch.ldexp(x64, e)
        torch.cuda.synchronize(1)
    p64 = torch.pow(2.0, e.double())
    torch.cuda.synchronize(1)
    print("GUARDED_float64", g64.cpu().tolist(), "POW_UNGUARDED", p64.cpu().tolist())
    failed |= not torch.equal(g64.cpu(), ref64.cpu()) or not torch.equal(p64.cpu(), ref64.cpu())
except Exception as exc:
    failed = True
    print(f"POST_CHECK_POISONED={type(exc).__name__}: {exc}")
raise SystemExit(int(failed))
"""


def _parse_cells_arg(raw: str) -> list[str]:
    """Parse and validate a --cells CLI specification; reject empty, duplicate, or unknown cells."""
    if not isinstance(raw, str):
        raise ValueError(f"--cells must be a string, got {type(raw).__name__}")
    stripped = raw.strip()
    if not stripped:
        raise ValueError(
            f"--cells must select at least one cell (got {raw!r}; expected 'all' or subset of {ALL_CELLS})"
        )
    if stripped == "all":
        return list(ALL_CELLS)
    tokens = [part.strip() for part in stripped.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(f"--cells contains an empty entry: {raw!r}")
    unknown = [tok for tok in tokens if tok not in ALL_CELLS]
    if unknown:
        raise ValueError(
            f"--cells contains unknown cell(s) {unknown!r}; valid choices are 'all' or {ALL_CELLS}"
        )
    seen: set[str] = set()
    duplicates: list[str] = []
    for tok in tokens:
        if tok in seen and tok not in duplicates:
            duplicates.append(tok)
        seen.add(tok)
    if duplicates:
        raise ValueError(f"--cells contains duplicate cell(s) {duplicates!r}")
    return tokens


def _parse_versions_arg(raw: str) -> list[str]:
    """Parse and validate a --versions CLI specification; reject empty selections."""
    if not isinstance(raw, str):
        raise ValueError(f"--versions must be a string, got {type(raw).__name__}")
    stripped = raw.strip()
    if not stripped:
        raise ValueError(
            f"--versions must select at least one image key or reference (got {raw!r})"
        )
    tokens = [part.strip() for part in stripped.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(f"--versions contains an empty entry: {raw!r}")
    return tokens


def run_cells_local(cells: list[str]) -> int:
    """Orchestrate requested cells with isolated subprocesses and strict timeouts."""
    if not cells:
        raise ValueError("Refusing to run zero audit cells; supply at least one valid cell")
    unknown = [c for c in cells if c not in ALL_CELLS]
    if unknown:
        raise ValueError(f"Unknown audit cell(s) {unknown!r}; valid choices are {ALL_CELLS}")
    check_preflight()
    timeouts = {"P0.1": 150, "P0.2": 180, "P0.3": 120, "P0.4": 90, "P0.5": 150, "P0.6": 90}
    overall_rc = 0
    executed_cells = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for cell in cells:
            print(f"\n=== Running {cell} ===", flush=True)
            t0 = time.monotonic()
            if cell in ("P0.2", "P0.5"):
                try:
                    if cell == "P0.2":
                        run_p0_2_orchestrated(workdir)
                    else:
                        run_p0_5_orchestrated()
                    print(f"=== {cell} PASSED ({time.monotonic() - t0:.1f}s) ===", flush=True)
                except Exception as exc:
                    overall_rc = 1
                    print(f"=== {cell} FAILED ({time.monotonic() - t0:.1f}s): {exc} ===", flush=True)
            else:
                p = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "_cell", cell],
                    capture_output=True,
                    text=True,
                    timeout=timeouts[cell],
                )
                if p.stdout:
                    print(p.stdout, end="", flush=True)
                if p.stderr:
                    print(p.stderr, end="", flush=True)
                if p.returncode != 0:
                    overall_rc = 1
                    print(f"=== {cell} FAILED rc={p.returncode} ({time.monotonic() - t0:.1f}s) ===", flush=True)
                else:
                    print(f"=== {cell} PASSED ({time.monotonic() - t0:.1f}s) ===", flush=True)
            executed_cells += 1
    if executed_cells != len(cells) or executed_cells == 0:
        raise AssertionError(
            f"Expected {len(cells)} executed audit cells, observed {executed_cells}"
        )
    return overall_rc


# ---------------------------------------------------------------------------
# Modal L4:2 launcher
# ---------------------------------------------------------------------------


def _stage_repo(repo_root: Path, archive: Path, revision: str) -> tuple[str, bool]:
    """Archive committed inputs only. Record the launch checkout separately."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_root, text=True, capture_output=True, check=True
        ).stdout.strip()

    commit = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError(f"Expected a full Git commit SHA, got {commit!r}")
    dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
    git("archive", "--format=tar.gz", "-o", str(archive), commit, "--",
        "torch2fmodel", "tests", "tools", "scripts", "examples", "pyproject.toml", "PACKAGE.md",
        "LICENSE", "THIRD_PARTY_NOTICES.md", "uv.lock", ".python-version")
    return commit, dirty


def _modal_client():
    import modal
    if modal.__version__ != "1.7.0":
        raise RuntimeError(f"Expected Modal 1.7.0, got {modal.__version__}")
    return modal


def run_modal_audit(args: argparse.Namespace) -> int:
    cells = _parse_cells_arg(args.cells)
    cells_arg = ",".join(cells)
    repo_root = Path(__file__).resolve().parents[1]
    profile = PINNED_IMAGES[args.image_key]
    image_ref = profile["image"]

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "source.tar.gz"
        commit, dirty = _stage_repo(repo_root, archive, args.commit)
        source = f"commit={commit} worktree_dirty={str(dirty).lower()}"
        print(f"AUDIT_SOURCE {source} image={image_ref} cells={cells_arg}", flush=True)
        if args.dry_run:
            return 0

        modal = _modal_client()

        image = (
            modal.Image.from_registry(image_ref)
            .pip_install(
                *PACKAGES,
                extra_options="--break-system-packages",
            )
            .add_local_file(archive, remote_path="/inputs/source.tar.gz")
        )
        app = modal.App("torch2fmodel-multigpu-audit")
        started, start_iso = time.time(), _utc_now()
        status = None
        with modal.enable_output(), app.run():
            sandbox = modal.Sandbox.create(
                "sleep",
                str(args.timeout),
                app=app,
                image=image,
                gpu="L4:2",
                cpu=(4, 4),
                memory=(16384, 16384),
                timeout=args.timeout,
            )
            try:
                print(
                    f"app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} "
                    f"image={image_ref} gpu=L4:2 cells={cells_arg}",
                    flush=True,
                )
                cmd = (
                    "set -eu; mkdir /tmp/audit; cd /tmp/audit; "
                    "tar -xzf /inputs/source.tar.gz; "
                    # Build from the committed tree without fetching dependencies.
                    # Move the package away so no child can import it from cwd.
                    "python -m pip install --no-index --no-build-isolation --no-deps --break-system-packages .; "
                    "mv torch2fmodel /tmp/expected-package; "
                    "installed=$(python -I -c 'from pathlib import Path; import torch2fmodel; "
                    "print(Path(torch2fmodel.__file__).resolve().parent)'); "
                    "diff -r -x __pycache__ /tmp/expected-package \"$installed\"; "
                    "echo INSTALLED_PACKAGE \"$installed\"; "
                    f"python -u tools/multigpu_audit.py run --cells {shlex.quote(cells_arg)}"
                )
                if args.also_pytest_audit:
                    cmd += " && python -u -m unittest tests/test_cuda_multigpu_audit.py -v"
                if args.also_existing_multigpu:
                    cmd += (
                        " && python -u -m unittest"
                        " tests/test_cuda_multigpu.py"
                        " tests/test_constants_parity.py"
                        " tests/test_score.py"
                        " tests/test_compile_contract.py"
                        " tests/test_reducers.py"
                        " tests/test_batch.py"
                        " tests/test_ambient.py"
                        " tests/test_api.py -v"
                        " && CUDA_VISIBLE_DEVICES='' python -u -m unittest tests/test_cuda_multigpu_audit.py -v"
                    )
                proc = sandbox.exec("sh", "-c", cmd)
                for line in proc.stdout:
                    print(line, end="", flush=True)
                for line in proc.stderr:
                    print(line, end="", flush=True)
                status = proc.wait()
            finally:
                sandbox.terminate()
                wall = time.time() - started
                l4_s = wall * 2.0
                est_usd = math.ceil(l4_s * L4_USD_PER_GPU_SEC * 100.0) / 100.0
                print(
                    f"LEDGER platform=modal app={app.app_id} sandbox={sandbox.object_id} "
                    f"{source} gpu=L4:2 image_key={args.image_key} image={image_ref} cells={cells_arg} "
                    f"start={start_iso} exit={status} "
                    f"wall_seconds={wall:.2f} l4_seconds={l4_s:.1f} est_usd={est_usd:.2f}",
                    flush=True,
                )
    return 0 if status == 0 else (status or 1)


def run_modal_ldexp_repro(args: argparse.Namespace) -> int:
    keys = _parse_versions_arg(args.versions)
    modal = _modal_client()

    overall = 0
    for key in keys:
        if key in PINNED_IMAGES:
            image_ref = PINNED_IMAGES[key]["image"]
        else:
            image_ref = key  # Allow ad-hoc explicit digest/tag for upstream verification.
        image = modal.Image.from_registry(image_ref)
        app = modal.App("torch2fmodel-ldexp-repro")
        started, start_iso = time.time(), _utc_now()
        status = None
        with modal.enable_output(), app.run():
            sandbox = modal.Sandbox.create(
                "sleep",
                "180",
                app=app,
                image=image,
                gpu="L4:2",
                cpu=(2, 2),
                memory=(8192, 8192),
                timeout=180,
            )
            try:
                print(
                    f"\n--- LDEXP_REPRO key={key} image={image_ref} app={app.app_id} sandbox={sandbox.object_id} ---",
                    flush=True,
                )
                # Run BOTH non-blocking and CUDA_LAUNCH_BLOCKING=1 in separate fresh python processes!
                script_escaped = LDEXP_MINIMAL_SCRIPT
                cmd = (
                    "set -e\nfailed=0\ncat <<'PYEOF' > /tmp/repro_ldexp.py\n"
                    f"{script_escaped}\n"
                    "PYEOF\n"
                    "echo '=== MODE: async (CUDA_LAUNCH_BLOCKING=0) ==='\n"
                    "CUDA_LAUNCH_BLOCKING=0 python -u /tmp/repro_ldexp.py || failed=1\n"
                    "echo '=== MODE: blocking (CUDA_LAUNCH_BLOCKING=1) ==='\n"
                    "CUDA_LAUNCH_BLOCKING=1 python -u /tmp/repro_ldexp.py || failed=1\n"
                    "echo '=== MODE: blocking single-call full traceback ==='\n"
                    "CUDA_LAUNCH_BLOCKING=1 python -u -c '"
                    "import torch; "
                    "x = torch.ones(4, dtype=torch.float64, device=\"cuda:1\"); "
                    "e = torch.tensor([1, -3, 0, 5], dtype=torch.int64, device=\"cuda:1\"); "
                    "torch.cuda.set_device(0); "
                    "y = torch.ldexp(x, e); "
                    "torch.cuda.synchronize(1); "
                    "print(\"SILENT_RESULT\", y.cpu().tolist()); "
                    "torch.testing.assert_close(y.cpu(), torch.tensor([2., .125, 1., 32.], dtype=torch.float64), atol=0, rtol=0)"
                    "' 2>&1 || failed=1\n"
                    "exit \"$failed\"\n"
                )
                proc = sandbox.exec("sh", "-c", cmd)
                for line in proc.stdout:
                    print(line, end="", flush=True)
                for line in proc.stderr:
                    print(line, end="", flush=True)
                status = proc.wait()
            finally:
                sandbox.terminate()
                wall = time.time() - started
                l4_s = wall * 2.0
                est_usd = math.ceil(l4_s * L4_USD_PER_GPU_SEC * 100.0) / 100.0
                print(
                    f"LEDGER platform=modal purpose=ldexp_repro key={key} app={app.app_id} "
                    f"sandbox={sandbox.object_id} gpu=L4:2 start={start_iso} exit={status} "
                    f"wall_seconds={wall:.2f} l4_seconds={l4_s:.1f} est_usd={est_usd:.2f}",
                    flush=True,
                )
        if status is None:  # app.run() swallows Ctrl-C. Do not rent the next pair.
            raise KeyboardInterrupt
        if status != 0:
            overall = 1
    return overall


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run P0 cells on the local >=2-GPU CUDA machine")
    p_run.add_argument("--cells", default="all", help="Comma-separated cells (P0.1..P0.6) or 'all'")

    p_modal = sub.add_parser("modal", help="Run P0 cells in a Modal L4:2 sandbox")
    p_modal.add_argument("--commit", default="HEAD", help="Git revision to stage (excludes local edits)")
    p_modal.add_argument("--dry-run", action="store_true", help="Archive the commit without allocating GPUs")
    p_modal.add_argument("--cells", default="all", help="Comma-separated cells (P0.1..P0.6) or 'all'")
    p_modal.add_argument("--image-key", choices=tuple(PINNED_IMAGES), default=DEFAULT_IMAGE_KEY)
    p_modal.add_argument("--timeout", type=int, default=420,
                         help=f"Modal sandbox timeout seconds, at most {MAX_TIMEOUT}")
    p_modal.add_argument("--also-pytest-audit", action="store_true")
    p_modal.add_argument("--also-existing-multigpu", action="store_true")

    p_ldexp = sub.add_parser("ldexp-repro", help="Run minimal PyTorch-only torch.ldexp repro on Modal L4:2")
    p_ldexp.add_argument(
        "--versions",
        default=",".join(PINNED_IMAGES.keys()),
        help="Comma-separated keys from PINNED_IMAGES or explicit image refs",
    )

    p_cell = sub.add_parser("_cell", help="Internal isolated cell worker")
    p_cell.add_argument("name")
    p_cell.add_argument("--out", type=Path, default=None)
    p_cell.add_argument("--in", dest="in_path", type=Path, default=None)
    p_cell.add_argument("--index", type=int, default=0)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        try:
            cells = _parse_cells_arg(args.cells)
        except ValueError as exc:
            parser.error(str(exc))
        return run_cells_local(cells)
    if args.cmd == "modal":
        if not 0 < args.timeout <= MAX_TIMEOUT:
            parser.error(f"--timeout must be between 1 and {MAX_TIMEOUT} seconds")
        try:
            _parse_cells_arg(args.cells)
        except ValueError as exc:
            parser.error(str(exc))
        return run_modal_audit(args)
    if args.cmd == "ldexp-repro":
        try:
            _parse_versions_arg(args.versions)
        except ValueError as exc:
            parser.error(str(exc))
        return run_modal_ldexp_repro(args)
    if args.cmd == "_cell":
        if args.name == "P0.1":
            run_p0_1()
            return 0
        if args.name == "P0.2_census":
            run_p0_2_census(args.out)
            return 0
        if args.name == "P0.2_ctrl_ldexp":
            print("CTRL_RESULT " + json.dumps(run_p0_2_control("ldexp"), sort_keys=True), flush=True)
            return 0
        if args.name == "P0.2_ctrl_add":
            print("CTRL_RESULT " + json.dumps(run_p0_2_control("add"), sort_keys=True), flush=True)
            return 0
        if args.name == "P0.2_replay_batch":
            entries = [e for e in _load_entries(args.in_path, "cuda:1") if "ldexp" not in e["op"]]
            for idx, e in enumerate(entries[args.index:]):
                print(f"TRY_IDX {idx} {e['op']}", flush=True)
                res = run_p0_2_replay_single(e)
                print("REPLAY_ROW " + json.dumps(res, sort_keys=True), flush=True)
                if res.get("status") == "FAILED_EXCEPTION":
                    # Stop immediately so any CUDA context poisoning does not cascade.
                    return 2
            return 0
        if args.name == "P0.2_replay_one":
            entry = _load_entries(args.in_path, "cuda:1")[args.index]
            print("REPLAY_ONE " + json.dumps(run_p0_2_replay_single(entry), sort_keys=True), flush=True)
            return 0
        if args.name == "P0.3":
            run_p0_3()
            return 0
        if args.name == "P0.3_process_cold":
            print("P0_3_PROCESS_COLD " + json.dumps(_run_p0_3_process_cold_check(), sort_keys=True), flush=True)
            return 0
        if args.name == "P0.4":
            run_p0_4()
            return 0
        if args.name == "P0.5_body":
            run_p0_5_body()
            return 0
        if args.name == "P0.5_mutant_nosync":
            run_p0_5_body(drop_cache_sync=True)
            return 0
        if args.name == "P0.6":
            run_p0_6()
            return 0
        raise ValueError(f"Unknown internal cell: {args.name}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

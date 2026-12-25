"""Fast TwoFModel dtype-cast hardening tests, constants parity, and CUDA lifecycle suite.

CPU tests run in PR CI (<50 ms) in both Torch-only and [metrics] environments.
CUDA tests run on Modal L4 (and under tools/cuda_audit.py).
"""
from __future__ import annotations

import contextlib
import importlib.util
import struct
import unittest
import warnings
from typing import Any

import torch
from torch import Tensor

import torch2fmodel as twof
from torch2fmodel import _basic_bands, batch, excitation, power, reducers, temporal

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    import torchmetrics
    from torchmetrics import MetricCollection

SCORE_BUDGET = 4e-8


def _ordered_ieee_int(bits: int, width: int) -> int:
    sign_mask = 1 << (width - 1)
    if bits & sign_mask:
        return (~bits) & ((1 << width) - 1)
    return bits | sign_mask


def _raw_view(tensor: Tensor) -> tuple[Tensor, int]:
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    size = flat.element_size()
    if size == 4:
        return flat.view(torch.uint32), 32
    if size == 8:
        return flat.view(torch.uint64), 64
    if size == 2:
        return flat.view(torch.uint16), 16
    if size == 1:
        return flat.view(torch.uint8), 8
    raise TypeError(f"Unsupported tensor element size {size} for dtype {tensor.dtype}")


def bitwise_diff(lhs: Tensor, rhs: Tensor) -> dict[str, Any] | None:
    """Return None if lhs and rhs have identical shape, dtype, and bit pattern, else a summary."""
    if lhs.dtype != rhs.dtype or lhs.shape != rhs.shape:
        return {
            "mismatch_kind": "meta",
            "lhs_dtype": str(lhs.dtype),
            "rhs_dtype": str(rhs.dtype),
            "lhs_shape": list(lhs.shape),
            "rhs_shape": list(rhs.shape),
        }
    lhs_raw, width = _raw_view(lhs)
    rhs_raw, _ = _raw_view(rhs)
    diff_mask = lhs_raw != rhs_raw
    if not diff_mask.any().item():
        return None

    indices = diff_mask.nonzero(as_tuple=False).reshape(-1)
    lhs_flat = lhs.detach().cpu().contiguous().reshape(-1)
    rhs_flat = rhs.detach().cpu().contiguous().reshape(-1)
    is_float = lhs.is_floating_point()
    hex_digits = width // 4

    max_ulp = 0
    max_abs = 0.0
    worst_idx = int(indices[0].item())
    worst_lhs_bits = int(lhs_raw[worst_idx].item())
    worst_rhs_bits = int(rhs_raw[worst_idx].item())

    for idx in indices.tolist():
        lb = int(lhs_raw[idx].item())
        rb = int(rhs_raw[idx].item())
        if is_float:
            lv = float(lhs_flat[idx].item())
            rv = float(rhs_flat[idx].item())
            ulp = abs(_ordered_ieee_int(lb, width) - _ordered_ieee_int(rb, width))
            abs_err = abs(lv - rv)
        else:
            ulp = abs(int(lhs_flat[idx].item()) - int(rhs_flat[idx].item()))
            abs_err = float(ulp)
        if ulp > max_ulp:
            max_ulp = ulp
            worst_idx = idx
            worst_lhs_bits = lb
            worst_rhs_bits = rb
        if abs_err > max_abs:
            max_abs = abs_err

    first_idx = int(indices[0].item())
    first_lb = int(lhs_raw[first_idx].item())
    first_rb = int(rhs_raw[first_idx].item())
    return {
        "dtype": str(lhs.dtype),
        "shape": list(lhs.shape),
        "mismatch_count": int(diff_mask.sum().item()),
        "total_elements": int(lhs_raw.numel()),
        "max_ulp": max_ulp,
        "max_abs": max_abs,
        "first_index": first_idx,
        "first_lhs_hex": f"0x{first_lb:0{hex_digits}x}",
        "first_rhs_hex": f"0x{first_rb:0{hex_digits}x}",
        "worst_index": worst_idx,
        "worst_lhs_hex": f"0x{worst_lhs_bits:0{hex_digits}x}",
        "worst_rhs_hex": f"0x{worst_rhs_bits:0{hex_digits}x}",
    }


def collect_device_constants(device: torch.device | str) -> dict[str, Tensor]:
    """Collect every constant table, buffer, and metric state tensor on device."""
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    collected: dict[str, Tensor] = {}
    collected["torch2fmodel._basic_bands.BANDS_HZ"] = torch.tensor(
        _basic_bands.BANDS_HZ, dtype=torch.float64, device=target
    )

    constants = excitation._excitation_constants(target)
    for field in constants._fields:
        collected[f"torch2fmodel.excitation._excitation_constants.{field}"] = getattr(
            constants, field
        ).detach()

    spread_lower = excitation._spread_lower(109, target)
    collected["torch2fmodel.excitation._spread_lower.lower_sum"] = spread_lower.lower_sum.detach()
    collected["torch2fmodel.excitation._spread_lower.lower_transfer"] = spread_lower.lower_transfer.detach()
    collected["torch2fmodel.excitation._basic_upper_base"] = excitation._basic_upper_base(target).detach()

    collected["torch2fmodel.power._calibrated_window"] = power._calibrated_window(target).detach()
    collected["torch2fmodel.power._calibration_gain"] = torch.tensor(
        power._calibration_gain(), dtype=torch.float64, device=target
    )
    collected["torch2fmodel.temporal.retention_030"] = temporal.mcgill_retention(
        constants.center, 0.030
    ).detach()
    collected["torch2fmodel.temporal.retention_050"] = temporal.mcgill_retention(
        constants.center, 0.050
    ).detach()
    collected["torch2fmodel.temporal._basic_retention_030"] = temporal._basic_retention(
        0.030, target
    ).detach()
    collected["torch2fmodel.temporal._basic_retention_050"] = temporal._basic_retention(
        0.050, target
    ).detach()
    collected["torch2fmodel.batch._noise_weight"] = batch._noise_weight(target).detach()
    collected["torch2fmodel.reducers.MODULATION_DELAY_FRAMES"] = torch.tensor(
        reducers.MODULATION_DELAY_FRAMES, dtype=torch.int64, device=target
    )
    collected["torch2fmodel.reducers._LN10"] = torch.tensor(
        reducers._LN10, dtype=torch.float64, device=target
    )
    collected["torch2fmodel.reducers._MIN_NORMAL"] = torch.tensor(
        reducers._MIN_NORMAL, dtype=torch.float64, device=target
    )
    collected["torch2fmodel.reducers._SUBNORMAL_GUARD"] = torch.tensor(
        reducers._SUBNORMAL_GUARD, dtype=torch.float64, device=target
    )

    if HAS_TORCHMETRICS:
        metric = twof.TwoFModel().to(target)
        collected["torch2fmodel.metric.TwoFModel.sum_score"] = metric.sum_score.detach()
        collected["torch2fmodel.metric.TwoFModel.total"] = metric.total.detach()

    return {key: collected[key] for key in sorted(collected)}


def compare_device_constants(
    reference_device: torch.device | str, target_device: torch.device | str
) -> tuple[dict[str, Tensor], dict[str, dict[str, Any]]]:
    """Collect and bitwise-compare every constant/buffer across two devices at 0 ULP."""
    ref = collect_device_constants(reference_device)
    tgt = collect_device_constants(target_device)
    if ref.keys() != tgt.keys():
        missing = sorted(ref.keys() - tgt.keys())
        extra = sorted(tgt.keys() - ref.keys())
        raise AssertionError(
            f"Constant inventory keys differ between {reference_device} and {target_device}: "
            f"missing={missing}, extra={extra}"
        )
    mismatches: dict[str, dict[str, Any]] = {}
    for key in ref:
        diff = bitwise_diff(ref[key], tgt[key])
        if diff is not None:
            mismatches[key] = diff
    return ref, mismatches


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    saved = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(saved)


class ConstantsParityTests(unittest.TestCase):
    def test_constants_inventory_is_complete_and_deterministic_on_cpu(self):
        cpu = torch.device("cpu")
        first, mismatches = compare_device_constants(cpu, cpu)
        self.assertEqual(mismatches, {}, f"CPU constant collection is not deterministic: {mismatches}")

        required = {
            "torch2fmodel._basic_bands.BANDS_HZ",
            "torch2fmodel.batch._noise_weight",
            "torch2fmodel.excitation._basic_upper_base",
            "torch2fmodel.excitation._excitation_constants.center",
            "torch2fmodel.excitation._excitation_constants.gain",
            "torch2fmodel.excitation._excitation_constants.band_bins",
            "torch2fmodel.excitation._excitation_constants.band_weights",
            "torch2fmodel.excitation._excitation_constants.internal_noise",
            "torch2fmodel.excitation._excitation_constants.normalization",
            "torch2fmodel.excitation._spread_lower.lower_sum",
            "torch2fmodel.excitation._spread_lower.lower_transfer",
            "torch2fmodel.power._calibrated_window",
            "torch2fmodel.power._calibration_gain",
            "torch2fmodel.temporal._basic_retention_030",
            "torch2fmodel.temporal._basic_retention_050",
            "torch2fmodel.temporal.retention_030",
            "torch2fmodel.temporal.retention_050",
            "torch2fmodel.reducers.MODULATION_DELAY_FRAMES",
            "torch2fmodel.reducers._LN10",
            "torch2fmodel.reducers._MIN_NORMAL",
            "torch2fmodel.reducers._SUBNORMAL_GUARD",
        }
        if HAS_TORCHMETRICS:
            required.update({
                "torch2fmodel.metric.TwoFModel.sum_score",
                "torch2fmodel.metric.TwoFModel.total",
            })
        self.assertEqual(sorted(required - first.keys()), [])

        for name, tensor in first.items():
            self.assertEqual(tensor.device.type, "cpu", name)
            if tensor.is_floating_point():
                self.assertTrue(torch.isfinite(tensor).all().item(), name)

    def test_bitwise_comparator_catches_one_ulp_and_signed_zero(self):
        base32 = torch.tensor([0.0, 1.0, 0.990283012], dtype=torch.float32)
        shifted32 = base32.clone()
        shifted32[2] = torch.nextafter(shifted32[2], torch.tensor(0.0, dtype=torch.float32))
        diff32 = bitwise_diff(base32, shifted32)
        self.assertIsNotNone(diff32)
        self.assertEqual(diff32["mismatch_count"], 1)
        self.assertEqual(diff32["max_ulp"], 1)
        self.assertEqual(diff32["first_index"], 2)

        neg_zero = torch.tensor([-0.0, 1.0, 0.990283012], dtype=torch.float32)
        diff_sign = bitwise_diff(base32, neg_zero)
        self.assertIsNotNone(diff_sign)
        self.assertEqual(diff_sign["mismatch_count"], 1)
        self.assertEqual(diff_sign["first_index"], 0)
        self.assertEqual(diff_sign["first_lhs_hex"], "0x00000000")
        self.assertEqual(diff_sign["first_rhs_hex"], "0x80000000")

        base64 = torch.tensor([0.90394786214451761], dtype=torch.float64)
        bits64 = struct.unpack("<Q", struct.pack("<d", base64.item()))[0] ^ 1
        shifted64 = torch.tensor([struct.unpack("<d", struct.pack("<Q", bits64))[0]], dtype=torch.float64)
        diff64 = bitwise_diff(base64, shifted64)
        self.assertIsNotNone(diff64)
        self.assertEqual(diff64["max_ulp"], 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_constants_and_buffers_match_cpu_bitwise(self):
        with torch.no_grad():
            _, mismatches = compare_device_constants("cpu", "cuda")
        self.assertEqual(mismatches, {}, f"CPU-vs-CUDA constant/buffer mismatches: {mismatches}")


if HAS_TORCHMETRICS:
    class _UnguardedMetric(twof.TwoFModel):
        """Planted control: stock torchmetrics.Metric._apply narrows float64/int64 state."""

        _apply = torchmetrics.Metric._apply


    class _RawModuleApplyMetric(torch.nn.Module):
        """Planted control: plain nn.Module narrows float64 buffers under .half()/.bfloat16()."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("sum_score", torch.tensor(70_000.0, dtype=torch.float64))


    class _LightningLikeParent(torch.nn.Module):
        def __init__(self, *, channel_dim: int | None = None) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)
            self.metric = twof.TwoFModel(channel_dim=channel_dim)


def _cast_operations(device: str) -> tuple[tuple[str, Any], ...]:
    return (
        ("half", lambda m: m.half()),
        ("bfloat16", lambda m: m.bfloat16()),
        ("float", lambda m: m.float()),
        ("double", lambda m: m.double()),
        ("to_fp16", lambda m: m.to(dtype=torch.float16)),
        ("to_bf16", lambda m: m.to(dtype=torch.bfloat16)),
        ("to_fp32", lambda m: m.to(dtype=torch.float32)),
        ("to_dev_fp16", lambda m: m.to(device=device, dtype=torch.float16)),
        ("to_dev_bf16", lambda m: m.to(device=device, dtype=torch.bfloat16)),
        ("to_tensor_fp16", lambda m: m.to(torch.empty((), device=device, dtype=torch.float16))),
        ("to_tensor_bf16", lambda m: m.to(torch.empty((), device=device, dtype=torch.bfloat16))),
        ("type_fp16", lambda m: m.type(torch.float16)),
        ("type_bf16", lambda m: m.type(torch.bfloat16)),
        ("type_i32", lambda m: m.type(torch.int32)),
    )


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class TwoFModelDtypeHardeningTests(unittest.TestCase):
    """Fast (<50 ms) CPU PR CI tests for TwoFModel dtype/device hardening + planted controls."""

    def test_dtype_casts_preserve_float64_and_int64_before_and_after_update(self):
        one_silent = torch.zeros(1, 16, dtype=torch.float32)
        ops = (
            *_cast_operations("cpu"),
            ("set_dtype_fp16", lambda m: m.set_dtype(torch.float16)),
            ("set_dtype_bf16", lambda m: m.set_dtype(torch.bfloat16)),
            ("set_dtype_fp32", lambda m: m.set_dtype(torch.float32)),
        )
        for name, op in ops:
            with self.subTest(op=name):
                metric = twof.TwoFModel()
                # Cast BEFORE any update.
                op(metric)
                self.assertEqual(metric.sum_score.dtype, torch.float64)
                self.assertEqual(metric.total.dtype, torch.int64)
                self.assertEqual(metric.dtype, torch.float64)
                self.assertEqual(metric._defaults["sum_score"].dtype, torch.float64)
                self.assertEqual(metric._defaults["total"].dtype, torch.int64)
                self.assertEqual(metric.device, torch.device("cpu"))

                # Accumulate past float16 max (65,504) with non-dyadic fractional precision.
                metric.persistent(True)
                metric.load_state_dict({
                    "sum_score": torch.tensor(65500.123456789, dtype=torch.float64),
                    "total": torch.tensor(655, dtype=torch.int64),
                })
                metric.update(one_silent, one_silent)
                expected_sum = 65500.123456789 + 100.0
                expected_mean = expected_sum / 656

                # Cast AFTER update and AFTER compute().
                before_compute = metric.compute()
                self.assertEqual(before_compute.dtype, torch.float64)
                op(metric)
                self.assertEqual(metric.sum_score.dtype, torch.float64)
                self.assertEqual(metric.total.dtype, torch.int64)
                self.assertEqual(metric.dtype, torch.float64)
                self.assertEqual(metric._computed.dtype, torch.float64)
                self.assertEqual(metric.sum_score.item(), expected_sum)
                self.assertEqual(metric.compute().item(), expected_mean)

                # Subsequent update and reset stay in float64/int64.
                metric.update(one_silent, one_silent)
                self.assertEqual(metric.sum_score.item(), expected_sum + 100.0)
                self.assertEqual(metric.total.item(), 657)
                metric.reset()
                self.assertEqual(metric.sum_score.dtype, torch.float64)
                self.assertEqual(metric.total.dtype, torch.int64)
                self.assertEqual(metric.sum_score.item(), 0.0)
                self.assertEqual(metric.total.item(), 0)

    def test_lightning_bf16_true_and_fp16_true_parent_module_casts(self):
        one_silent = torch.zeros(1, 16, dtype=torch.float32)
        for target_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(default_dtype=target_dtype), _default_dtype(target_dtype):
                parent = _LightningLikeParent()
                parent.to(dtype=target_dtype)
                parent.half()
                parent.bfloat16()
                parent.to(dtype=target_dtype)

                self.assertEqual(parent.linear.weight.dtype, target_dtype)
                m = parent.metric
                self.assertEqual(m.sum_score.dtype, torch.float64)
                self.assertEqual(m.total.dtype, torch.int64)
                self.assertEqual(m.dtype, torch.float64)

                m.persistent(True)
                m.load_state_dict({
                    "sum_score": torch.tensor(69_900.0, dtype=torch.float64),
                    "total": torch.tensor(699, dtype=torch.int64),
                })
                m.update(one_silent, one_silent)
                parent.to(dtype=target_dtype)
                self.assertEqual(m.sum_score.dtype, torch.float64)
                self.assertEqual(m.sum_score.item(), 70_000.0)
                self.assertEqual(m.total.dtype, torch.int64)
                self.assertEqual(m.total.item(), 700)
                out = m.compute()
                self.assertEqual(out.dtype, torch.float64)
                self.assertEqual(out.item(), 100.0)

    def test_device_sync_under_default_device_context(self):
        """Pin that metric.device follows the state, at construction and on a move.

        torchmetrics does this itself. The assignment in TwoFModel.__init__ is
        defensive, so this test also passes without it.
        """
        with torch.device("meta"):
            metric = twof.TwoFModel()
        self.assertEqual(metric.sum_score.device, torch.device("meta"))
        self.assertEqual(metric.total.device, torch.device("meta"))
        self.assertEqual(metric.device, torch.device("meta"))
        self.assertEqual(metric.sum_score.dtype, torch.float64)
        self.assertEqual(metric.total.dtype, torch.int64)
        self.assertEqual(metric.dtype, torch.float64)

        moved = twof.TwoFModel()
        moved.to("meta")
        self.assertEqual(moved.sum_score.device, torch.device("meta"))
        self.assertEqual(moved.device, torch.device("meta"))

    def test_planted_negative_controls_unguarded_metric_downgrades_dtypes(self):
        # 1. Unguarded Metric.to(dtype=float16) downgrades sum_score and overflows 70,000 to +Inf.
        u_fp16 = _UnguardedMetric()
        u_fp16.persistent(True)
        u_fp16.load_state_dict({
            "sum_score": torch.tensor(70_000.0, dtype=torch.float64),
            "total": torch.tensor(700, dtype=torch.int64),
        })
        u_fp16.to(dtype=torch.float16)
        self.assertEqual(u_fp16.sum_score.dtype, torch.float16)
        self.assertTrue(torch.isinf(u_fp16.sum_score).item())

        # 2. Unguarded Metric.to(dtype=bfloat16) downgrades sum_score and truncates 70,000 to 70,144.
        u_bf16 = _UnguardedMetric()
        u_bf16.persistent(True)
        u_bf16.load_state_dict({
            "sum_score": torch.tensor(70_000.0, dtype=torch.float64),
            "total": torch.tensor(700, dtype=torch.int64),
        })
        u_bf16.to(dtype=torch.bfloat16)
        self.assertEqual(u_bf16.sum_score.dtype, torch.bfloat16)
        self.assertNotEqual(float(u_bf16.sum_score.item()), 70_000.0)

        # 3. Unguarded Metric.set_dtype downgrades both sum_score and integer total.
        for bad_dtype in (torch.float16, torch.bfloat16):
            u_sd = _UnguardedMetric()
            u_sd.set_dtype(bad_dtype)
            self.assertEqual(u_sd.sum_score.dtype, bad_dtype)
            self.assertEqual(u_sd.total.dtype, bad_dtype)

        # 4. Unguarded Metric._apply resets Metric.dtype from float64 to default float32 on device move.
        u_move = _UnguardedMetric().to(device="cpu")
        self.assertNotEqual(u_move.dtype, torch.float64)

        # 5. Plain nn.Module downgrades float64 buffers directly under .half() and .bfloat16().
        raw_h = _RawModuleApplyMetric()
        raw_h.half()
        self.assertEqual(raw_h.sum_score.dtype, torch.float16)
        self.assertTrue(torch.isinf(raw_h.sum_score).item())
        raw_b = _RawModuleApplyMetric()
        raw_b.bfloat16()
        self.assertEqual(raw_b.sum_score.dtype, torch.bfloat16)
        self.assertNotEqual(float(raw_b.sum_score.item()), 70_000.0)


def _active_stereo_batches(seed: int = 189) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """Build two active nonidentity stereo batches [B, 2, 8192] with distinct interior scores."""
    g = torch.Generator().manual_seed(seed)
    n = 8192
    t = torch.arange(n, dtype=torch.float64) / 48_000.0

    def make_batch(count: int, freqs: tuple[float, ...], noise_scale: float) -> tuple[Tensor, Tensor]:
        refs, preds = [], []
        for idx in range(count):
            f_l = freqs[idx % len(freqs)]
            f_r = f_l * 1.37
            ref_l = 0.25 * torch.sin(2 * torch.pi * f_l * t) + 0.04 * torch.randn(n, generator=g, dtype=torch.float64)
            ref_r = 0.20 * torch.sin(2 * torch.pi * f_r * t) + 0.04 * torch.randn(n, generator=g, dtype=torch.float64)
            ref = torch.stack((ref_l, ref_r)).clamp(-1.0, 1.0)
            ref = (ref * 32768.0).round().clamp(-32768.0, 32767.0) / 32768.0
            dist = noise_scale * (1.0 + 0.4 * idx) * torch.randn((2, n), generator=g, dtype=torch.float64)
            pred = (ref + dist).clamp(-1.0, 1.0)
            refs.append(ref.float())
            preds.append(pred.float())
        return torch.stack(preds), torch.stack(refs)

    return make_batch(3, (440.0, 880.0, 1320.0), 0.06), make_batch(2, (620.0, 1110.0), 0.11)


@unittest.skipUnless(
    HAS_TORCHMETRICS and torch.cuda.is_available(),
    "requires torch2fmodel[metrics] and CUDA",
)
class TwoFModelCudaLifecycleTests(unittest.TestCase):
    """Comprehensive TwoFModel CUDA lifecycle, dtype-cast, state_dict, and merge_state suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.batch1_cpu, cls.batch2_cpu = _active_stereo_batches(189)
        cls.batch1_cuda = tuple(x.cuda() for x in cls.batch1_cpu)
        cls.batch2_cuda = tuple(x.cuda() for x in cls.batch2_cpu)

    def test_cuda_update_forward_backward_mixed_chunks_reset_and_parity(self):
        p1_c, t1_c = self.batch1_cpu
        p2_c, t2_c = self.batch2_cpu
        p1_g, t1_g = self.batch1_cuda
        p2_g, t2_g = self.batch2_cuda

        # Reference CPU TwoFModel
        cpu_metric = twof.TwoFModel(channel_dim=-2, chunk_frames=16)
        cpu_metric.update(p1_c, t1_c)
        cpu_metric.update(p2_c, t2_c)
        cpu_mean = cpu_metric.compute()

        # Reference functional CUDA score_batch (PCM units) & two_f_model
        func_1 = twof.two_f_model(p1_g, t1_g, channel_dim=-2, chunk_frames=16)
        func_2 = twof.two_f_model(p2_g, t2_g, channel_dim=-2, chunk_frames=16)
        self.assertTrue(((func_1 > 0) & (func_1 < 100)).all().item())
        self.assertTrue(((func_2 > 0) & (func_2 < 100)).all().item())
        expected_cuda_mean = torch.cat((func_1, func_2)).mean()

        # Direct comparison with score_batch on CUDA
        ref_pcm = (t1_g.double() * 32768.0).round().clamp_max(32767.0).short()
        est_pcm = (p1_g.double() * 32768.0).clamp_max(32767.0)
        sb_1 = batch.score_batch(ref_pcm, est_pcm, chunk_frames=16).clipped
        torch.testing.assert_close(func_1, sb_1, rtol=0, atol=0)

        for chunk in (1, 7, 16, 64):
            with self.subTest(chunk_frames=chunk):
                m = twof.TwoFModel(channel_dim=-2, chunk_frames=chunk).to("cuda")
                self.assertEqual(m.device.type, "cuda")
                self.assertEqual(m.sum_score.device.type, "cuda")
                self.assertEqual(m.total.device.type, "cuda")

                # update() then differentiable forward() + backward()
                m.update(p1_g, t1_g)
                p2_req = p2_g.detach().clone().requires_grad_(True)
                fwd_val = m(p2_req, t2_g)
                self.assertEqual(fwd_val.device.type, "cuda")
                self.assertTrue(fwd_val.requires_grad)
                self.assertFalse(m.sum_score.requires_grad)
                self.assertFalse(m.total.requires_grad)
                fwd_val.backward()
                self.assertIsNotNone(p2_req.grad)
                self.assertTrue(torch.isfinite(p2_req.grad).all().item())
                self.assertGreater(p2_req.grad.abs().max().item(), 0.0)

                computed = m.compute()
                self.assertEqual(computed.device.type, "cuda")
                self.assertEqual(computed.dtype, torch.float64)
                self.assertEqual(m.total.item(), 5)
                if chunk == 16:
                    torch.testing.assert_close(computed, expected_cuda_mean, rtol=0, atol=0)
                else:
                    self.assertLessEqual((computed - expected_cuda_mean).abs().item(), SCORE_BUDGET)
                self.assertLessEqual((computed.cpu() - cpu_mean).abs().item(), SCORE_BUDGET)

                # reset() followed by a different active batch
                m.reset()
                self.assertEqual(m.sum_score.device.type, "cuda")
                self.assertEqual(m.total.device.type, "cuda")
                self.assertEqual(m.sum_score.dtype, torch.float64)
                self.assertEqual(m.total.dtype, torch.int64)
                self.assertEqual(m.total.item(), 0)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self.assertTrue(torch.isnan(m.compute()).item())
                m.update(p2_g, t2_g)
                self.assertEqual(m.total.item(), 2)
                self.assertLessEqual((m.compute() - func_2.mean()).abs().item(), SCORE_BUDGET)

    def test_cuda_load_state_dict_cross_device_widening_and_atomic_rejection(self):
        p1_g, t1_g = self.batch1_cuda
        silent_g = torch.zeros(1, 2, 16, device="cuda", dtype=torch.float32)

        # 1. CPU float16/int32 checkpoint -> CUDA metric (assign=False keeps CUDA; assign=True moves to CPU)
        cuda_m = twof.TwoFModel(channel_dim=-2).to("cuda")
        cuda_m.persistent(True)
        src_sum = torch.tensor(65500.0, dtype=torch.float16, device="cpu")
        src_total = torch.tensor(655, dtype=torch.int32, device="cpu")
        expected_loaded = src_sum.double().item()  # 65504.0
        cuda_m.load_state_dict({"sum_score": src_sum, "total": src_total}, assign=False)
        self.assertEqual(cuda_m.sum_score.device.type, "cuda")
        self.assertEqual(cuda_m.total.device.type, "cuda")
        self.assertEqual(cuda_m.device.type, "cuda")
        self.assertEqual(cuda_m.sum_score.dtype, torch.float64)
        self.assertEqual(cuda_m.total.dtype, torch.int64)
        cuda_m.update(silent_g, silent_g)
        self.assertEqual(cuda_m.sum_score.item(), expected_loaded + 100.0)
        self.assertEqual(cuda_m.total.item(), 656)

        # 2. CUDA float16/bfloat16/int32 checkpoint -> CUDA metric (assign=False and assign=True)
        for f_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for assign in (False, True):
                with self.subTest(f_dtype=f_dtype, assign=assign):
                    m = twof.TwoFModel(channel_dim=-2).to("cuda")
                    m.persistent(True)
                    s_g = torch.tensor(65500.0, dtype=f_dtype, device="cuda")
                    n_g = torch.tensor(655, dtype=torch.int32, device="cuda")
                    m.load_state_dict({"sum_score": s_g, "total": n_g}, assign=assign)
                    self.assertEqual(m.sum_score.device.type, "cuda")
                    self.assertEqual(m.total.device.type, "cuda")
                    self.assertEqual(m.sum_score.dtype, torch.float64)
                    self.assertEqual(m.total.dtype, torch.int64)
                    m.update(silent_g, silent_g)
                    self.assertTrue(torch.isfinite(m.sum_score).item())
                    self.assertEqual(m.sum_score.item(), s_g.double().item() + 100.0)
                    self.assertEqual(m.total.item(), 656)

        # 3. CUDA checkpoint -> CPU metric (assign=False keeps CPU; assign=True moves receiver to CUDA)
        cuda_m.reset()
        cuda_m.update(p1_g, t1_g)
        ckpt_cuda = {k: v.clone() for k, v in cuda_m.state_dict().items()}
        self.assertEqual(ckpt_cuda["sum_score"].device.type, "cuda")

        cpu_keep = twof.TwoFModel(channel_dim=-2)
        cpu_keep.persistent(True)
        cpu_keep.load_state_dict(ckpt_cuda, assign=False)
        self.assertEqual(cpu_keep.sum_score.device.type, "cpu")
        self.assertEqual(cpu_keep.total.device.type, "cpu")
        self.assertEqual(cpu_keep.device.type, "cpu")
        self.assertEqual(cpu_keep.sum_score.item(), cuda_m.sum_score.item())

        cpu_move = twof.TwoFModel(channel_dim=-2)
        cpu_move.persistent(True)
        cpu_move.load_state_dict(ckpt_cuda, assign=True)
        self.assertEqual(cpu_move.sum_score.device.type, "cuda")
        self.assertEqual(cpu_move.total.device.type, "cuda")
        self.assertEqual(cpu_move.device.type, "cuda")
        self.assertEqual(cpu_move._defaults["sum_score"].device.type, "cuda")
        cpu_move.reset()
        self.assertEqual(cpu_move.sum_score.device.type, "cuda")

        # 4. Atomic rejection on CUDA (NaN, negative total, nonzero sum with zero total,
        # strict unexpected key, partial load, and split-device partial assign=True)
        before_sum, before_tot, before_comp = (
            cuda_m.sum_score.clone(),
            cuda_m.total.clone(),
            cuda_m.compute(),
        )
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            cuda_m.load_state_dict({
                "sum_score": torch.tensor(float("nan"), dtype=torch.float64, device="cuda"),
                "total": torch.tensor(1, dtype=torch.int64, device="cuda"),
            })
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            cuda_m.load_state_dict({
                "sum_score": torch.tensor(10.0, dtype=torch.float64, device="cuda"),
                "total": torch.tensor(-1, dtype=torch.int64, device="cuda"),
            })
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            cuda_m.load_state_dict({
                "sum_score": torch.tensor(1.0, dtype=torch.float64, device="cuda"),
                "total": torch.tensor(0, dtype=torch.int64, device="cuda"),
            })
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            cuda_m.load_state_dict(
                {"sum_score": torch.tensor(10.0, dtype=torch.float64, device="cuda")},
                strict=False,
            )
        with self.assertRaises(RuntimeError):
            cuda_m.load_state_dict({
                "sum_score": torch.tensor(10.0, dtype=torch.float64, device="cuda"),
                "total": torch.tensor(1, dtype=torch.int64, device="cuda"),
                "extra_key": torch.tensor(0, device="cuda"),
            }, strict=True)
        with self.assertRaises(RuntimeError):
            cuda_m.load_state_dict({"sum_score": torch.tensor(10.0, dtype=torch.float64, device="cpu")}, assign=True)
        self.assertTrue(torch.equal(cuda_m.sum_score, before_sum))
        self.assertTrue(torch.equal(cuda_m.total, before_tot))
        self.assertIs(cuda_m._computed, before_comp)

    def test_cuda_merge_state_same_device_and_cross_device(self):
        p1_g, t1_g = self.batch1_cuda
        p2_g, t2_g = self.batch2_cuda
        p2_c, t2_c = self.batch2_cpu

        # Same-device CUDA + CUDA (Metric and dict)
        m_a = twof.TwoFModel(channel_dim=-2).to("cuda")
        m_b = twof.TwoFModel(channel_dim=-2).to("cuda")
        m_a.update(p1_g, t1_g)
        m_b.update(p2_g, t2_g)
        expected_sum = m_a.sum_score.item() + m_b.sum_score.item()
        m_a.merge_state(m_b)
        self.assertEqual(m_a.sum_score.device.type, "cuda")
        self.assertEqual(m_a.total.device.type, "cuda")
        self.assertEqual(m_a.total.item(), 5)
        self.assertAlmostEqual(m_a.sum_score.item(), expected_sum, places=12)

        # Cross-device CUDA <- CPU (receiver stays CUDA, source stays CPU)
        m_cuda_rx = twof.TwoFModel(channel_dim=-2).to("cuda")
        m_cuda_rx.update(p1_g, t1_g)
        m_cpu_src = twof.TwoFModel(channel_dim=-2)
        m_cpu_src.update(p2_c, t2_c)
        m_cuda_rx.merge_state(m_cpu_src)
        self.assertEqual(m_cuda_rx.sum_score.device.type, "cuda")
        self.assertEqual(m_cuda_rx.total.device.type, "cuda")
        self.assertEqual(m_cpu_src.sum_score.device.type, "cpu")
        self.assertEqual(m_cpu_src.total.device.type, "cpu")
        self.assertEqual(m_cuda_rx.total.item(), 5)
        self.assertLessEqual(abs(m_cuda_rx.compute().item() - m_a.compute().item()), SCORE_BUDGET)

        # Cross-device CPU <- CUDA (receiver stays CPU, source stays CUDA)
        m_cpu_rx = twof.TwoFModel(channel_dim=-2)
        m_cpu_rx.update(p2_c, t2_c)
        m_cpu_rx.merge_state(m_b)
        self.assertEqual(m_cpu_rx.sum_score.device.type, "cpu")
        self.assertEqual(m_cpu_rx.total.device.type, "cpu")
        self.assertEqual(m_b.sum_score.device.type, "cuda")
        self.assertEqual(m_cpu_rx.total.item(), 4)

        # Non-canonical dtypes, NaN, zero-total nonzero sum, and overflow rejected atomically on CUDA
        before = m_b.sum_score.clone(), m_b.total.clone(), m_b.compute()
        with self.assertRaises(TypeError):
            m_b.merge_state({
                "sum_score": torch.tensor(50.0, dtype=torch.float64, device="cuda"),
                "total": torch.tensor(1, dtype=torch.int32, device="cuda"),
            })
        with self.assertRaises(TypeError):
            m_b.merge_state({
                "sum_score": torch.tensor(50.0, dtype=torch.float32, device="cuda"),
                "total": torch.tensor(1, dtype=torch.int64, device="cuda"),
            })
        with self.assertRaises(ValueError):
            m_b.merge_state({
                "sum_score": torch.tensor(1.0, dtype=torch.float64, device="cuda"),
                "total": torch.tensor(0, dtype=torch.int64, device="cuda"),
            })
        with self.assertRaises(OverflowError):
            m_b.merge_state({
                "sum_score": torch.tensor(1.0, dtype=torch.float64, device="cuda"),
                "total": torch.tensor((1 << 63) - 1, dtype=torch.int64, device="cuda"),
            })
        self.assertTrue(torch.equal(m_b.sum_score, before[0]))
        self.assertTrue(torch.equal(m_b.total, before[1]))
        self.assertIs(m_b._computed, before[2])

    def test_cuda_dtype_casts_lightning_autocast_and_metric_collection(self):
        p1_g, t1_g = self.batch1_cuda
        silent_g = torch.zeros(700, 2, 16, device="cuda", dtype=torch.float32)

        ops = (
            *_cast_operations("cuda"),
            ("set_dtype_fp16", lambda m: m.set_dtype(torch.float16)),
            ("set_dtype_bf16", lambda m: m.set_dtype(torch.bfloat16)),
            ("to_cpu_fp16_then_cuda_bf16", lambda m: m.to(device="cpu", dtype=torch.float16).to(device="cuda", dtype=torch.bfloat16)),
        )
        base_sum = twof.two_f_model(p1_g, t1_g, channel_dim=-2).sum().item()
        for name, op in ops:
            with self.subTest(op=name):
                m = twof.TwoFModel(channel_dim=-2).to("cuda")
                op(m)
                self.assertEqual(m.sum_score.dtype, torch.float64)
                self.assertEqual(m.total.dtype, torch.int64)
                self.assertEqual(m.dtype, torch.float64)
                self.assertEqual(m.device.type, "cuda")

                m.update(p1_g, t1_g)
                m.update(silent_g, silent_g)
                expected_sum = base_sum + 70_000.0
                _ = m.compute()
                op(m)
                self.assertEqual(m.sum_score.dtype, torch.float64)
                self.assertEqual(m.total.dtype, torch.int64)
                self.assertEqual(m.dtype, torch.float64)
                self.assertEqual(m.device.type, "cuda")
                self.assertEqual(m.sum_score.item(), expected_sum)
                self.assertEqual(m.compute().item(), expected_sum / 703)

        # Lightning bf16-true / 16-true + torch.device("cuda") + MetricCollection + autocast
        for target_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(lightning_dtype=target_dtype), _default_dtype(target_dtype):
                with torch.device("cuda"):
                    direct = twof.TwoFModel(channel_dim=-2)
                self.assertEqual(direct.device.type, "cuda")
                self.assertEqual(direct.sum_score.device.type, "cuda")
                self.assertEqual(direct.sum_score.dtype, torch.float64)

                parent = _LightningLikeParent(channel_dim=-2)
                parent.to(device="cuda", dtype=target_dtype)
                self.assertEqual(parent.linear.weight.dtype, target_dtype)
                self.assertEqual(parent.linear.weight.device.type, "cuda")
                self.assertEqual(parent.metric.sum_score.dtype, torch.float64)
                self.assertEqual(parent.metric.total.dtype, torch.int64)
                self.assertEqual(parent.metric.device.type, "cuda")
                with torch.amp.autocast("cuda", dtype=target_dtype):
                    parent.metric.update(p1_g, t1_g)
                    res = parent.metric.compute()
                self.assertEqual(res.dtype, torch.float64)
                self.assertAlmostEqual(res.item(), base_sum / 3, places=12)

        col = MetricCollection({
            "mono": twof.TwoFModel(),
            "stereo": twof.TwoFModel(channel_dim=-2),
        }).to(device="cuda", dtype=torch.bfloat16)
        col.half()
        # Feed mono [B, 1, T] first, then stereo [B, 2, T] to guard against auto-grouping corruption.
        col.update(p1_g[:, :1, :], t1_g[:, :1, :])
        self.assertEqual(len(col.compute_groups), 2)
        col.update(p1_g, t1_g)
        out = col.compute()
        self.assertEqual(out["mono"].dtype, torch.float64)
        self.assertEqual(out["stereo"].dtype, torch.float64)
        self.assertEqual(col["stereo"].total.item(), 6)
        self.assertEqual(col["mono"].total.item(), 9)


if __name__ == "__main__":
    unittest.main()

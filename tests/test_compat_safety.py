"""Runtime-safety and cross-platform compatibility checks for torch2fmodel.

Covers:
- torch.amp.autocast (CPU bfloat16; CUDA float16 and bfloat16 when available) across
  all public entry points, forward and backward, asserting 0.0 drift.
- Strict [-1, 1] / NaN / +-Inf / +-(1 + 1 ULP) input validation and exact +1.0 -> +32767
  saturation without wraparound or int16 abs(-32768) overflow.
- Actionable ValueError on Apple Silicon MPS and other unsupported devices.
- First-use-in-process CUDA graph capture guard on _CudaTableCache.transfer_capturing.
- Multi-rank uneven-workload DDP equivalence with unequal example counts, partial final
  batches, reset(), and repeated evaluation.
- Fast deterministic cross-platform parity and gradient smoke check.
- The checkpoint limit under forward mode that README.md describes.
"""
from __future__ import annotations

import datetime
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.autograd.forward_ad as forward_ad
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

import torch2fmodel as twof
from torch2fmodel import batch, frames, reducers, score as score_mod, waveform

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    from torch2fmodel import metric as metric_module

HAS_CUDA = torch.cuda.is_available()
HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
SAMPLES = 4096


def _active_stereo_pair(
    length: int = SAMPLES,
    periods: tuple[int, int] = (29, 43),
    amplitudes: tuple[int, int] = (7000, 5200),
    disturb_left: tuple[int, int] = (11, 14000),
    disturb_right: tuple[int, int] = (17, 9000),
    *,
    full_span: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build an active non-identity stereo pair [2, length] in float64."""
    i = torch.arange(length, dtype=torch.float64)
    ref_l = amplitudes[0] * (2 * ((i // periods[0]) % 2) - 1)
    ref_r = amplitudes[1] * (2 * ((i // periods[1]) % 2) - 1)
    target = torch.stack((ref_l, ref_r)) / 32768.0
    preds = target.clone()
    left_end = length if full_span else 1536
    right_end = length if full_span else 2560
    preds[0, :left_end] = (disturb_left[1] * (2 * ((i[:left_end] // disturb_left[0]) % 2) - 1)) / 32768.0
    preds[1, 1024:right_end] = (
        disturb_right[1] * (2 * ((i[1024:right_end] // disturb_right[0]) % 2) - 1)
    ) / 32768.0
    return preds, target


def _uneven_ddp_dataset() -> tuple[torch.Tensor, torch.Tensor]:
    """Return 9 distinct active stereo pairs [9, 2, SAMPLES] with wide score spread."""
    specs = (
        # Higher-scoring pairs (mild disturbance)
        ((29, 43), (7000, 5200), (29, 7600), (43, 5600)),
        ((31, 47), (6400, 4800), (31, 7200), (47, 5400)),
        ((23, 41), (8200, 6100), (23, 9000), (41, 6700)),
        ((37, 53), (6000, 4500), (19, 8500), (27, 6500)),
        ((41, 59), (5600, 4200), (21, 9500), (29, 7200)),
        ((33, 51), (7200, 5400), (17, 11500), (25, 9200)),
        # Lower-scoring pairs (strong disturbance)
        ((19, 35), (7500, 5800), (5, 28000), (11, 24000)),
        ((27, 39), (6800, 5100), (7, 25000), (13, 21000)),
        ((21, 37), (6200, 4700), (5, 30000), (9, 26000)),
    )
    pairs = [_active_stereo_pair(SAMPLES, *spec) for spec in specs]
    preds = torch.stack([p for p, _ in pairs]).float()
    target = torch.stack([t for _, t in pairs]).float()
    return preds, target


class AutocastSafety(unittest.TestCase):
    def _assert_all_entry_points_zero_drift(
        self, device: torch.device, autocast_dtype: torch.dtype
    ) -> None:
        # Use 27 * 1024 samples (> 24-frame modulation delay) with full-span disturbance
        # so both AvgModDiff1B and ADBB paths are actively exercised under autocast.
        preds64, target64 = _active_stereo_pair(
            27 * 1024,
            periods=(29, 43),
            amplitudes=(7000, 5200),
            disturb_left=(29, 8600),
            disturb_right=(43, 6400),
            full_span=True,
        )
        preds64 = preds64.to(device)
        target64 = target64.to(device)
        preds32 = preds64.float()
        target32 = target64.float()

        ref_pcm = (target64 * 32768).round().clamp_max(32767).short()
        est_pcm = (preds64 * 32768).clamp_max(32767)

        # 1. two_f_model (float32 and float64, forward + backward)
        for label, p_in, t_in in (("f32", preds32, target32), ("f64", preds64, target64)):
            p_base = p_in.clone().requires_grad_()
            s_base = twof.two_f_model(p_base, t_in, channel_dim=-2)
            (g_base,) = torch.autograd.grad(s_base.sum(), p_base)
            self.assertGreater(s_base.item(), 0.0)
            self.assertLess(s_base.item(), 100.0)
            self.assertGreater(g_base.abs().max().item(), 0.0)

            p_ac = p_in.clone().requires_grad_()
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                s_ac = twof.two_f_model(p_ac, t_in, channel_dim=-2)
                (g_ac,) = torch.autograd.grad(s_ac.sum(), p_ac)
            self.assertEqual(s_ac.dtype, torch.float64, label)
            torch.testing.assert_close(s_ac, s_base, rtol=0, atol=0)
            torch.testing.assert_close(g_ac, g_base, rtol=0, atol=0)

        # 1b. two_f_model_details (float32 and float64, forward + backward)
        for label, p_in, t_in in (("f32", preds32, target32), ("f64", preds64, target64)):
            p_base = p_in.clone().requires_grad_()
            d_base = twof.two_f_model_details(reference=t_in, degraded=p_base, channel_dim=-2)
            (gd_base,) = torch.autograd.grad(d_base.raw.sum(), p_base)
            self.assertGreater(d_base.active_frames.item(), 0)
            self.assertTrue(d_base.has_active_reference.item())

            p_ac = p_in.clone().requires_grad_()
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                d_ac = twof.two_f_model_details(reference=t_in, degraded=p_ac, channel_dim=-2)
                (gd_ac,) = torch.autograd.grad(d_ac.raw.sum(), p_ac)
            for got, exp in (
                (d_ac.raw, d_base.raw),
                (d_ac.clipped, d_base.clipped),
                (d_ac.avg_mod_diff_1b, d_base.avg_mod_diff_1b),
                (d_ac.adb_b, d_base.adb_b),
            ):
                self.assertEqual(got.dtype, torch.float64, label)
                torch.testing.assert_close(got, exp, rtol=0, atol=0)
            self.assertEqual(gd_ac.dtype, p_in.dtype, label)
            torch.testing.assert_close(gd_ac, gd_base, rtol=0, atol=0)
            self.assertTrue(torch.equal(d_ac.active_frames, d_base.active_frames))
            self.assertTrue(torch.equal(d_ac.has_active_reference, d_base.has_active_reference))

        # 2. features_batch & score_batch (forward + backward)
        est_b = est_pcm.unsqueeze(0).clone().requires_grad_()
        fb_base = batch.features_batch(ref_pcm.unsqueeze(0), est_b)
        self.assertGreater(fb_base.avg_mod_diff_1b.item(), 0.0)
        self.assertNotEqual(fb_base.adb_b.item(), 0.0)
        sb_base = batch.score_batch(ref_pcm.unsqueeze(0), est_b)
        (gb_base,) = torch.autograd.grad(sb_base.raw.sum(), est_b)

        est_b_ac = est_pcm.unsqueeze(0).clone().requires_grad_()
        with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
            fb_ac = batch.features_batch(ref_pcm.unsqueeze(0), est_b_ac)
            sb_ac = batch.score_batch(ref_pcm.unsqueeze(0), est_b_ac)
            (gb_ac,) = torch.autograd.grad(sb_ac.raw.sum(), est_b_ac)
        for got, exp in (
            (fb_ac.avg_mod_diff_1b, fb_base.avg_mod_diff_1b),
            (fb_ac.adb_b, fb_base.adb_b),
            (sb_ac.raw, sb_base.raw),
            (sb_ac.clipped, sb_base.clipped),
            (gb_ac, gb_base),
        ):
            self.assertEqual(got.dtype, torch.float64)
            torch.testing.assert_close(got, exp, rtol=0, atol=0)

        # 3. score_from_features (forward + backward)
        m_base = torch.tensor([12.5, 4.25], dtype=torch.float64, device=device, requires_grad=True)
        a_base = torch.tensor([0.75, -0.25], dtype=torch.float64, device=device, requires_grad=True)
        sf_base = score_mod.score_from_features(m_base, a_base)
        gm_base, ga_base = torch.autograd.grad(sf_base.raw.sum(), (m_base, a_base))

        m_ac = m_base.detach().clone().requires_grad_()
        a_ac = a_base.detach().clone().requires_grad_()
        with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
            sf_ac = score_mod.score_from_features(m_ac, a_ac)
            gm_ac, ga_ac = torch.autograd.grad(sf_ac.raw.sum(), (m_ac, a_ac))
        for got, exp in (
            (sf_ac.raw, sf_base.raw),
            (sf_ac.clipped, sf_base.clipped),
            (gm_ac, gm_base),
            (ga_ac, ga_base),
        ):
            self.assertEqual(got.dtype, torch.float64)
            torch.testing.assert_close(got, exp, rtol=0, atol=0)

        # 4. CPU-only scalar features() and score()
        if device.type == "cpu":
            est_s = est_pcm.clone().requires_grad_()
            f_base = waveform.features(ref_pcm, est_s)
            sc_base = waveform.score(ref_pcm, est_s)
            (gs_base,) = torch.autograd.grad(sc_base.raw, est_s)

            est_s_ac = est_pcm.clone().requires_grad_()
            with torch.amp.autocast(device_type="cpu", dtype=autocast_dtype):
                f_ac = waveform.features(ref_pcm, est_s_ac)
                sc_ac = waveform.score(ref_pcm, est_s_ac)
                (gs_ac,) = torch.autograd.grad(sc_ac.raw, est_s_ac)
            for got, exp in (
                (f_ac.avg_mod_diff_1b, f_base.avg_mod_diff_1b),
                (f_ac.adb_b, f_base.adb_b),
                (sc_ac.raw, sc_base.raw),
                (sc_ac.clipped, sc_base.clipped),
                (gs_ac, gs_base),
            ):
                self.assertEqual(got.dtype, torch.float64)
                torch.testing.assert_close(got, exp, rtol=0, atol=0)

        # 5. TwoFModel (forward, update, compute)
        if HAS_TORCHMETRICS:
            m_ref = twof.TwoFModel(channel_dim=-2).to(device)
            p_m_base = preds32.unsqueeze(0).clone().requires_grad_()
            fwd_base = m_ref(p_m_base, target32.unsqueeze(0))
            (gm_fwd_base,) = torch.autograd.grad(fwd_base, p_m_base)
            m_ref.update(preds64.unsqueeze(0), target64.unsqueeze(0))
            comp_base = m_ref.compute()

            m_ac_mod = twof.TwoFModel(channel_dim=-2).to(device)
            p_m_ac = preds32.unsqueeze(0).clone().requires_grad_()
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype):
                fwd_ac = m_ac_mod(p_m_ac, target32.unsqueeze(0))
                (gm_fwd_ac,) = torch.autograd.grad(fwd_ac, p_m_ac)
                m_ac_mod.update(preds64.unsqueeze(0), target64.unsqueeze(0))
                comp_ac = m_ac_mod.compute()
            self.assertEqual(fwd_ac.dtype, torch.float64)
            self.assertEqual(comp_ac.dtype, torch.float64)
            self.assertEqual(m_ac_mod.sum_score.dtype, torch.float64)
            self.assertEqual(m_ac_mod.total.dtype, torch.int64)
            torch.testing.assert_close(fwd_ac, fwd_base, rtol=0, atol=0)
            torch.testing.assert_close(gm_fwd_ac, gm_fwd_base, rtol=0, atol=0)
            torch.testing.assert_close(comp_ac, comp_base, rtol=0, atol=0)

    def test_cpu_bfloat16_autocast_all_public_entry_points(self):
        self._assert_all_entry_points_zero_drift(torch.device("cpu"), torch.bfloat16)

    def test_cpu_autocast_explicitly_disabled_inside_reducers_and_metric(self):
        preds, target = _active_stereo_pair(SAMPLES)
        ref_pcm = (target * 32768).round().clamp_max(32767).short()
        est_pcm = (preds * 32768).clamp_max(32767)

        seen: list[bool] = []
        orig_adb = waveform.adb_b

        def spy_adb(*args, **kwargs):
            seen.append(torch.is_autocast_enabled("cpu"))
            return orig_adb(*args, **kwargs)

        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            with patch.object(waveform, "adb_b", spy_adb):
                waveform.features(ref_pcm, est_pcm)
                waveform.score(ref_pcm, est_pcm)
            self.assertTrue(torch.is_autocast_enabled("cpu"))
        self.assertEqual(seen, [False, False])

        if HAS_TORCHMETRICS:
            metric_seen: list[bool] = []
            orig_twof = metric_module.two_f_model

            def spy_twof(*args, **kwargs):
                metric_seen.append(torch.is_autocast_enabled("cpu"))
                return orig_twof(*args, **kwargs)

            metric = twof.TwoFModel(channel_dim=-2)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                with patch.object(metric_module, "two_f_model", spy_twof):
                    metric(preds.unsqueeze(0), target.unsqueeze(0))
                    metric.update(preds.unsqueeze(0), target.unsqueeze(0))
                self.assertTrue(torch.is_autocast_enabled("cpu"))
            self.assertEqual(metric_seen, [False, False])

    @unittest.skipUnless(HAS_CUDA, "requires CUDA")
    def test_cuda_fp16_and_bf16_autocast_all_public_entry_points(self):
        device = torch.device("cuda", torch.cuda.current_device())
        self._assert_all_entry_points_zero_drift(device, torch.float16)
        if torch.cuda.is_bf16_supported():
            self._assert_all_entry_points_zero_drift(device, torch.bfloat16)


class DeviceAndBoundaryContracts(unittest.TestCase):
    def _assert_boundary_contract(self, device: torch.device) -> None:
        base_f32 = torch.zeros(1, SAMPLES, dtype=torch.float32, device=device)
        base_f64 = torch.zeros(1, SAMPLES, dtype=torch.float64, device=device)

        f32_min_subnormal = math.ldexp(1.0, -149)
        f32_max_subnormal = math.ldexp(1.0, -126) - math.ldexp(1.0, -149)
        f64_min_subnormal = math.ldexp(1.0, -1074)
        f64_max_subnormal = math.nextafter(torch.finfo(torch.float64).smallest_normal, 0.0)

        # Verify each subnormal fixture stays strictly nonzero and subnormal in its target dtype.
        f32_tiny = torch.finfo(torch.float32).tiny
        f64_tiny = torch.finfo(torch.float64).tiny
        for sub in (f32_min_subnormal, f32_max_subnormal):
            casted = torch.tensor(sub, dtype=torch.float32).item()
            self.assertGreater(casted, 0.0)
            self.assertLess(casted, f32_tiny)
        for sub in (f64_min_subnormal, f64_max_subnormal):
            casted = torch.tensor(sub, dtype=torch.float64).item()
            self.assertGreater(casted, 0.0)
            self.assertLess(casted, f64_tiny)

        accepted_f32 = (
            1.0,
            -1.0,
            0.0,
            -0.0,
            f32_min_subnormal,
            -f32_min_subnormal,
            f32_max_subnormal,
            -f32_max_subnormal,
            32767.0 / 32768.0,
            -32767.0 / 32768.0,
            1.0 - 2.0 ** -24,
            -(1.0 - 2.0 ** -24),
        )
        accepted_f64 = (
            1.0,
            -1.0,
            0.0,
            -0.0,
            f64_min_subnormal,
            -f64_min_subnormal,
            f64_max_subnormal,
            -f64_max_subnormal,
            32767.0 / 32768.0,
            -32767.0 / 32768.0,
            1.0 - 2.0 ** -24,
            -(1.0 - 2.0 ** -24),
            1.0 - 2.0 ** -53,
            -(1.0 - 2.0 ** -53),
        )

        for dtype, ref_base, values in (
            (torch.float32, base_f32, accepted_f32),
            (torch.float64, base_f64, accepted_f64),
        ):
            for val in values:
                with self.subTest(device=device.type, dtype=dtype, accepted=val):
                    t = torch.full((1, SAMPLES), val, dtype=dtype, device=device)
                    s1 = twof.two_f_model(t, ref_base)
                    s2 = twof.two_f_model(ref_base, t)
                    self.assertTrue(torch.isfinite(s1).all() and (0 <= s1.item() <= 100))
                    self.assertTrue(torch.isfinite(s2).all() and (0 <= s2.item() <= 100))

        rejected_f32 = (
            1.0 + 2.0 ** -23,
            -(1.0 + 2.0 ** -23),
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        rejected_f64 = (
            1.0 + 2.0 ** -23,
            -(1.0 + 2.0 ** -23),
            1.0 + 2.0 ** -52,
            -(1.0 + 2.0 ** -52),
            float("nan"),
            float("inf"),
            float("-inf"),
        )
        for dtype, valid_base, bad_values in (
            (torch.float32, base_f32, rejected_f32),
            (torch.float64, base_f64, rejected_f64),
        ):
            for bad in bad_values:
                # Test both uniform and lone-element injection (catches any abs().max() > 1 NaN hole).
                uniform = torch.full((1, SAMPLES), bad, dtype=dtype, device=device)
                injected = torch.full((1, SAMPLES), 0.25, dtype=dtype, device=device)
                injected[0, SAMPLES // 2] = bad
                for kind, tensor in (("uniform", uniform), ("injected", injected)):
                    with self.subTest(device=device.type, dtype=dtype, kind=kind, rejected=bad):
                        with self.assertRaises(ValueError):
                            twof.two_f_model(tensor, valid_base)
                        with self.assertRaises(ValueError):
                            twof.two_f_model(valid_base, tensor)

        # Exact +1.0 saturates to +32767 (never wraps to -32768).
        # Use an asymmetric waveform (+1.0 vs -0.5) so sign wraparound to -32768
        # changes the AC amplitude (49151 vs 16384 counts) and power spectrum.
        i = torch.arange(SAMPLES, dtype=torch.float64, device=device)
        alt_mask = ((i // 19) % 2) == 0
        plus_one = torch.where(alt_mask, 1.0, -0.5).double().unsqueeze(0)
        plus_32767 = torch.where(alt_mask, 32767.0 / 32768.0, -0.5).double().unsqueeze(0)
        wrapped_wave = torch.where(alt_mask, -1.0, -0.5).double().unsqueeze(0)

        self.assertEqual(twof.two_f_model(plus_32767, plus_one).item(), 100.0)
        self.assertEqual(twof.two_f_model(plus_one, plus_32767).item(), 100.0)
        self.assertLess(twof.two_f_model(wrapped_wave, plus_one).item(), 100.0)
        self.assertEqual(twof.two_f_model(wrapped_wave, wrapped_wave).item(), 100.0)

        # Compare directly against int16 +32767 vs -32768 targets.
        ref_pos = torch.where(alt_mask, 32767, -16384).short().view(1, 1, SAMPLES)
        ref_neg = torch.where(alt_mask, -32768, -16384).short().view(1, 1, SAMPLES)
        est_wrapped = (wrapped_wave * 32768.0).unsqueeze(1)
        score_from_pos = batch.score_batch(ref_pos, est_wrapped).clipped.item()
        score_from_neg = batch.score_batch(ref_neg, est_wrapped).clipped.item()
        self.assertEqual(twof.two_f_model(wrapped_wave, plus_one).item(), score_from_pos)
        self.assertNotEqual(score_from_pos, score_from_neg)
        self.assertEqual(score_from_neg, 100.0)

    def test_cpu_strict_domain_boundaries_and_saturation(self):
        self._assert_boundary_contract(torch.device("cpu"))
        # -32768 in int16 never overflows abs() during McGill frame selection.
        neg_full = torch.full((1, SAMPLES), -32768, dtype=torch.int16)
        frames_out = frames.mcgill_frames(neg_full)
        self.assertGreater(frames_out.frames.numel(), 0)

    @unittest.skipUnless(HAS_CUDA, "requires CUDA")
    def test_cuda_strict_domain_boundaries_and_saturation(self):
        self._assert_boundary_contract(torch.device("cuda", torch.cuda.current_device()))

    def test_mps_and_unsupported_device_actionable_errors(self):
        for dev in (torch.device("mps"), torch.device("mps", 0)):
            with self.assertRaisesRegex(ValueError, r"float64.*MPS.*\.cpu\(\)"):
                reducers._check_supported_device(dev)

        # Real unsupported-device tensors on 'meta' raise actionable ValueError on every entry point.
        meta_f32 = torch.empty((1, SAMPLES), dtype=torch.float32, device="meta")
        meta_i16 = torch.empty((1, 1, SAMPLES), dtype=torch.int16, device="meta")
        meta_f64 = torch.empty((1, 1, SAMPLES), dtype=torch.float64, device="meta")
        meta_feat_f64 = torch.empty((1,), dtype=torch.float64, device="meta")
        meta_feat_f32 = torch.empty((1,), dtype=torch.float32, device="meta")

        for call in (
            lambda: twof.two_f_model(meta_f32, meta_f32),
            lambda: twof.two_f_model_details(reference=meta_f32, degraded=meta_f32),
            lambda: batch.score_batch(meta_i16, meta_f64),
            lambda: batch.features_batch(meta_i16, meta_f64),
            lambda: score_mod.score_from_features(meta_feat_f64, meta_feat_f64),
            lambda: score_mod.score_from_features(meta_feat_f32, meta_feat_f32),
        ):
            with self.assertRaisesRegex(ValueError, r"float64.*\.cpu\(\)"):
                call()

        if HAS_TORCHMETRICS:
            metric = twof.TwoFModel()
            with self.assertRaisesRegex(ValueError, r"float64.*\.cpu\(\)"):
                metric(meta_f32, meta_f32)
            with self.assertRaisesRegex(ValueError, r"float64.*\.cpu\(\)"):
                metric.update(meta_f32, meta_f32)

            # Simulated MPS TypeError inside _apply converts to actionable ValueError.
            def _raise_mps_f64(_tensor):
                raise TypeError(
                    "Cannot convert a MPS Tensor to float64 dtype as the MPS framework "
                    "doesn't support float64. Please use float32 instead."
                )

            with self.assertRaisesRegex(ValueError, r"float64.*MPS.*\.cpu\(\)"):
                metric._apply(_raise_mps_f64)

    @unittest.skipUnless(HAS_MPS, "requires Apple Silicon MPS")
    def test_real_mps_tensors_raise_actionable_value_error(self):
        mps_f32 = torch.zeros((1, SAMPLES), dtype=torch.float32, device="mps")
        mps_i16_2d = torch.zeros((1, SAMPLES), dtype=torch.int16, device="mps")
        mps_i16_3d = torch.zeros((1, 1, SAMPLES), dtype=torch.int16, device="mps")
        mps_feat_f32 = torch.zeros((1,), dtype=torch.float32, device="mps")

        for call in (
            lambda: twof.two_f_model(mps_f32, mps_f32),
            lambda: twof.two_f_model_details(reference=mps_f32, degraded=mps_f32),
            lambda: waveform.score(mps_i16_2d, mps_i16_2d),
            lambda: waveform.features(mps_i16_2d, mps_i16_2d),
            lambda: batch.score_batch(mps_i16_3d, mps_i16_3d),
            lambda: batch.features_batch(mps_i16_3d, mps_i16_3d),
            lambda: score_mod.score_from_features(mps_feat_f32, mps_feat_f32),
        ):
            with self.assertRaisesRegex(ValueError, r"float64.*MPS.*\.cpu\(\)"):
                call()

        if HAS_TORCHMETRICS:
            metric = twof.TwoFModel()
            with self.assertRaisesRegex(ValueError, r"float64.*MPS.*\.cpu\(\)"):
                metric(mps_f32, mps_f32)
            with self.assertRaisesRegex(ValueError, r"float64.*MPS.*\.cpu\(\)"):
                metric.update(mps_f32, mps_f32)
            with self.assertRaisesRegex(ValueError, r"float64.*MPS.*\.cpu\(\)"):
                metric.to("mps")

    def test_first_use_cuda_graph_capture_guard_message(self):
        cache = reducers._CudaTableCache(lambda: torch.ones(4, dtype=torch.float64), maxsize=4)
        with self.assertRaisesRegex(RuntimeError, r"CUDA graph capture.*warmup"):
            cache.transfer_capturing(torch.device("cuda", 0))

    @unittest.skipUnless(HAS_CUDA, "requires CUDA")
    def test_live_cuda_graph_first_use_raises_and_post_warmup_succeeds(self):
        device = torch.device("cuda", torch.cuda.current_device())
        cache = reducers._CudaTableCache(lambda: torch.ones(8, dtype=torch.float64), maxsize=4)
        stream = torch.cuda.Stream(device=device)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with self.assertRaisesRegex(RuntimeError, r"CUDA graph capture.*warmup"):
                with torch.cuda.graph(graph, stream=stream):
                    cache.transfer_capturing(device)
        # Eager warmup stages the pinned copy; cold-cache capture after cache_clear() succeeds.
        warm = cache(device)
        cache.cache_clear()
        with torch.cuda.stream(stream):
            graph2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph2, stream=stream):
                captured = cache.transfer_capturing(device)
            graph2.replay()
        stream.synchronize()
        torch.testing.assert_close(captured, warm, rtol=0, atol=0)


def _run_uneven_ddp_worker(rank: int, store_path: str) -> None:
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        preds, target = _uneven_ddp_dataset()
        all_scores = twof.two_f_model(preds, target, channel_dim=-2)

        # Strictly local single-process reference (sync_on_compute=False so it never all-reduces).
        single = twof.TwoFModel(channel_dim=-2, sync_on_compute=False)
        single.update(preds, target)
        expected_e1 = single.compute()
        torch.testing.assert_close(expected_e1, all_scores.mean(), rtol=0, atol=1e-12)

        # Epoch 1: uneven example counts (6 vs 3) and uneven batch counts with partial final batches.
        # Rank 0: [3, 2, 1] -> indices 0..5 (6 examples)
        # Rank 1: [2, 1]    -> indices 6..8 (3 examples)
        r0_mean_e1 = all_scores[:6].mean().item()
        r1_mean_e1 = all_scores[6:].mean().item()
        unweighted_e1 = 0.5 * (r0_mean_e1 + r1_mean_e1)
        assert abs(expected_e1.item() - r0_mean_e1) > 0.5, (expected_e1.item(), r0_mean_e1)
        assert abs(unweighted_e1 - expected_e1.item()) > 0.5, (unweighted_e1, expected_e1.item())

        metric = twof.TwoFModel(channel_dim=-2)
        if rank == 0:
            metric.update(preds[0:3], target[0:3])
            metric.update(preds[3:5], target[3:5])
            metric.update(preds[5:6], target[5:6])
            assert metric.total.item() == 6
        else:
            metric.update(preds[6:8], target[6:8])
            metric.update(preds[8:9], target[8:9])
            assert metric.total.item() == 3

        got_e1 = metric.compute()
        got_e1_repeat = metric.compute()
        torch.testing.assert_close(got_e1, expected_e1, rtol=0, atol=1e-12)
        torch.testing.assert_close(got_e1_repeat, got_e1, rtol=0, atol=0)
        metric.sync()
        assert metric.total.item() == 9
        metric.unsync()
        assert metric.total.item() == (6 if rank == 0 else 3)

        # Reset and run Epoch 2 with reversed imbalance (2 vs 5) using forward() + update().
        metric.reset()
        assert metric.total.item() == 0 and metric.sum_score.item() == 0.0

        # Epoch 2 uses indices [0, 1] on rank 0 (batches [1, 1], high scores) and
        # [4, 5, 6, 7, 8] on rank 1 ([2, 2, 1], mostly low scores).
        e2_r0 = [0, 1]
        e2_r1 = [4, 5, 6, 7, 8]
        e2_all = e2_r0 + e2_r1
        single.reset()
        single.update(preds[e2_all], target[e2_all])
        expected_e2 = single.compute()
        torch.testing.assert_close(expected_e2, all_scores[e2_all].mean(), rtol=0, atol=1e-12)
        assert abs(expected_e2.item() - expected_e1.item()) > 0.5
        assert abs(expected_e2.item() - all_scores[e2_r0].mean().item()) > 0.5
        unweighted_e2 = 0.5 * (all_scores[e2_r0].mean().item() + all_scores[e2_r1].mean().item())
        assert abs(unweighted_e2 - expected_e2.item()) > 0.5

        if rank == 0:
            batch_val = metric(preds[e2_r0[:1]], target[e2_r0[:1]])
            torch.testing.assert_close(batch_val, all_scores[e2_r0[:1]].mean(), rtol=0, atol=1e-12)
            metric.update(preds[e2_r0[1:]], target[e2_r0[1:]])
            assert metric.total.item() == 2
        else:
            batch_val = metric(preds[e2_r1[:2]], target[e2_r1[:2]])
            torch.testing.assert_close(batch_val, all_scores[e2_r1[:2]].mean(), rtol=0, atol=1e-12)
            metric.update(preds[e2_r1[2:4]], target[e2_r1[2:4]])
            metric.update(preds[e2_r1[4:]], target[e2_r1[4:]])
            assert metric.total.item() == 5

        got_e2 = metric.compute()
        torch.testing.assert_close(got_e2, expected_e2, rtol=0, atol=1e-12)

        # Reset and run Epoch 3 (single partial batch on rank 0 vs 4 examples [3, 1] on rank 1).
        metric.reset()
        e3_r0 = [8]
        e3_r1 = [0, 2, 3, 7]
        e3_all = e3_r0 + e3_r1
        single.reset()
        single.update(preds[e3_all], target[e3_all])
        expected_e3 = single.compute()
        torch.testing.assert_close(expected_e3, all_scores[e3_all].mean(), rtol=0, atol=1e-12)
        assert abs(expected_e3.item() - all_scores[e3_r0].mean().item()) > 0.5
        if rank == 0:
            metric.update(preds[e3_r0], target[e3_r0])
        else:
            metric.update(preds[e3_r1[:3]], target[e3_r1[:3]])
            metric.update(preds[e3_r1[3:]], target[e3_r1[3:]])
        got_e3 = metric.compute()
        torch.testing.assert_close(got_e3, expected_e3, rtol=0, atol=1e-12)

        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class UnevenWorkloadDDP(unittest.TestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "POSIX gloo distributed backend unavailable",
    )
    def test_uneven_batches_partial_tails_and_repeated_reset_match_single_process(self):
        script = str(Path(__file__).resolve())
        base_cmd = [sys.executable]
        if sys.flags.isolated:
            base_cmd.append("-I")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        if "GLOO_SOCKET_IFNAME" not in env:
            if sys.platform == "darwin":
                env["GLOO_SOCKET_IFNAME"] = "lo0"
            elif sys.platform.startswith("linux"):
                env["GLOO_SOCKET_IFNAME"] = "lo"

        with tempfile.TemporaryDirectory() as work:
            store_path = os.path.join(work, "uneven_ddp_store")
            procs = [
                subprocess.Popen(
                    [*base_cmd, script, "--uneven-ddp-worker", str(rank), store_path],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for rank in range(2)
            ]
            outputs = []
            try:
                for proc in procs:
                    out, err = proc.communicate(timeout=60)
                    outputs.append((proc.returncode, out, err))
            except Exception:
                for proc in procs:
                    proc.kill()
                raise
            for rank, (code, out, err) in enumerate(outputs):
                self.assertEqual(code, 0, f"rank {rank} exited {code}\nstdout:\n{out}\nstderr:\n{err}")


class CrossPlatformSmoke(unittest.TestCase):
    def test_parity_and_gradient_direction_smoke(self):
        preds, target = _active_stereo_pair(SAMPLES)
        ref_pcm = (target * 32768).round().clamp_max(32767).short()
        est_pcm = (preds * 32768).clamp_max(32767)

        scalar = waveform.score(ref_pcm, est_pcm)
        batched = batch.score_batch(ref_pcm.unsqueeze(0), est_pcm.unsqueeze(0))
        norm = twof.two_f_model(preds, target, channel_dim=-2)

        self.assertGreater(scalar.clipped.item(), 0.0)
        self.assertLess(scalar.clipped.item(), 100.0)
        torch.testing.assert_close(batched.raw[0], scalar.raw, rtol=0, atol=4e-8)
        torch.testing.assert_close(norm, batched.clipped[0], rtol=0, atol=0)

        # Directional derivative vs centered finite difference + detached negative control.
        gain = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        val = twof.two_f_model(gain * preds, target, channel_dim=-2)
        (grad_gain,) = torch.autograd.grad(val, gain)
        self.assertTrue(torch.isfinite(grad_gain).item())
        h = 1e-6
        slope = (
            twof.two_f_model((0.5 + h) * preds, target, channel_dim=-2)
            - twof.two_f_model((0.5 - h) * preds, target, channel_dim=-2)
        ).item() / (2 * h)
        self.assertGreater(abs(slope), 1e-3)
        self.assertAlmostEqual(grad_gain.item(), slope, delta=0.002 * abs(slope))

        # Detached negative control must give zero gradient and fail finite-difference parity.
        gain_det = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        val_det = twof.two_f_model((gain_det * preds).detach(), target, channel_dim=-2)
        self.assertIsNone(val_det.grad_fn)


class CheckpointForwardModeLimit(unittest.TestCase):
    """Pin PyTorch's error under forward mode over the backward pass of a checkpoint."""

    @staticmethod
    def _checkpoint(region):  # every checkpoint option at its default
        return lambda *args: checkpoint(region, *args, use_reentrant=False)

    @staticmethod
    def _score(reference, degraded):
        return twof.two_f_model_details(reference=reference, degraded=degraded).raw.sum()

    def _nested_checkpoints(self, reference, preds):
        """Two checkpoints inside a third, fed our score. Returns a gradient function."""
        weight = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        first = self._checkpoint(lambda d, w: d.sin() + w)
        second = self._checkpoint(lambda d, w: d.sin() + w.sin())

        def outer(x, w):
            d = self._score(reference, x)
            return first(d, w) + second(d, w)

        out = self._checkpoint(outer)(preds, weight)
        right = 1 + weight.detach().cos()
        return (lambda c: torch.autograd.grad(out, weight, c)[0]), right

    def _penalty_in_one_checkpoint(self, reference, preds):
        """One checkpoint with a gradient penalty taken at a detached point."""
        weight = torch.ones_like(reference, requires_grad=True)

        def region(x, w):
            point = x.detach()
            point.requires_grad = True
            slope = torch.autograd.grad(self._score(reference, point), point, create_graph=True)[0]
            return (w * slope).square().sum() + (w * x).sin().sum()

        right = torch.autograd.grad(region(preds, weight), weight)[0]
        out = self._checkpoint(region)(preds, weight)
        return (lambda c: torch.autograd.grad(out, weight, c)[0]), right

    def test_checkpoints_give_the_documented_derivative(self):
        generator = torch.Generator().manual_seed(3)
        reference = torch.rand(SAMPLES, generator=generator, dtype=torch.float64) * 0.8 - 0.4
        preds = (reference * 0.5).requires_grad_()
        one = torch.tensor(1.0, dtype=torch.float64)

        for trigger in (self._nested_checkpoints, self._penalty_in_one_checkpoint):
            for pullback in ("backward", "dual_level", "jvp", "jacfwd"):
                with self.subTest(trigger=trigger.__name__, pullback=pullback):
                    row, right = trigger(reference, preds)
                    if pullback == "backward":
                        self.assertTrue(torch.allclose(row(one), right))
                        continue
                    if pullback == "dual_level":
                        with forward_ad.dual_level():
                            tangent = forward_ad.unpack_dual(row(forward_ad.make_dual(one, one))).tangent
                        self.assertTrue(torch.allclose(tangent, right))
                        continue
                    if pullback == "jvp":
                        forward = lambda: torch.func.jvp(row, (one,), (one,))[1]
                    else:
                        forward = lambda: torch.func.jacfwd(row)(one)
                    # TorchVersion orders pre-releases before the release.
                    if (trigger.__name__, pullback) == ("_nested_checkpoints", "jacfwd") \
                            and torch.__version__ < "2.12":
                        with self.assertRaises(RuntimeError):
                            forward()
                        continue
                    # PyTorch returns a wrong value. If it stops, revisit the note in README.md.
                    self.assertGreater(((forward() - right).norm() / right.norm()).item(), 0.1)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--uneven-ddp-worker":
        _run_uneven_ddp_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

"""TorchMetrics integration, mixed-precision casts, reset/rounding fixtures and 2-rank DDP checks."""
import copy
import datetime
import gc
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import weakref

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch2fmodel as twof
from torch2fmodel.functional import two_f_model

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    import torchmetrics
    from torchmetrics import MetricCollection

SAMPLES = 4096


def _stereo_wave(
    length: int,
    periods: tuple[int, int],
    amplitudes: tuple[int, int],
    disturb_left: tuple[int, int],
    disturb_right: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build an active nonidentity stereo pair [2, length] with unequal channels."""
    i = torch.arange(length, dtype=torch.float64)
    ref_l = amplitudes[0] * (2 * ((i // periods[0]) % 2) - 1)
    ref_r = amplitudes[1] * (2 * ((i // periods[1]) % 2) - 1)
    target = torch.stack((ref_l, ref_r)) / 32768.0
    preds = target.clone()
    preds[0, :1536] = (disturb_left[1] * (2 * ((i[:1536] // disturb_left[0]) % 2) - 1)) / 32768.0
    preds[1, 1024:2560] = (
        disturb_right[1] * (2 * ((i[1024:2560] // disturb_right[0]) % 2) - 1)
    ) / 32768.0
    return preds.float(), target.float()


def _joint_stereo_batches() -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Return two distinct active nonidentity joint-stereo batches with unequal scores."""
    b1_pairs = (
        _stereo_wave(SAMPLES, (29, 43), (7000, 5200), (11, 14000), (17, 9000)),
        _stereo_wave(SAMPLES, (31, 47), (6400, 4800), (13, 19000), (19, 15000)),
    )
    b2_pairs = (
        _stereo_wave(SAMPLES, (23, 41), (8200, 6100), (9, 9500), (21, 6800)),
        _stereo_wave(SAMPLES, (37, 53), (6000, 4500), (7, 22000), (15, 16500)),
        _stereo_wave(SAMPLES, (19, 35), (7500, 5800), (5, 28000), (11, 24000)),
    )
    batch1 = (torch.stack([p for p, _ in b1_pairs]), torch.stack([t for _, t in b1_pairs]))
    batch2 = (torch.stack([p for p, _ in b2_pairs]), torch.stack([t for _, t in b2_pairs]))
    return batch1, batch2


if HAS_TORCHMETRICS:
    class _StockMetric(twof.TwoFModel):
        """Negative control: stock torchmetrics.Metric._apply narrows float64/int64 under set_dtype."""

        _apply = torchmetrics.Metric._apply


class OptionalMetricsExtra(unittest.TestCase):
    def test_lazy_export_and_clear_error_without_torchmetrics(self):
        self.assertIn("TwoFModel", twof.__all__)
        self.assertIn("TwoFModel", dir(twof))
        with self.assertRaises(AttributeError):
            _ = twof.NotARealAttribute

        if not HAS_TORCHMETRICS:
            self.assertNotIn("torchmetrics", sys.modules)
            self.assertNotIn("torch2fmodel.metric", sys.modules)
            preds, target = _stereo_wave(SAMPLES, (29, 43), (7000, 5200), (11, 14000), (17, 9000))
            score = twof.two_f_model(preds, target, channel_dim=-2)
            self.assertGreater(score.item(), 0.0)
            self.assertLess(score.item(), 100.0)
            for access in (
                lambda: twof.TwoFModel,
                lambda: importlib.import_module("torch2fmodel.metric"),
            ):
                with self.assertRaises(ModuleNotFoundError) as raised:
                    access()
                self.assertEqual(raised.exception.name, "torchmetrics")
                self.assertIn("torch2fmodel[metrics]", str(raised.exception))

        # Subprocess control: block torchmetrics before importing torch2fmodel so
        # lazy import and named error are verified in both Torch-only and [metrics] envs.
        probe = (
            "import importlib, sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'torchmetrics' or name.startswith('torchmetrics.'):\n"
            "            raise ModuleNotFoundError('blocked', name='torchmetrics')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Block())\n"
            "import torch, torch2fmodel as twof\n"
            "assert 'torchmetrics' not in sys.modules\n"
            "assert 'torch2fmodel.metric' not in sys.modules\n"
            "x = torch.zeros(1, 16)\n"
            "assert twof.two_f_model(x, x).item() == 100.0\n"
            "for fn in (lambda: twof.TwoFModel, lambda: importlib.import_module('torch2fmodel.metric')):\n"
            "    try:\n"
            "        fn()\n"
            "    except ModuleNotFoundError as exc:\n"
            "        assert exc.name == 'torchmetrics', exc\n"
            "        assert 'torch2fmodel[metrics]' in str(exc), exc\n"
            "    else:\n"
            "        raise AssertionError('Expected ModuleNotFoundError without torchmetrics')\n"
        )
        cmd = [sys.executable]
        if sys.flags.isolated:
            cmd.append("-I")
        cmd.extend(["-c", probe])
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class TorchMetricsAndDtypeHardening(unittest.TestCase):
    def test_torchmetrics_contract_and_metric_collection(self):
        (_, _), (preds_b, target_b) = _joint_stereo_batches()
        metric = twof.TwoFModel(channel_dim=-2)
        self.assertIsInstance(metric, torchmetrics.Metric)
        self.assertIs(metric.full_state_update, False)
        self.assertIs(metric.higher_is_better, True)
        self.assertIs(metric.is_differentiable, True)
        self.assertEqual(list(metric.buffers()), [])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            empty = metric.compute()
        self.assertEqual(empty.dtype, torch.float64)
        self.assertTrue(torch.isnan(empty).item())

        collection = MetricCollection(
            {"two_f": twof.TwoFModel(), "stereo": twof.TwoFModel(channel_dim=-2)}
        )
        collection.update(preds_b, target_b)
        result = collection.compute()
        expected_mono = two_f_model(preds_b, target_b).mean()
        expected_stereo = two_f_model(preds_b, target_b, channel_dim=-2).mean()
        torch.testing.assert_close(result["two_f"], expected_mono, rtol=0, atol=0)
        torch.testing.assert_close(result["stereo"], expected_stereo, rtol=0, atol=0)
        self.assertEqual(collection["two_f"].total.item(), 6)
        self.assertEqual(collection["stereo"].total.item(), 3)

        collection.reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            empty_col = collection.compute()
        self.assertTrue(torch.isnan(empty_col["two_f"]).item())
        self.assertTrue(torch.isnan(empty_col["stereo"]).item())

    def test_large_sum_after_dtype_type_set_dtype_and_combined_moves(self):
        (_, _), (preds_b, target_b) = _joint_stereo_batches()
        preds, target = preds_b[0], target_b[0]
        base = two_f_model(preds, target, channel_dim=-2)
        self.assertGreater(base.item(), 0)
        self.assertLess(base.item(), 100)

        # Negative control: stock Metric._apply overflows sum_score in float16
        # and casts integer total to float16 under set_dtype(torch.float16).
        control = _StockMetric(channel_dim=-2)
        control.update(preds, target)
        control.update(torch.zeros(700, 1, 1), torch.zeros(700, 1, 1))
        control.set_dtype(torch.float16)
        self.assertEqual(control.sum_score.dtype, torch.float16)
        self.assertEqual(control.total.dtype, torch.float16)
        self.assertTrue(torch.isinf(control.sum_score).item())

        perfect = torch.zeros(700, 1, 1)  # 700 * 100 = 70,000 > 65,504 (float16 max).
        transforms = (
            ("half", lambda m: m.half()),
            ("bfloat16", lambda m: m.bfloat16()),
            ("float", lambda m: m.float()),
            ("type_float16", lambda m: m.type(torch.float16)),
            ("type_float32", lambda m: m.type(torch.float32)),
            ("type_float64", lambda m: m.type(torch.float64)),
            ("type_int32", lambda m: m.type(torch.int32)),
            ("to_cpu_float16", lambda m: m.to(device="cpu", dtype=torch.float16)),
            ("to_cpu0_float16", lambda m: m.to(device="cpu:0", dtype=torch.float16)),
            ("to_cpu0_bfloat16", lambda m: m.to(device="cpu:0", dtype=torch.bfloat16)),
        )
        for wrap in (False, True):
            metric = twof.TwoFModel(channel_dim=-2)
            holder = torch.nn.ModuleList([metric]) if wrap else metric
            metric.update(preds, target)
            metric.update(perfect, perfect)
            expected_total = base.double() + 70_000.0
            expected_count = 701
            ops = transforms if wrap else (
                *transforms,
                ("set_dtype_float16", lambda m: m.set_dtype(torch.float16)),
                ("set_dtype_bfloat16", lambda m: m.set_dtype(torch.bfloat16)),
            )
            for name, op in ops:
                with self.subTest(parent=wrap, transform=name):
                    op(holder)
                    self.assertEqual(metric.sum_score.dtype, torch.float64)
                    self.assertEqual(metric.total.dtype, torch.int64)
                    self.assertEqual(metric.dtype, torch.float64)
                    self.assertEqual(metric.sum_score.device, torch.device("cpu"))
                    self.assertEqual(metric.total.device, torch.device("cpu"))
                    self.assertEqual(torch.is_inference(metric.sum_score),
                                     torch.is_inference(metric.total))
                    self.assertEqual(metric.total.item(), expected_count)
                    torch.testing.assert_close(metric.compute(),
                                               expected_total / expected_count,
                                               rtol=0, atol=0)
                    # Accumulate another active example after each conversion.
                    metric.update(preds, target)
                    expected_total = expected_total + base.double()
                    expected_count += 1
                    self.assertEqual(metric.sum_score.dtype, torch.float64)
                    self.assertEqual(metric.total.dtype, torch.int64)
                    self.assertEqual(metric.total.item(), expected_count)
                    torch.testing.assert_close(metric.compute(),
                                               expected_total / expected_count,
                                               rtol=0, atol=0)
            # Reset after casts still restores float64 sum_score and int64 total.
            metric.reset()
            self.assertEqual(metric.sum_score.dtype, torch.float64)
            self.assertEqual(metric.total.dtype, torch.int64)

    def test_combined_device_and_dtype_move_to_meta_device_error_and_inference_copy(self):
        (_, _), (preds_b, target_b) = _joint_stereo_batches()
        for wrap in (False, True):
            metric = twof.TwoFModel(channel_dim=-2)
            holder = torch.nn.ModuleList([metric]) if wrap else metric
            holder.to(device="meta", dtype=torch.float16)
            self.assertEqual(metric.sum_score.device, torch.device("meta"))
            self.assertEqual(metric.total.device, torch.device("meta"))
            self.assertEqual(metric.sum_score.dtype, torch.float64)
            self.assertEqual(metric.total.dtype, torch.int64)
            holder.type(torch.float32)
            self.assertEqual(metric.sum_score.device, torch.device("meta"))
            self.assertEqual(metric.total.device, torch.device("meta"))
            self.assertEqual(metric.sum_score.dtype, torch.float64)
            self.assertEqual(metric.total.dtype, torch.int64)
            # Device mismatch raises RuntimeError (matching torchzimtohrli and TorchMetrics).
            with self.assertRaises(RuntimeError):
                metric(preds_b[:1], target_b[:1])
            with self.assertRaises(RuntimeError):
                metric.update(preds_b[:1], target_b[:1])

        # Inference state moved with a combined same-device copy + float cast
        # stays aligned in inference status and remains writable.
        x = torch.zeros(1, 1, 16)
        with torch.inference_mode():
            m1 = twof.TwoFModel(channel_dim=-2)
            m1.update(x, x)
        m1.to(device="cpu:0", dtype=torch.float16)
        self.assertFalse(torch.is_inference(m1.sum_score))
        self.assertFalse(torch.is_inference(m1.total))
        self.assertEqual(m1.sum_score.dtype, torch.float64)
        self.assertEqual(m1.total.dtype, torch.int64)
        m1.update(x, x)
        self.assertEqual(m1.total.item(), 2)
        self.assertEqual(m1.compute().item(), 100.0)

        m2 = twof.TwoFModel(channel_dim=-2)
        m2.update(x, x)
        with torch.inference_mode():
            m2.to(device="cpu:0", dtype=torch.float16)
            self.assertTrue(torch.is_inference(m2.sum_score))
            self.assertTrue(torch.is_inference(m2.total))
            self.assertEqual(m2.sum_score.dtype, torch.float64)
            self.assertEqual(m2.total.dtype, torch.int64)
            m2.update(x, x)
            self.assertEqual(m2.total.item(), 2)
        # Out-of-place state updates also allow writing outside inference_mode afterward.
        m2.update(x, x)
        self.assertEqual(m2.total.item(), 3)

    def test_copy_clone_after_differentiable_forward_and_merge_state(self):
        (_, _), (preds_b, target_b) = _joint_stereo_batches()
        preds0 = preds_b[:1].clone().requires_grad_()
        metric = twof.TwoFModel(channel_dim=-2)
        value = metric(preds0, target_b[:1])
        self.assertTrue(value.requires_grad)
        self.assertFalse(metric.sum_score.requires_grad)
        self.assertFalse(metric._forward_cache.requires_grad)

        # Both deepcopy and TorchMetrics clone() work immediately after differentiable forward.
        for copier in (copy.deepcopy, twof.TwoFModel.clone):
            with self.subTest(copier=copier.__name__):
                copied = copier(metric)
                torch.testing.assert_close(copied.compute(), metric.compute(), rtol=0, atol=0)
                self.assertEqual(copied.total.item(), 1)

        # Dropping the returned tensor frees the autograd graph (not retained by _forward_cache).
        val_ref = weakref.ref(value)
        preds_ref = weakref.ref(preds0)
        del value, preds0
        gc.collect()
        self.assertIsNone(val_ref())
        self.assertIsNone(preds_ref())

        # merge_state combines unequal counts, invalidates _computed, and restores on failure.
        first_mean = metric.compute()
        other = twof.TwoFModel(channel_dim=-2)
        other.update(preds_b[1:], target_b[1:])
        metric.merge_state(other)
        expected = two_f_model(preds_b, target_b, channel_dim=-2).mean()
        self.assertEqual(metric.total.item(), 3)
        torch.testing.assert_close(metric.compute(), expected, rtol=0, atol=0)
        self.assertNotAlmostEqual(first_mean.item(), expected.item(), places=1)

        before = (metric.sum_score.clone(), metric.total.clone(), metric.compute())
        with self.assertRaises(ValueError):
            metric.merge_state({"sum_score": torch.tensor(1.0, dtype=torch.float64)})
        self.assertTrue(torch.equal(metric.sum_score, before[0]))
        self.assertTrue(torch.equal(metric.total, before[1]))
        torch.testing.assert_close(metric.compute(), before[2], rtol=0, atol=0)

        # Cross-device meta merge_state raises RuntimeError naming both devices without
        # moving local state or breaking subsequent CPU updates (both directions).
        meta_metric = twof.TwoFModel(channel_dim=-2).to("meta")
        meta_dict = {
            "sum_score": torch.empty((), dtype=torch.float64, device="meta"),
            "total": torch.empty((), dtype=torch.int64, device="meta"),
        }
        mixed_dict = {
            "sum_score": torch.tensor(1.0, dtype=torch.float64),
            "total": torch.empty((), dtype=torch.int64, device="meta"),
        }
        for incoming in (meta_metric, meta_dict, mixed_dict):
            with self.subTest(incoming=type(incoming).__name__):
                with self.assertRaisesRegex(RuntimeError, r"meta.*cpu|cpu.*meta"):
                    metric.merge_state(incoming)
                self.assertEqual(metric.sum_score.device, torch.device("cpu"))
                self.assertEqual(metric.total.device, torch.device("cpu"))
                self.assertTrue(torch.equal(metric.sum_score, before[0]))
                self.assertTrue(torch.equal(metric.total, before[1]))
                torch.testing.assert_close(metric.compute(), before[2], rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, r"meta.*cpu|cpu.*meta"):
            meta_metric.merge_state(metric)
        self.assertEqual(meta_metric.sum_score.device, torch.device("meta"))
        self.assertEqual(meta_metric.total.device, torch.device("meta"))

        # Floating-point incoming total is rejected so total stays int64.
        with self.assertRaisesRegex(TypeError, "torch.int64"):
            metric.merge_state({
                "sum_score": torch.tensor(1.0, dtype=torch.float64),
                "total": torch.tensor(1.0, dtype=torch.float32),
            })
        self.assertEqual(metric.total.dtype, torch.int64)
        self.assertTrue(torch.equal(metric.sum_score, before[0]))
        self.assertTrue(torch.equal(metric.total, before[1]))

        # Subsequent CPU update still succeeds cleanly after rejected cross-device merges.
        metric.update(preds_b[:1], target_b[:1])
        self.assertEqual(metric.sum_score.device, torch.device("cpu"))
        self.assertEqual(metric.total.item(), 4)
        expected_four = (
            two_f_model(preds_b, target_b, channel_dim=-2).sum()
            + two_f_model(preds_b[:1], target_b[:1], channel_dim=-2).sum()
        ) / 4
        torch.testing.assert_close(metric.compute(), expected_four, rtol=0, atol=0)

        # Atomic compute failure control: a failed sync leaves local state intact.
        m_sync = twof.TwoFModel(channel_dim=-2)
        m_sync.update(preds_b[:1], target_b[:1])
        before_sync = (m_sync.sum_score.clone(), m_sync.total.clone(), m_sync._is_synced)
        with patch.object(m_sync, "sync", side_effect=RuntimeError("injected sync failure")):
            with self.assertRaisesRegex(RuntimeError, "injected sync failure"):
                m_sync.compute()
        self.assertTrue(torch.equal(m_sync.sum_score, before_sync[0]))
        self.assertTrue(torch.equal(m_sync.total, before_sync[1]))
        self.assertEqual(m_sync._is_synced, before_sync[2])


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class ResetStereoAndRoundingFixture(unittest.TestCase):
    def test_reset_followed_by_distinct_active_joint_stereo_batch(self):
        (p1, t1), (p2, t2) = _joint_stereo_batches()
        s1 = two_f_model(p1, t1, channel_dim=-2)
        s2 = two_f_model(p2, t2, channel_dim=-2)

        # Verify every example is active and nonidentity, and batch 2 has three unequal scores.
        self.assertTrue(((s1 > 0) & (s1 < 100)).all().item())
        self.assertTrue(((s2 > 0) & (s2 < 100)).all().item())
        self.assertEqual(len({round(v, 2) for v in s2.tolist()}), 3, s2.tolist())
        self.assertGreater(abs(s1.mean().item() - s2.mean().item()), 1.0)

        # Joint stereo differs from treating the two channels as independent mono examples.
        mono_s2 = two_f_model(p2, t2)
        self.assertEqual(mono_s2.shape, (3, 2))
        self.assertGreater((mono_s2[:, 0] - mono_s2[:, 1]).abs().max().item(), 1.0)
        self.assertGreater(abs(s2.mean().item() - mono_s2.mean().item()), 0.1)

        metric = twof.TwoFModel(channel_dim=-2)
        batch1_mean = metric(p1, t1)
        torch.testing.assert_close(batch1_mean, s1.mean(), rtol=0, atol=0)
        torch.testing.assert_close(metric.compute(), s1.mean(), rtol=0, atol=0)

        metric.reset()
        self.assertEqual(metric.sum_score.item(), 0.0)
        self.assertEqual(metric.total.item(), 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.assertTrue(torch.isnan(metric.compute()).item())

        metric.update(p2, t2)
        self.assertEqual(metric.total.item(), 3)
        torch.testing.assert_close(metric.compute(), s2.mean(), rtol=0, atol=0)
        self.assertNotAlmostEqual(metric.compute().item(), s1.mean().item(), places=1)

    def test_independent_fixture_visibly_distinguishes_rounding(self):
        # McGill's activity gate requires sum(|ref|) > 200 over 5 consecutive samples.
        # Five samples of magnitude 40 sum to 200 (inactive -> score 100),
        # whereas magnitude 41 sums to 205 (active -> score << 100).
        i = torch.arange(SAMPLES, dtype=torch.float64)
        sign_ref = 2 * ((i // 31) % 2) - 1
        sign_dist = 2 * ((i // 13) % 2) - 1
        loud_pred = (6000.0 * sign_dist / 32768.0)[None, :]  # [1, SAMPLES]

        # 1. Exact half-integer 40.5 counts: nearest-even rounds to 40 (inactive -> 100),
        # while half-away-from-zero rounds to 41 (active -> << 100).
        target_half_even = (40.5 * sign_ref / 32768.0)[None, :]
        ref_even = (target_half_even * 32768.0).round().short()
        ref_away = (target_half_even.sign() * (target_half_even.abs() * 32768.0 + 0.5).floor()).short()
        self.assertEqual(ref_even.abs().max().item(), 40)
        self.assertEqual(ref_away.abs().max().item(), 41)
        score_even = twof.score_batch(ref_even[None], loud_pred[None] * 32768.0).clipped[0]
        score_away = twof.score_batch(ref_away[None], loud_pred[None] * 32768.0).clipped[0]
        self.assertEqual(score_even.item(), 100.0)
        self.assertLess(score_away.item(), 50.0)

        metric = twof.TwoFModel(channel_dim=-2)
        got_even = metric(loud_pred, target_half_even)
        torch.testing.assert_close(got_even, score_even, rtol=0, atol=0)
        self.assertGreater(abs(got_even.item() - score_away.item()), 50.0)

        # 2. Exact binary fraction 40.75 counts: nearest-even rounds to 41 (active -> << 100),
        # while truncation toward zero gives 40 (inactive -> 100).
        target_three_quarter = (40.75 * sign_ref / 32768.0)[None, :]
        ref_round = (target_three_quarter * 32768.0).round().short()
        ref_trunc = (target_three_quarter * 32768.0).short()
        self.assertEqual(ref_round.abs().max().item(), 41)
        self.assertEqual(ref_trunc.abs().max().item(), 40)
        score_round = twof.score_batch(ref_round[None], loud_pred[None] * 32768.0).clipped[0]
        score_trunc = twof.score_batch(ref_trunc[None], loud_pred[None] * 32768.0).clipped[0]
        self.assertLess(score_round.item(), 50.0)
        self.assertEqual(score_trunc.item(), 100.0)

        metric.reset()
        got_round = metric(loud_pred, target_three_quarter)
        torch.testing.assert_close(got_round, score_round, rtol=0, atol=0)
        self.assertGreater(abs(got_round.item() - score_trunc.item()), 50.0)

        # 3. Fractional prediction counts are retained rather than rounded to PCM16.
        # Start from an active interior-score pair so clipping at 100 cannot hide the difference.
        base_target = (6000.0 * sign_ref / 32768.0)[None, :]
        base_pred = base_target.clone()
        base_pred[0, :1536] = (14000.0 * sign_dist[:1536]) / 32768.0
        frac_pred = base_pred + (0.45 * sign_dist / 32768.0)[None, :]
        rounded_pred = (frac_pred * 32768.0).round() / 32768.0
        self.assertTrue(torch.equal(rounded_pred, base_pred))
        score_frac = two_f_model(frac_pred, base_target, channel_dim=-2)
        score_rounded_pred = two_f_model(rounded_pred, base_target, channel_dim=-2)
        ref_base = (base_target * 32768.0).round().short()
        expected_frac = twof.score_batch(ref_base[None], frac_pred[None] * 32768.0).clipped[0]
        torch.testing.assert_close(score_frac, expected_frac, rtol=0, atol=0)
        self.assertGreater(score_frac.item(), 0.0)
        self.assertLess(score_frac.item(), 100.0)
        self.assertNotEqual(score_frac.item(), score_rounded_pred.item())


class _ModelWithMetricAndBuffer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.register_buffer("probe_buffer", torch.zeros((), dtype=torch.int64), persistent=False)
        self.metric = twof.TwoFModel(channel_dim=-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def _run_dist_worker(rank: int, store_path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        (p1, t1), (p2, t2) = _joint_stereo_batches()
        ref_b2 = two_f_model(p2, t2, channel_dim=-2)
        ref_b2_mean = ref_b2.mean()

        # 1. Two ranks with unequal batch sizes: rank 0 scores 1 pair, rank 1 scores 2 pairs.
        metric = twof.TwoFModel(channel_dim=-2)
        if rank == 0:
            metric.update(p2[:1], t2[:1])
            assert metric.total.item() == 1
        else:
            metric.update(p2[1:], t2[1:])
            assert metric.total.item() == 2
        local_before = (metric.sum_score / metric.total).item()
        assert abs(local_before - ref_b2_mean.item()) > 0.5, (rank, local_before, ref_b2_mean.item())

        # TorchMetrics native compute() synchronizes sum_score and total across ranks.
        synced_mean = metric.compute()
        assert metric.sum_score.dtype == torch.float64
        assert metric.total.dtype == torch.int64
        torch.testing.assert_close(synced_mean, ref_b2_mean, rtol=0, atol=1e-12)

        # Explicit sync() / unsync() restores local per-rank state after global reduction.
        metric.sync()
        assert metric.total.item() == 3
        torch.testing.assert_close(metric.sum_score / metric.total, ref_b2_mean, rtol=0, atol=1e-12)
        metric.unsync()
        assert metric.total.item() == (1 if rank == 0 else 2)

        # 2. Zero-example rank + active rank: rank 0 has 0 pairs, rank 1 has 2 pairs.
        metric.reset()
        if rank == 1:
            metric.update(p2[1:], t2[1:])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            zero_rank_mean = metric.compute()
        torch.testing.assert_close(zero_rank_mean, ref_b2[1:].mean(), rtol=0, atol=1e-12)

        # 3. All-zero ranks return float64 NaN on compute().
        metric.reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            empty_mean = metric.compute()
        assert empty_mean.dtype == torch.float64 and torch.isnan(empty_mean).item()

        # 4. Reset followed by a different active nonidentity batch with reversed unequal sizes.
        # Rank 0 scores 2 pairs from batch 1; rank 1 scores 1 pair from batch 2.
        mixed_ref = torch.cat((two_f_model(p1, t1, channel_dim=-2), ref_b2[:1])).mean()
        if rank == 0:
            metric.update(p1, t1)
        else:
            metric.update(p2[:1], t2[:1])
        mixed_mean = metric.compute()
        torch.testing.assert_close(mixed_mean, mixed_ref, rtol=0, atol=1e-12)
        assert abs(mixed_mean.item() - ref_b2_mean.item()) > 0.5

        # 5. Native MetricCollection across two unequal ranks.
        collection = MetricCollection(
            {"two_f": twof.TwoFModel(), "stereo": twof.TwoFModel(channel_dim=-2)}
        )
        if rank == 0:
            collection.update(p2[:1], t2[:1])
        else:
            collection.update(p2[1:], t2[1:])
        col_out = collection.compute()
        torch.testing.assert_close(col_out["two_f"], two_f_model(p2, t2).mean(), rtol=0, atol=1e-12)
        torch.testing.assert_close(col_out["stereo"], ref_b2_mean, rtol=0, atol=1e-12)

        # 6. DistributedDataParallel buffer-broadcast control:
        # DDP with broadcast_buffers=True overwrites registered nn.Module buffers on rank 1
        # (verified by probe_buffer), whereas TorchMetrics states are not registered buffers
        # and stay independent per rank across DDP forward. Keeping TwoFModel outside DDP
        # (or using broadcast_buffers=False) remains the cleanest isolation pattern.
        dummy_in = torch.ones(2)
        ddp_broadcast = DistributedDataParallel(_ModelWithMetricAndBuffer(), broadcast_buffers=True)
        ddp_broadcast.module.probe_buffer.fill_(10 + rank)
        m_inside = ddp_broadcast.module.metric
        if rank == 0:
            m_inside.update(p2[:1], t2[:1])
        else:
            m_inside.update(p2[1:], t2[1:])
        _ = ddp_broadcast(dummy_in)
        assert ddp_broadcast.module.probe_buffer.item() == 10, (
            "Expected DDP broadcast_buffers=True to broadcast registered buffer from rank 0"
        )
        assert m_inside.total.item() == (1 if rank == 0 else 2)
        torch.testing.assert_close(m_inside.compute(), ref_b2_mean, rtol=0, atol=1e-12)

        # Recommended pattern: keep TwoFModel outside DistributedDataParallel.
        ddp_plain = DistributedDataParallel(torch.nn.Linear(2, 2), broadcast_buffers=True)
        outside = twof.TwoFModel(channel_dim=-2)
        _ = ddp_plain(dummy_in)
        if rank == 0:
            outside.update(p2[:1], t2[:1])
        else:
            outside.update(p2[1:], t2[1:])
        torch.testing.assert_close(outside.compute(), ref_b2_mean, rtol=0, atol=1e-12)

        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class DistributedTwoFModel(unittest.TestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(),
        "torch.distributed with the gloo backend is unavailable",
    )
    def test_two_rank_unequal_batches_and_ddp_isolation(self):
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
            store_path = os.path.join(work, "gloo_store")
            procs = [
                subprocess.Popen(
                    [*base_cmd, script, "--dist-worker", str(rank), store_path],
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


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--dist-worker":
        _run_dist_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

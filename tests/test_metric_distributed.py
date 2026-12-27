"""TorchMetrics integration, mixed-precision casts, reset/rounding fixtures and 2-rank DDP checks."""
import contextlib
import copy
import datetime
import gc
import importlib
import importlib.util
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import traceback
import time
import unittest
from unittest.mock import patch
import warnings
import weakref

import torch
from torch.autograd import forward_ad
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch2fmodel as twof
from torch2fmodel.batch import score_batch
from torch2fmodel.functional import two_f_model

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    import torchmetrics
    from torchmetrics import MetricCollection
    from torch2fmodel import metric as metric_module

SAMPLES = 4096


def _close_group() -> None:
    """Leave the process group without a race inside PyTorch.

    A gloo thread that frees a tensor while Python exits can abort the process, or hang it on
    Python 3.13 with PyTorch 2.10. A pause lets the thread finish first.
    """
    if torch.__version__ < "2.14" or sys.version_info < (3, 13):
        time.sleep(1)
    dist.destroy_process_group()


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

    def test_identical_metrics_can_share_a_compute_group(self):
        first, second = _joint_stereo_batches()
        collection = MetricCollection({"a": twof.TwoFModel(), "b": twof.TwoFModel()})
        collection.update(*first)
        self.assertEqual(len(collection.compute_groups), 1)
        collection.update(*second)
        expected = torch.cat([two_f_model(*pair).flatten() for pair in (first, second)]).mean()
        for result in collection.compute().values():
            torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)

    def test_metric_collection_mono_then_stereo_prevents_grouping_corruption(self):
        (p1, t1), (p2, t2) = _joint_stereo_batches()
        # [B, 1, T] mono batch where TwoFModel() and TwoFModel(channel_dim=-2) match identically,
        # followed by [B, 2, T] stereo batch where channel_dim=None counts 2*B mono clips while
        # channel_dim=-2 counts B joint-stereo clips with distinct scores.
        mono_p = p1[:, :1, :]
        mono_t = t1[:, :1, :]
        stereo_p = p2
        stereo_t = t2

        mono_only_a = two_f_model(mono_p, mono_t)
        mono_only_b = two_f_model(mono_p, mono_t, channel_dim=-2)
        torch.testing.assert_close(mono_only_a.reshape(-1), mono_only_b.reshape(-1), rtol=0, atol=0)

        ref_mono = twof.TwoFModel()
        ref_stereo = twof.TwoFModel(channel_dim=-2)
        for p, t in ((mono_p, mono_t), (stereo_p, stereo_t)):
            ref_mono.update(p, t)
            ref_stereo.update(p, t)
        expected_mono = ref_mono.compute()
        expected_stereo = ref_stereo.compute()
        self.assertEqual(ref_mono.total.item(), 8)
        self.assertEqual(ref_stereo.total.item(), 5)
        self.assertGreater(abs(expected_mono.item() - expected_stereo.item()), 0.1)

        # Both default compute_groups=True (protected by _ScopedDefaults) and explicit
        # compute_groups=False keep mono and joint-stereo metrics completely isolated.
        for compute_groups in (True, False):
            with self.subTest(compute_groups=compute_groups):
                collection = MetricCollection(
                    {
                        "two_f_mono": twof.TwoFModel(),
                        "two_f_stereo": twof.TwoFModel(channel_dim=-2),
                    },
                    compute_groups=compute_groups,
                )
                collection.update(mono_p, mono_t)
                self.assertEqual(collection["two_f_mono"].total.item(), 2)
                self.assertEqual(collection["two_f_stereo"].total.item(), 2)
                torch.testing.assert_close(
                    collection["two_f_mono"].sum_score,
                    collection["two_f_stereo"].sum_score,
                    rtol=0,
                    atol=0,
                )
                if compute_groups:
                    self.assertEqual(len(collection.compute_groups), 2)

                collection.update(stereo_p, stereo_t)
                out = collection.compute()
                self.assertEqual(collection["two_f_mono"].total.item(), 8)
                self.assertEqual(collection["two_f_stereo"].total.item(), 5)
                torch.testing.assert_close(out["two_f_mono"], expected_mono, rtol=0, atol=0)
                torch.testing.assert_close(out["two_f_stereo"], expected_stereo, rtol=0, atol=0)

                # Post-reset stereo update remains isolated.
                collection.reset()
                collection.update(stereo_p, stereo_t)
                out_after_reset = collection.compute()
                self.assertEqual(collection["two_f_mono"].total.item(), 6)
                self.assertEqual(collection["two_f_stereo"].total.item(), 3)
                torch.testing.assert_close(
                    out_after_reset["two_f_mono"], two_f_model(stereo_p, stereo_t).mean(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    out_after_reset["two_f_stereo"],
                    two_f_model(stereo_p, stereo_t, channel_dim=-2).mean(),
                    rtol=0,
                    atol=0,
                )

        # Deepcopy, clone, and pickle preserve configuration-scoped defaults.
        for transform_name, transform in (
            ("deepcopy", copy.deepcopy),
            ("clone", lambda m: m.clone()),
            ("pickle", lambda m: pickle.loads(pickle.dumps(m))),
        ):
            with self.subTest(transform=transform_name):
                col_copy = MetricCollection(
                    {
                        "two_f_mono": transform(twof.TwoFModel()),
                        "two_f_stereo": transform(twof.TwoFModel(channel_dim=-2)),
                    },
                    compute_groups=True,
                )
                col_copy.update(mono_p, mono_t)
                self.assertEqual(len(col_copy.compute_groups), 2)
                col_copy.update(stereo_p, stereo_t)
                out_copy = col_copy.compute()
                self.assertEqual(col_copy["two_f_mono"].total.item(), 8)
                self.assertEqual(col_copy["two_f_stereo"].total.item(), 5)
                torch.testing.assert_close(out_copy["two_f_mono"], expected_mono, rtol=0, atol=0)
                torch.testing.assert_close(out_copy["two_f_stereo"], expected_stereo, rtol=0, atol=0)

        # Planted-mistake negative control: without scoped defaults (plain dict _defaults),
        # TorchMetrics' default compute_groups=True merges mono and stereo after [B, 1, T]
        # and silently corrupts two_f_stereo on the subsequent [B, 2, T] batch.
        class _UnscopedTwoFModel(twof.TwoFModel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._defaults = dict(self._defaults)

        broken = MetricCollection(
            {
                "two_f_mono": _UnscopedTwoFModel(),
                "two_f_stereo": _UnscopedTwoFModel(channel_dim=-2),
            },
            compute_groups=True,
        )
        broken.update(mono_p, mono_t)
        self.assertEqual(len(broken.compute_groups), 1)
        broken.update(stereo_p, stereo_t)
        broken_out = broken.compute()
        self.assertEqual(broken["two_f_stereo"].total.item(), 8)
        torch.testing.assert_close(broken_out["two_f_stereo"], expected_mono, rtol=0, atol=0)
        self.assertGreater(abs(broken_out["two_f_stereo"].item() - expected_stereo.item()), 0.1)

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
        # On the metric itself, TorchMetrics 1.9 makes half(), float() and type() return
        # without calling _apply, so those unwrapped cases only check that nothing changes.
        # bfloat16(), to() and set_dtype() do reach TwoFModel._apply, as does every cast on
        # the wrapping parent, which calls the child's _apply directly.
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
        score_even = score_batch(ref_even[None], loud_pred[None] * 32768.0).clipped[0]
        score_away = score_batch(ref_away[None], loud_pred[None] * 32768.0).clipped[0]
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
        score_round = score_batch(ref_round[None], loud_pred[None] * 32768.0).clipped[0]
        score_trunc = score_batch(ref_trunc[None], loud_pred[None] * 32768.0).clipped[0]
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
        expected_frac = score_batch(ref_base[None], frac_pred[None] * 32768.0).clipped[0]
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
        _close_group()


class _Gain(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.85, device=device))

    def forward(self, x):
        return self.gain * x


def _check_uneven_gradient(rank, preds, target):
    """DDP averages gradients across ranks, so weight each local mean by its count."""
    device = preds.device
    model = torch.nn.parallel.DistributedDataParallel(
        _Gain(device), device_ids=[rank] if device.type == "cuda" else None
    )
    gain = model.module.gain.detach().clone().requires_grad_()
    scores = two_f_model(gain * preds, target, channel_dim=-2)
    naive = (scores[:1].mean() + scores[1:].mean()) / 2
    wrong, = torch.autograd.grad(naive, gain, retain_graph=True)
    expected, = torch.autograd.grad(scores.mean(), gain)
    assert expected.abs() > 1e-7
    assert not torch.isclose(wrong, expected, rtol=1e-4, atol=1e-7)

    shard = slice(0, 1) if rank == 0 else slice(1, 3)
    metric = twof.TwoFModel(channel_dim=-2).to(device)
    mean = metric(model(preds[shard]), target[shard])
    count = len(preds[shard])
    assert metric.total.item() == count
    (mean * (dist.get_world_size() * count / len(preds))).backward()
    torch.testing.assert_close(model.module.gain.grad, expected, rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(metric.compute(), scores.detach().mean(), rtol=1e-6, atol=1e-7)


def _check_training_paths(rank, preds, target):
    """Accumulation, a rank without clips and join() keep the single-process gradient."""
    device = preds.device
    shard = range(0, 1) if rank == 0 else range(1, 3)

    def wrapped():
        return torch.nn.parallel.DistributedDataParallel(
            _Gain(device), device_ids=[rank] if device.type == "cuda" else None
        )

    def total(model, clips):
        return two_f_model(model(preds[clips]), target[clips], channel_dim=-2).sum()

    def direct(*weights):
        model = _Gain(device)
        scores = two_f_model(model(preds), target, channel_dim=-2)
        (scores * scores.new_tensor(weights)).sum().backward()
        assert model.gain.grad.abs() > 1e-7
        return model.gain.grad

    def check(model, *weights):
        torch.testing.assert_close(model.module.gain.grad, direct(*weights), rtol=1e-4, atol=1e-7)

    third = (1 / 3, 1 / 3, 1 / 3)
    model = wrapped()
    for i in shard:  # DDP averages over two ranks, hence the factor 2.
        with contextlib.nullcontext() if i == shard[-1] else model.no_sync():
            (total(model, slice(i, i + 1)) * 2 / 3).backward()
    check(model, *third)

    model = wrapped()
    (total(model, slice(0, 3)) * 2 / 3 if rank else model(preds[:0]).sum()).backward()
    check(model, *third)

    model = wrapped()
    with model.join():  # Rank 1 takes its second step alone, and DDP still divides by two.
        for i in shard:
            model.zero_grad()
            total(model, slice(i, i + 1)).backward()
            check(model, *((0, 0, 0.5) if i == 2 else (0.5, 0.5, 0)))

    # A step-synchronized mean carries only this rank's share of the gradient, and DDP then averages.
    # Multiplying by the world size restores the full-batch gradient.
    for own, weights in ((slice(shard[0], shard[-1] + 1), third), (slice(rank, rank + 1), (0.5, 0.5, 0))):
        model = wrapped()
        metric = twof.TwoFModel(channel_dim=-2, dist_sync_on_step=True).to(device)
        (metric(model(preds[own]), target[own]) * dist.get_world_size()).backward()
        check(model, *weights)


def _check_rank_overflow(rank, device):
    limit = torch.iinfo(torch.int64).max
    metric = twof.TwoFModel().to(device)
    for count, value, field in (
        (limit if rank == 0 else 1, 1.0, "total"),
        (1, 1e308, "sum_score"),
    ):
        metric.reset()
        # The per-example bound rejects this merge. Lift it to reach the sync overflow guard.
        with patch("torch2fmodel.metric._MAX_SUM_PER_EXAMPLE", float("inf")):
            metric.merge_state({
                "total": torch.tensor(count, dtype=torch.int64),
                "sum_score": torch.tensor(value, dtype=torch.float64),
            })
        for action in (metric.sync, metric.compute):
            with unittest.TestCase().assertRaisesRegex(OverflowError, field):
                action()
            assert not metric._is_synced and metric._cache is None
            assert metric._computed is None
            assert metric.total.device == metric.sum_score.device == device
            assert metric.total.item() == count and metric.sum_score.item() == value

    # Same group and metric recover at the exact int64 limit.
    metric.reset()
    metric.total.fill_(limit - 1 if rank == 0 else 1)
    metric.sum_score.fill_(1)
    metric.sync()
    assert metric.total.item() == limit and metric.sum_score.item() == 2
    metric.unsync()
    assert metric.total.item() == (limit - 1 if rank == 0 else 1)


def _run_dist_uneven_cache_worker(rank: int, store_path: str, backend: str = "gloo") -> None:
    torch.set_num_threads(1)
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    init_kwargs: dict[str, object] = {
        "backend": backend,
        "init_method": f"file://{store_path}",
        "rank": rank,
        "world_size": 2,
        "timeout": datetime.timedelta(seconds=15),
    }
    if backend == "nccl":
        init_kwargs["device_id"] = device
    dist.init_process_group(**init_kwargs)
    try:
        (p1, t1), (p2, t2) = _joint_stereo_batches()
        p1, t1 = p1.to(device), t1.to(device)
        p2, t2 = p2.to(device), t2.to(device)
        s2 = two_f_model(p2, t2, channel_dim=-2)
        perfect = two_f_model(t2[:1], t2[:1], channel_dim=-2)

        expected_1 = s2[1:].mean()
        expected_2 = torch.cat((s2[1:], perfect)).mean()
        expected_3 = torch.cat((s2[1:], perfect, s2[2:])).mean()
        assert abs(expected_2.item() - expected_1.item()) > 0.5, (expected_1.item(), expected_2.item())
        assert abs(expected_3.item() - expected_2.item()) > 0.5, (expected_2.item(), expected_3.item())

        metric = twof.TwoFModel(channel_dim=-2).to(device)

        # Round 1: both ranks update -> both compute() (must not cache stale _computed in distributed mode).
        if rank == 0:
            metric.update(p2[1:2], t2[1:2])
        else:
            metric.update(p2[2:], t2[2:])
        val_1 = metric.compute()
        assert metric._computed is None
        torch.testing.assert_close(val_1, expected_1, rtol=0, atol=1e-12)

        # Round 2 (no reset): ONLY rank 1 updates -> both compute() must enter sync and agree.
        if rank == 1:
            metric.update(t2[:1], t2[:1])
        val_2 = metric.compute()
        assert metric._computed is None
        torch.testing.assert_close(val_2, expected_2, rtol=0, atol=1e-12)

        # Round 3 (no reset): ONLY rank 0 updates -> both compute() must enter sync and agree.
        if rank == 0:
            metric.update(p2[2:], t2[2:])
        val_3 = metric.compute()
        assert metric._computed is None
        torch.testing.assert_close(val_3, expected_3, rtol=0, atol=1e-12)

        # Round 4 (no reset): neither rank updates -> consecutive compute() still syncs cleanly.
        val_4 = metric.compute()
        torch.testing.assert_close(val_4, expected_3, rtol=0, atol=0)

        # Local non-syncing metric inside a distributed process group still preserves caching.
        local_only = twof.TwoFModel(channel_dim=-2, sync_on_compute=False).to(device)
        local_only.update(p1[:1], t1[:1])
        cached_local = local_only.compute()
        assert local_only._computed is cached_local
        assert local_only.compute() is cached_local

        # A cached local mean must not answer for the synced totals, or the reverse.
        # Repeated calls keep the global mean until the caller unsyncs.
        manual = twof.TwoFModel(channel_dim=-2, sync_on_compute=False).to(device)
        manual.update(p2[rank + 1:rank + 2], t2[rank + 1:rank + 2])
        assert abs(expected_1.item() - s2[rank + 1].item()) > 0.01
        for _ in range(2):
            torch.testing.assert_close(manual.compute(), s2[rank + 1], rtol=0, atol=1e-12)
            manual.sync()
            for _ in range(2):
                torch.testing.assert_close(manual.compute(), expected_1, rtol=0, atol=1e-12)
            manual.unsync()
            assert manual.total.item() == 1
            with manual.sync_context():
                for _ in range(2):
                    torch.testing.assert_close(manual.compute(), expected_1, rtol=0, atol=1e-12)

        # Step synchronization returns the global batch mean on both ranks.
        stepped = twof.TwoFModel(channel_dim=-2, dist_sync_on_step=True).to(device)
        own = slice(0, 1) if rank == 0 else slice(1, 3)
        assert abs(s2[own].mean().item() - s2.mean().item()) > 0.5
        torch.testing.assert_close(stepped(p2[own], t2[own]), s2.mean(), rtol=0, atol=1e-12)
        torch.testing.assert_close(stepped.compute(), s2.mean(), rtol=0, atol=1e-12)

        _check_uneven_gradient(rank, p2, t2)
        _check_training_paths(rank, p2, t2)
        _check_rank_overflow(rank, device)

        dist.barrier()
    finally:
        _close_group()


def _run_dist_out_of_step_worker(rank: int, store_path: str) -> None:
    torch.set_num_threads(1)
    (preds, target), _ = _joint_stereo_batches()
    preds, target = preds[:1], target[:1]
    bad = preds.clone()
    bad[..., 0] = float("nan")

    def make(**kwargs):
        return twof.TwoFModel(channel_dim=-2, dist_sync_on_step=True, **kwargs)

    def assert_refused(metric, call):
        total, calls = metric.total.item(), metric.update_count
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "out of step"):
            call()
        assert (metric.total.item(), metric.update_count, metric._is_synced) == (total, calls, False)

    # A call before the process group exists is not one that the ranks must share.
    early = make()
    if rank == 0:
        early(preds, target)

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        # Matching calls, with reset() between, raise nothing.
        for matching in (early, make()):
            matching(preds, target)
            matching.compute()
            matching.reset()
            matching(preds, target)
            matching.compute()

        # forward() rejects a batch on rank 1 alone: both ranks raise at the next step.
        rejected = make()
        rejected(preds, target)
        if rank == 1:
            with unittest.TestCase().assertRaisesRegex(ValueError, "finite"):
                rejected(bad, target)
        assert_refused(rejected, lambda: rejected(preds, target))
        # The counts can agree again, but the refusal stays on both ranks.
        assert_refused(rejected, (lambda: rejected(preds, target)) if rank == 0 else rejected.compute)

        # The rejected batch is the last one: rank 1 goes straight to compute() while
        # rank 0 is still in forward(), so the counts alone agree.
        last = make()
        last(preds, target)
        if rank == 1:
            with unittest.TestCase().assertRaisesRegex(ValueError, "finite"):
                last(bad, target)
        assert_refused(last, (lambda: last(preds, target)) if rank == 0 else last.compute)

        # A refusal that only one rank holds reaches the others.
        one_sided = make()
        one_sided._out_of_step = rank == 1
        assert_refused(one_sided, one_sided.compute)

        # Calls made while the metric reports no process group are not counted.
        enabled = [False]
        quiet = make(distributed_available_fn=lambda: enabled[0])
        if rank == 0:
            quiet(preds, target)
        enabled[0] = True
        quiet(preds, target)

        # Known miss: rank 1 skips a batch without calling forward(), so one step
        # pairs wrongly before the counts differ.
        skipped = make()
        skipped(preds, target)
        skipped(preds, target)
        assert_refused(skipped, (lambda: skipped(preds, target)) if rank == 0 else skipped.compute)

        # Without step synchronization a rank may skip a batch.
        default = twof.TwoFModel(channel_dim=-2)
        if rank == 1:
            with unittest.TestCase().assertRaisesRegex(ValueError, "finite"):
                default(bad, target)
        default(preds, target)
        default.compute()
        assert default.total.item() == 1
        dist.barrier()
    finally:
        _close_group()


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class DistributedTwoFModel(unittest.TestCase):
    def _run_two_rank_subprocess(self, worker_flag: str, *, timeout: int) -> None:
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
            store_path = os.path.join(work, "dist_store")
            commands = [[*base_cmd, script, worker_flag, str(rank), store_path] for rank in range(2)]
            self._run_workers(commands, env, timeout)

    def _run_workers(self, commands, env, timeout):
        # Drain both workers without blocking on a full pipe from the other rank.
        with tempfile.TemporaryFile() as first, tempfile.TemporaryFile() as second:
            logs = [first, second]
            procs = []
            timed_out = False
            try:
                for cmd, log in zip(commands, logs, strict=True):
                    procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
                for proc in procs:
                    proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
            if timed_out or any(p.returncode for p in procs):
                lines = [f"timeout after {timeout}s" if timed_out else "worker failure"]
                for rank, (proc, log) in enumerate(zip(procs, logs, strict=True)):
                    log.seek(max(0, log.seek(0, os.SEEK_END) - 8192))
                    tail = log.read().decode(errors="replace")
                    lines.append(f"rank {rank} exited {proc.returncode}\n{tail}")
                self.fail("\n".join(lines))

    def test_peer_error_keeps_both_rank_diagnostics(self):
        commands = [
            [sys.executable, "-c", "raise ConnectionResetError('peer reset')"],
            [sys.executable, "-c", "print('x' * 100000, flush=True); raise ValueError('primary failure')"],
        ]
        with self.assertRaises(AssertionError) as error:
            self._run_workers(commands, os.environ.copy(), 30)
        report = str(error.exception)
        for detail in ("rank 0 exited 1", "peer reset", "rank 1 exited 1", "primary failure"):
            self.assertIn(detail, report)
        self.assertLess(len(report), 17000)

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(),
        "torch.distributed with the gloo backend is unavailable",
    )
    def test_two_rank_unequal_batches_and_ddp_isolation(self):
        self._run_two_rank_subprocess("--dist-worker", timeout=60)

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "POSIX torch.distributed with the gloo backend is unavailable",
    )
    def test_two_rank_gloo_uneven_updates_after_compute_without_reset(self):
        self._run_two_rank_subprocess("--dist-uneven-cache-worker", timeout=30)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and dist.is_available()
        and dist.is_nccl_available()
        and sys.platform != "win32",
        "requires >= 2 CUDA GPUs and POSIX NCCL",
    )
    def test_two_rank_nccl_uneven_updates_after_compute_without_reset(self):
        self._run_two_rank_subprocess("--dist-uneven-cache-nccl-worker", timeout=45)

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "POSIX torch.distributed with the gloo backend is unavailable",
    )
    def test_two_rank_gloo_refuses_forward_calls_out_of_step(self):
        self._run_two_rank_subprocess("--dist-out-of-step-worker", timeout=60)

    def test_update_while_synced_raises_instead_of_losing_the_batch(self):
        (preds, target), _ = _joint_stereo_batches()
        for on_step in (False, True):
            metric = twof.TwoFModel(
                dist_sync_on_step=on_step,
                distributed_available_fn=lambda: True,
                dist_sync_fn=lambda value, group=None: [value, value],
            )
            metric(preds, target)  # Forward updates internally and must still work.
            count, updates = metric.total.item(), metric.update_count
            metric.sync(dist_sync_fn=metric.dist_sync_fn)
            for call in (metric.update, metric):
                with self.assertRaisesRegex(torchmetrics.utilities.exceptions.TorchMetricsUserError, "unsync"):
                    call(preds, target)
            other = twof.TwoFModel()
            other.persistent(True)
            other.update(preds, target)
            # merge_state() already refuses dist_sync_on_step.
            for call in (metric.load_state_dict,) if on_step else (metric.load_state_dict, metric.merge_state):
                with self.assertRaisesRegex(torchmetrics.utilities.exceptions.TorchMetricsUserError, "unsync"):
                    call(other.state_dict())
            self.assertEqual((metric.total.item(), metric.update_count), (2 * count, updates))
            metric.unsync()
            metric.update(preds, target)
            self.assertEqual((metric.total.item(), metric.update_count), (2 * count, updates + 1))

    def test_compute_leaves_a_manual_sync_in_place(self):
        (preds, target), _ = _joint_stereo_batches()
        for cached in (False, True):
            metric = twof.TwoFModel(sync_on_compute=False)
            metric.update(preds, target)
            count = metric.total.item()
            if cached:
                metric.compute()
            metric.sync(dist_sync_fn=lambda value, group=None: [value, value], distributed_available=lambda: True)
            with self.assertRaises(TypeError):
                metric.compute("unexpected")  # A failure must not end the sync either.
            for _ in range(2):
                metric.compute()
                self.assertEqual(metric.total.item(), 2 * count)
            with self.assertRaisesRegex(torchmetrics.utilities.exceptions.TorchMetricsUserError, "unsync"):
                metric.update(preds, target)
            metric.unsync()
            self.assertEqual(metric.total.item(), count)
            self.assertTrue(metric._should_unsync)

    def test_each_setting_separates_metrics_with_equal_totals(self):
        (preds, target), _ = _joint_stereo_batches()
        for setting in ({"chunk_frames": 8}, {"sync_on_compute": False}, {"dist_sync_on_step": True}):
            with self.subTest(**setting):
                collection = torchmetrics.MetricCollection(
                    {"plain": twof.TwoFModel(), "other": twof.TwoFModel(**setting)}
                )
                collection.update(preds, target)
                self.assertEqual(len(collection.compute_groups), 2)

    def test_metrics_pickled_by_old_releases_stay_apart(self):
        (preds, target), _ = _joint_stereo_batches()
        old = {"mono": twof.TwoFModel(), "stereo": twof.TwoFModel(channel_dim=-2)}
        for metric in old.values():
            metric._defaults = dict(metric._defaults)  # Releases through 0.9.4 pickled this.
        collection = pickle.loads(pickle.dumps(torchmetrics.MetricCollection(old)))
        collection.update(preds[:, :1], target[:, :1])
        self.assertEqual(len(collection.compute_groups), 2)

    def test_interrupted_unsync_can_be_repeated(self):
        class _Interrupting(dict):
            def items(self):
                yield next(iter(super().items()))
                raise KeyboardInterrupt

        (preds, target), _ = _joint_stereo_batches()
        metric = twof.TwoFModel(sync_on_compute=False)
        metric.update(preds, target)
        local, count = metric.sum_score.item(), metric.total.item()
        metric.sync(dist_sync_fn=lambda value, group=None: [value, value], distributed_available=lambda: True)
        metric._cache = _Interrupting(metric._cache)
        with self.assertRaises(KeyboardInterrupt):
            metric.unsync()
        self.assertEqual((metric.sum_score.item(), metric.total.item()), (2 * local, 2 * count))
        metric._cache = dict(dict.items(metric._cache))
        metric.unsync()
        self.assertEqual((metric.sum_score.item(), metric.total.item()), (local, count))

    def test_interrupted_reset_keeps_the_sum_and_count_together(self):
        class _Interrupting(torch.Tensor):
            def detach(self):
                raise KeyboardInterrupt

        (preds, target), _ = _joint_stereo_batches()
        metric = twof.TwoFModel()
        metric.update(preds, target)
        expected = metric.compute().item()
        # TorchMetrics clears sum_score, then asks for the default count.
        metric._defaults["total"] = torch.tensor(0).as_subclass(_Interrupting)
        with self.assertRaises(KeyboardInterrupt):
            metric.reset()
        metric.update(preds, target)
        self.assertAlmostEqual(metric.compute().item(), expected, delta=1e-12)

    def test_rank_total_can_overflow_to_a_positive_number(self):
        limit = torch.iinfo(torch.int64).max
        metric = twof.TwoFModel(distributed_available_fn=lambda: True)
        metric.total.fill_(limit)
        metric.sum_score.fill_(1)

        def triple(value, group=None):
            return [value, value, value]

        # A check of the reduced sign alone would accept this wrapped total.
        assert torch.stack(triple(metric.total)).sum().item() == limit - 2
        with self.assertRaisesRegex(OverflowError, "total"):
            metric.sync(dist_sync_fn=triple)
        assert metric.total.item() == limit and metric.sum_score.item() == 1
        assert not metric._is_synced and metric._cache is None

    def test_distributed_compute_cache_bypass_and_negative_control(self):
        (p1, t1), (p2, t2) = _joint_stereo_batches()

        # Single-process metric preserves local _computed cache by identity.
        single = twof.TwoFModel(channel_dim=-2)
        single.update(p1[:1], t1[:1])
        first_single = single.compute()
        self.assertIs(single._computed, first_single)
        self.assertIs(single.compute(), first_single)

        # In-process 2-rank collective spy: rank 0 and rank 1 must both enter
        # dist_sync_fn on round 2 even when only rank 1 updated without reset().
        def run_sequence(cls):
            calls = [0, 0]
            metrics: list[twof.TwoFModel] = []

            def make_sync_fn(rank_idx: int):
                def _sync(tensor, group=None):
                    calls[rank_idx] += 1
                    attr = "sum_score" if tensor.dtype == torch.float64 else "total"
                    return [getattr(m, attr).detach().clone() for m in metrics]

                return _sync

            for idx in range(2):
                metrics.append(
                    cls(
                        channel_dim=-2,
                        distributed_available_fn=lambda: True,
                        dist_sync_fn=make_sync_fn(idx),
                    )
                )

            metrics[0].update(p2[1:2], t2[1:2])
            metrics[1].update(p2[2:], t2[2:])
            r1 = (metrics[0].compute(), metrics[1].compute())
            calls_after_r1 = tuple(calls)

            # Only rank 1 updates; rank 0 does not call update() or reset().
            metrics[1].update(t2[:1], t2[:1])
            r2 = (metrics[0].compute(), metrics[1].compute())
            calls_after_r2 = tuple(calls)
            return r1, r2, calls_after_r1, calls_after_r2

        r1, r2, calls_r1, calls_r2 = run_sequence(twof.TwoFModel)
        s2_tail = two_f_model(p2[1:], t2[1:], channel_dim=-2)
        expected_r1 = s2_tail.mean()
        expected_r2 = torch.cat(
            (s2_tail, two_f_model(t2[:1], t2[:1], channel_dim=-2))
        ).mean()
        self.assertEqual(calls_r1, (2, 2))
        self.assertEqual(calls_r2, (4, 4))
        torch.testing.assert_close(r1[0], expected_r1, rtol=0, atol=1e-12)
        torch.testing.assert_close(r1[1], expected_r1, rtol=0, atol=1e-12)
        torch.testing.assert_close(r2[0], expected_r2, rtol=0, atol=1e-12)
        torch.testing.assert_close(r2[1], expected_r2, rtol=0, atol=1e-12)

        # Planted-mistake negative control: pre-fix _wrap_compute allows rank 0 to
        # short-circuit on stale _computed without invoking dist_sync_fn (deadlock in Gloo/NCCL).
        class _StaleDistributedCacheMetric(twof.TwoFModel):
            def _wrap_compute(self, compute):
                return torchmetrics.Metric._wrap_compute(self, compute)

        b_r1, b_r2, b_calls_r1, b_calls_r2 = run_sequence(_StaleDistributedCacheMetric)
        self.assertEqual(b_calls_r1, (2, 2))
        # Rank 0 stayed at 2 sync calls (never synced on round 2), while rank 1 entered round 2 (4 calls).
        self.assertEqual(b_calls_r2, (2, 4))
        torch.testing.assert_close(b_r2[0], b_r1[0], rtol=0, atol=0)
        self.assertGreater(abs(b_r2[0].item() - b_r2[1].item()), 0.5)


def _fast_stub_score(
    preds: torch.Tensor, target: torch.Tensor, fs: int = 48_000, **kwargs
) -> torch.Tensor:
    with torch.no_grad():
        _ = preds.shape
    return (preds.double() - target.double()).square().mean(dim=-1)


def _metric_snapshot(metric) -> tuple:
    flags = tuple(
        getattr(metric, name)
        for name in ("_enable_grad", "_to_sync", "_should_unsync", "_is_synced", "compute_on_cpu")
    )
    return (
        metric.sum_score.clone(),
        metric.total.clone(),
        metric.update_count,
        metric._computed,
        metric._forward_cache,
        metric._cache,
        flags,
    )


def _modes() -> tuple[bool, bool]:
    return torch.is_inference_mode_enabled(), torch.is_grad_enabled()


def _run_traced(trace, call, *args):
    """Trace one call with the garbage collector paused.

    A collection runs cleanup code for discarded objects, mostly metrics from earlier
    cases of the same test. Its trace events would move every later stop, so a replay
    could end before its stop.
    A context manager would add events of its own at the end.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    sys.settrace(trace)
    try:
        return call(*args)
    finally:
        sys.settrace(None)
        if was_enabled:
            gc.enable()


def _trace_points(invoke, metric) -> list[tuple[str, str, int, str]]:
    points: list[tuple[str, str, int, str]] = []

    def record(frame, event, arg):
        if event in ("call", "line", "return"):
            filename = frame.f_code.co_filename.rsplit("/", 1)[-1]
            points.append((filename, frame.f_code.co_name, frame.f_lineno, event))
        return record

    _run_traced(record, invoke, metric)
    return points


def _interrupt_stops(points) -> list[int]:
    """Every event in metric.py and grad_mode.py, every 10th elsewhere, and the last three."""
    return [
        index
        for index, (filename, _, _, _) in enumerate(points, 1)
        if filename in ("metric.py", "grad_mode.py") or index % 10 == 0 or index > len(points) - 3
    ]


def _interrupt_raises(invoke, metric, stop: int) -> KeyboardInterrupt | None:
    """Raise KeyboardInterrupt at one trace event and return it if the caller sees it."""
    seen = 0

    def interrupt(frame, event, arg):
        nonlocal seen
        if event in ("call", "line", "return"):
            seen += 1
            if seen == stop:
                sys.settrace(None)
                raise KeyboardInterrupt
        return interrupt

    try:
        _run_traced(interrupt, invoke, metric)
    except KeyboardInterrupt as error:
        return error
    return None


def _losing_late_interrupts(call):
    """Swallow an interrupt that arrives as call returns, after its work is done."""
    def losing(self, *args, **kwargs):
        count = self.update_count
        try:
            return call(self, *args, **kwargs)
        except KeyboardInterrupt as error:
            # Python versions differ on whether a frame interrupted as it returns is listed.
            names = [name for _, _, name, _ in traceback.extract_tb(error.__traceback__)]
            if self.update_count > count and len([n for n in names if n != "interrupt"]) <= 2:
                return None
            raise
    return losing


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class ForwardAdAndInterruptHardening(unittest.TestCase):
    def _assert_snapshot_unchanged(self, metric, before: tuple) -> None:
        after = _metric_snapshot(metric)
        self.assertTrue(torch.equal(after[0], before[0]))
        self.assertTrue(torch.equal(after[1], before[1]))
        self.assertEqual(after[2], before[2])
        self.assertIs(after[3], before[3])
        self.assertIs(after[4], before[4])
        self.assertIs(after[5], before[5])
        self.assertEqual(after[6], before[6])

    def test_forward_ad_does_not_leak_tangents_into_metric_state(self):
        # https://github.com/turian/torch2fmodel/issues/370 (item 1)
        (preds_a, target_a), (preds_b, target_b) = _joint_stereo_batches()
        g = torch.Generator().manual_seed(7)
        tangent_dir = torch.randn(preds_a.shape, generator=g, dtype=preds_a.dtype)

        with forward_ad.dual_level():
            dual_ref = forward_ad.make_dual(preds_a, tangent_dir)
            expected_mean_a = two_f_model(dual_ref, target_a, channel_dim=-2).mean()
            expected_tangent = forward_ad.unpack_dual(expected_mean_a).tangent
            self.assertIsNotNone(expected_tangent)
            self.assertTrue(torch.isfinite(expected_tangent).item())
            self.assertGreater(expected_tangent.abs().item(), 0.0)
            expected_tangent = expected_tangent.detach().clone()

        scores_a = two_f_model(preds_a, target_a, channel_dim=-2)
        scores_b = two_f_model(preds_b, target_b, channel_dim=-2)
        expected_combined = (scores_a.sum() + scores_b.sum()) / (scores_a.numel() + scores_b.numel())

        for use_forward in (False, True):
            with self.subTest(use_forward=use_forward):
                metric = twof.TwoFModel(channel_dim=-2)
                call = metric if use_forward else metric.update
                with forward_ad.dual_level():
                    dual_a = forward_ad.make_dual(preds_a, tangent_dir)
                    batch_val = call(dual_a, target_a)
                    self.assertIsNone(forward_ad.unpack_dual(metric.sum_score).tangent)
                    if use_forward:
                        self.assertIsNone(forward_ad.unpack_dual(metric._forward_cache).tangent)
                        batch_tangent = forward_ad.unpack_dual(batch_val).tangent
                        self.assertIsNotNone(batch_tangent)
                        torch.testing.assert_close(batch_tangent, expected_tangent, rtol=0, atol=1e-12)
                    metric.update(preds_b, target_b)
                    mean = metric.compute()
                    self.assertIsNone(forward_ad.unpack_dual(metric.sum_score).tangent)
                    self.assertIsNone(forward_ad.unpack_dual(mean).tangent)
                    torch.testing.assert_close(mean, expected_combined, rtol=0, atol=0)

        # Merging a forward-AD dual state dict is rejected atomically (preserving state and cache),
        # while load_state_dict strips forward-mode tangents cleanly.
        receiver = twof.TwoFModel(channel_dim=-2)
        receiver.update(preds_a, target_a)
        rx_sum, rx_total, rx_computed = (
            receiver.sum_score.clone(),
            receiver.total.clone(),
            receiver.compute(),
        )
        with forward_ad.dual_level():
            dual_sum = forward_ad.make_dual(
                torch.tensor(50.0, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            )
            with self.assertRaisesRegex(RuntimeError, "forward-AD dual"):
                receiver.merge_state({"sum_score": dual_sum, "total": torch.tensor(1, dtype=torch.int64)})
            self.assertTrue(torch.equal(receiver.sum_score, rx_sum))
            self.assertTrue(torch.equal(receiver.total, rx_total))
            self.assertIs(receiver._computed, rx_computed)
            self.assertIsNone(forward_ad.unpack_dual(receiver.sum_score).tangent)
            self.assertIsNone(forward_ad.unpack_dual(receiver.compute()).tangent)

            loader = twof.TwoFModel(channel_dim=-2)
            loader.persistent(True)
            loader.load_state_dict({"sum_score": dual_sum, "total": torch.tensor(1, dtype=torch.int64)})
            self.assertIsNone(forward_ad.unpack_dual(loader.sum_score).tangent)
            self.assertIsNone(forward_ad.unpack_dual(loader.compute()).tangent)

        # Negative control: omitting state detaching leaks tangents into sum_score.
        class _LeakyMetric(twof.TwoFModel):
            def _detach_state(self) -> None:
                pass

            def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
                self._check_call_inputs(preds, target)
                scores = two_f_model(
                    preds,
                    target,
                    self.fs,
                    channel_dim=self.channel_dim,
                    chunk_frames=self.chunk_frames,
                )
                new_sum = (self.sum_score + scores.sum(dtype=self.sum_score.dtype)).to(self.sum_score)
                self.sum_score, self.total = new_sum, self.total + scores.numel()

        for use_forward in (False, True):
            with self.subTest(control_use_forward=use_forward):
                leaky = _LeakyMetric(channel_dim=-2)
                call = leaky if use_forward else leaky.update
                with forward_ad.dual_level():
                    dual_a = forward_ad.make_dual(preds_a, tangent_dir)
                    call(dual_a, target_a)
                    leaked = forward_ad.unpack_dual(leaky.sum_score).tangent
                    self.assertIsNotNone(leaked)
                    self.assertGreater(leaked.abs().item(), 0.0)

    def test_inference_mode_leaves_non_inference_state_after_update_forward_and_reset(self):
        x = torch.zeros(1, 1, 16)
        for use_forward in (False, True):
            for sync_on_step in (False, True):
                with self.subTest(use_forward=use_forward, sync_on_step=sync_on_step):
                    with torch.inference_mode():
                        metric = twof.TwoFModel(channel_dim=-2, dist_sync_on_step=sync_on_step)
                        call = metric if use_forward else metric.update
                        call(x, x)
                    self.assertFalse(torch.is_inference(metric.sum_score))
                    self.assertFalse(torch.is_inference(metric.total))
                    metric.sum_score.add_(0.0)
                    metric.total.add_(0)
                    with torch.inference_mode():
                        metric.reset()
                    self.assertFalse(torch.is_inference(metric.sum_score))
                    self.assertFalse(torch.is_inference(metric.total))
                    metric.sum_score.add_(0.0)
                    metric.total.add_(0)

    def test_interrupt_sweep_preserves_grad_mode_and_state(self):
        # https://github.com/turian/torch2fmodel/issues/370 (item 2)
        # Sweeping every trace point inside metric.py and torch's grad_mode.py
        # (plus every 10th point elsewhere) hits TorchMetrics' set_grad_enabled
        # and no_grad transitions as well as the restore path.
        # An inference-mode caller also reaches every exit from inference mode.
        # The interrupt is caught inside the caller's block, and a guard that its
        # traceback keeps alive would switch the thread back into inference mode
        # when it is released after the block.
        # https://github.com/turian/torchzimtohrli/issues/257
        preds = torch.tensor([0.2, -0.3])
        target = torch.tensor([0.0, 0.1])
        next_preds = torch.tensor([-0.4, 0.5])
        next_target = torch.tensor([0.1, -0.2])

        def _autocast_nesting() -> int:
            depth = torch.autocast_increment_nesting() - 1
            torch.autocast_decrement_nesting()
            return depth

        saved_grad = torch.is_grad_enabled()
        saved_autocast_nesting = _autocast_nesting()
        saved_cpu_autocast = torch.is_autocast_enabled("cpu")
        saved_cpu_autocast_dtype = torch.get_autocast_dtype("cpu")
        saved_autocast_cache = torch.is_autocast_cache_enabled()

        def _restore_autocast() -> None:
            while _autocast_nesting() > saved_autocast_nesting:
                torch.autocast_decrement_nesting()
            while _autocast_nesting() < saved_autocast_nesting:
                torch.autocast_increment_nesting()
            torch.set_autocast_enabled("cpu", saved_cpu_autocast)
            torch.set_autocast_dtype("cpu", saved_cpu_autocast_dtype)
            torch.set_autocast_cache_enabled(saved_autocast_cache)

        with patch.object(metric_module, "two_f_model", _fast_stub_score):
            try:
                for mode in ("forward", "update", "forward_sync", "merge_state", "reset", "construct"):
                    sync = mode == "forward_sync"

                    def make_metric(cls=twof.TwoFModel, sync=sync):
                        metric = cls(
                            dist_sync_on_step=sync,
                            distributed_available_fn=(lambda: True) if sync else None,
                            dist_sync_fn=(lambda value, group=None: [value]) if sync else None,
                        )
                        metric.update(preds, target)
                        metric.compute()
                        return metric

                    donor = make_metric()
                    if mode in ("forward", "forward_sync"):
                        invoke = lambda m: m(next_preds, next_target)  # noqa: E731
                        expected_delta = (float(_fast_stub_score(next_preds, next_target).item()), 1, 1)
                    elif mode == "update":
                        invoke = lambda m: m.update(next_preds, next_target)  # noqa: E731
                        expected_delta = (float(_fast_stub_score(next_preds, next_target).item()), 1, 1)
                    elif mode == "merge_state":
                        invoke = lambda m, d=donor: m.merge_state(d)  # noqa: E731
                        expected_delta = (float(donor.sum_score.item()), int(donor.total.item()), 0)
                    elif mode == "reset":
                        invoke = lambda m: m.reset()  # noqa: E731
                        expected_delta = (
                            -float(donor.sum_score.item()), -int(donor.total.item()), -donor.update_count
                        )
                    else:
                        invoke = lambda m: twof.TwoFModel()  # noqa: E731
                        expected_delta = None  # The existing metric is not touched.

                    for caller in ("grad", "no_grad", "inference"):
                        grad_enabled = caller != "no_grad"  # The mode around the caller's block.
                        context = torch.inference_mode if caller == "inference" else contextlib.nullcontext
                        with self.subTest(mode=mode, caller=caller):
                            _restore_autocast()
                            torch.set_grad_enabled(grad_enabled)
                            with context():
                                entry = _modes()
                                invoke(make_metric())
                                points = _trace_points(invoke, make_metric())
                            selected = _interrupt_stops(points)
                            self.assertTrue(selected)
                            for stop in selected:
                                torch.set_grad_enabled(grad_enabled)
                                metric = make_metric()
                                before = _metric_snapshot(metric)
                                with context():
                                    kept = _interrupt_raises(invoke, metric, stop)
                                    inside = _modes()
                                # An interrupt while entering or leaving torch.amp.autocast, in
                                # metric.py or in PyTorch, can leave its thread-local nesting
                                # counter elevated. Later calls would then make fewer events
                                # and could end before their last stop.
                                _restore_autocast()
                                where = f"{mode}@{stop} ({points[stop - 1]})"
                                self.assertIsNotNone(kept, f"{where} swallowed KeyboardInterrupt")
                                self.assertEqual(inside, entry, f"{where} changed modes in the block")
                                self.assertEqual(_modes(), (False, grad_enabled), f"{where} left modes")
                                kept = None  # The traceback can hold the last reference to a guard.
                                gc.collect(0)
                                self.assertEqual(
                                    _modes(), (False, grad_enabled), f"{where} changed modes on release"
                                )
                                self.assertFalse(metric.sum_score.is_inference(), where)
                                self.assertFalse(metric.total.is_inference(), where)
                                if metric.total.item() == before[1].item():
                                    self._assert_snapshot_unchanged(metric, before)
                                else:
                                    delta_sum, delta_total, delta_updates = expected_delta
                                    self.assertEqual(metric.total.item(), before[1].item() + delta_total)
                                    self.assertEqual(metric.update_count, before[2] + delta_updates)
                                    torch.testing.assert_close(
                                        metric.sum_score, before[0] + delta_sum, rtol=1e-12, atol=1e-12
                                    )
                                    self.assertFalse(metric._enable_grad)
                                    self.assertFalse(metric._is_synced)
                                    if isinstance(metric._forward_cache, torch.Tensor):
                                        self.assertFalse(metric._forward_cache.requires_grad)

                # Negative control: omitting grad restoration in _RestoreOnError
                # leaves global grad mode flipped on interrupts in TorchMetrics'
                # own grad blocks for both forward and update.
                class _NoGradRestore(metric_module._RestoreOnError):
                    def __exit__(self, exc_type, exc_val, exc_tb):
                        if exc_type is not None:
                            self._metric.__dict__.update(self._previous)

                class _NoGradRestoreMetric(twof.TwoFModel):
                    def _restore_on_error(self):
                        return _NoGradRestore(self)

                def _plain_stub(preds, target, fs=48_000, **kwargs):
                    return (preds.double() - target.double()).square().mean(dim=-1)

                with patch.object(metric_module, "two_f_model", _plain_stub):
                    for mode, invoke in (
                        ("forward", lambda m: m(next_preds, next_target)),
                        ("update", lambda m: m.update(next_preds, next_target)),
                    ):
                        with self.subTest(control_mode=mode):
                            torch.set_grad_enabled(True)
                            probe = _NoGradRestoreMetric()
                            probe.update(preds, target)
                            probe.compute()
                            points = _trace_points(invoke, probe)
                            grad_stops = [
                                index
                                for index, (filename, _, _, _) in enumerate(points, 1)
                                if filename == "grad_mode.py"
                            ]
                            self.assertTrue(grad_stops)
                            flipped = 0
                            for stop in grad_stops:
                                torch.set_grad_enabled(True)
                                metric = _NoGradRestoreMetric()
                                metric.update(preds, target)
                                metric.compute()
                                _interrupt_raises(invoke, metric, stop)
                                if not torch.is_grad_enabled():
                                    flipped += 1
                            self.assertGreater(flipped, 0, f"Control did not observe grad flip in {mode}")
            finally:
                sys.settrace(None)
                torch.set_grad_enabled(saved_grad)
                _restore_autocast()

    def test_interrupt_sweep_notices_an_interrupt_lost_at_the_very_end(self):
        # Negative control for the sweep above, whatever the number of events.
        class LosesForward(twof.TwoFModel):
            __call__ = _losing_late_interrupts(twof.TwoFModel.__call__)

        class LosesUpdate(twof.TwoFModel):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                update = self.update
                self.update = _losing_late_interrupts(lambda _, *args: update(*args)).__get__(self)

        preds, target = torch.tensor([0.2, -0.3]), torch.tensor([0.0, 0.1])
        sync = {"dist_sync_on_step": True, "distributed_available_fn": lambda: True,
                "dist_sync_fn": lambda value, group=None: [value]}
        with patch.object(metric_module, "two_f_model", _fast_stub_score):
            for mode, broken, kwargs, invoke in (
                ("forward", LosesForward, {}, lambda m: m(preds, target)),
                ("forward_sync", LosesForward, sync, lambda m: m(preds, target)),
                ("update", LosesUpdate, {}, lambda m: m.update(preds, target)),
            ):
                for cls in (broken, twof.TwoFModel):
                    with self.subTest(mode=mode, cls=cls.__name__):
                        invoke(cls(**kwargs))
                        points = _trace_points(invoke, cls(**kwargs))
                        late = [stop for stop in _interrupt_stops(points) if stop > len(points) - 3]
                        self.assertEqual(len(late), 3)
                        raised = [_interrupt_raises(invoke, cls(**kwargs), stop) for stop in late]
                        self.assertEqual(all(raised), cls is not broken, raised)

    def test_tracing_pauses_the_garbage_collector(self):
        def interrupted(_):
            enabled.append(gc.isenabled())
            raise KeyboardInterrupt

        enabled = []
        self.assertTrue(gc.isenabled())
        _trace_points(lambda _: enabled.append(gc.isenabled()), None)
        self.assertEqual(enabled, [False])
        self.assertTrue(gc.isenabled())
        self.assertIsNotNone(_interrupt_raises(interrupted, None, 0))
        self.assertEqual(enabled, [False, False])
        self.assertTrue(gc.isenabled())

    def test_generator_exit_and_abandoned_restore_context(self):
        preds = torch.tensor([0.2, -0.3])
        target = torch.tensor([0.0, 0.1])
        saved_grad = torch.is_grad_enabled()
        try:
            for use_forward in (False, True):
                for grad_enabled in (True, False):
                    with self.subTest(use_forward=use_forward, grad_enabled=grad_enabled):
                        with patch.object(metric_module, "two_f_model", _fast_stub_score):
                            metric = twof.TwoFModel()
                            metric.update(preds, target)
                            metric.compute()
                            before = _metric_snapshot(metric)

                        def raise_gen_exit(*args, **kwargs):
                            raise GeneratorExit

                        torch.set_grad_enabled(grad_enabled)
                        with patch.object(metric_module, "two_f_model", raise_gen_exit):
                            with self.assertRaises(GeneratorExit):
                                (metric if use_forward else metric.update)(preds, target)
                        self.assertEqual(torch.is_grad_enabled(), grad_enabled)
                        self._assert_snapshot_unchanged(metric, before)

            # An entered restore context that is abandoned without __exit__
            # must not overwrite newer state when garbage collected.
            with patch.object(metric_module, "two_f_model", _fast_stub_score):
                metric = twof.TwoFModel()
                context = metric._restore_on_error()
                context.__enter__()
                metric.update(preds, target)
                context = None
                gc.collect()
                self.assertEqual(metric.total.item(), 1)
                self.assertEqual(metric.update_count, 1)
        finally:
            torch.set_grad_enabled(saved_grad)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--dist-worker":
        _run_dist_worker(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "--dist-uneven-cache-worker":
        _run_dist_uneven_cache_worker(int(sys.argv[2]), sys.argv[3], backend="gloo")
    elif len(sys.argv) == 4 and sys.argv[1] == "--dist-uneven-cache-nccl-worker":
        _run_dist_uneven_cache_worker(int(sys.argv[2]), sys.argv[3], backend="nccl")
    elif len(sys.argv) == 4 and sys.argv[1] == "--dist-out-of-step-worker":
        _run_dist_out_of_step_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

"""Mixed-precision casts, reset/rounding fixtures and two-rank distributed checks for TwoFModel."""
import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch2fmodel as twof
from torch2fmodel.functional import two_f_model

SAMPLES = 4096


def _stereo_wave(length: int, periods: tuple[int, int], amplitudes: tuple[int, int],
                 disturb_left: tuple[int, int], disturb_right: tuple[int, int],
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


class _StockMetric(twof.TwoFModel):
    """Negative control: stock nn.Module._apply narrows _total and casts _count."""

    _apply = torch.nn.Module._apply


class DtypeAndDeviceHardening(unittest.TestCase):
    def test_large_sum_after_dtype_type_and_combined_moves(self):
        (_, _), (preds_b, target_b) = _joint_stereo_batches()
        preds, target = preds_b[0], target_b[0]
        base = two_f_model(preds, target, channel_dim=-2)
        self.assertGreater(base.item(), 0)
        self.assertLess(base.item(), 100)

        # Negative control: stock nn.Module._apply overflows _total in float16
        # and casts the integer _count buffer to float16 under .type(torch.float16).
        control = _StockMetric(channel_dim=-2)
        control.update(preds, target)
        control.update(torch.zeros(700, 1, 1), torch.zeros(700, 1, 1))
        control.type(torch.float16)
        self.assertEqual(control._total.dtype, torch.float16)
        self.assertEqual(control._count.dtype, torch.float16)
        self.assertTrue(torch.isinf(control._total).item())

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
            for name, op in transforms:
                with self.subTest(parent=wrap, transform=name):
                    op(holder)
                    self.assertEqual(metric._total.dtype, torch.float64)
                    self.assertEqual(metric._count.dtype, torch.int64)
                    self.assertEqual(metric._total.device, torch.device("cpu"))
                    self.assertEqual(metric._count.device, torch.device("cpu"))
                    self.assertEqual(torch.is_inference(metric._total),
                                     torch.is_inference(metric._count))
                    self.assertEqual(metric._count.item(), expected_count)
                    torch.testing.assert_close(metric.compute(),
                                               expected_total / expected_count,
                                               rtol=0, atol=0)
                    # Accumulate another active example after each conversion.
                    metric.update(preds, target)
                    expected_total = expected_total + base.double()
                    expected_count += 1
                    self.assertEqual(metric._total.dtype, torch.float64)
                    self.assertEqual(metric._count.dtype, torch.int64)
                    self.assertEqual(metric._count.item(), expected_count)
                    torch.testing.assert_close(metric.compute(),
                                               expected_total / expected_count,
                                               rtol=0, atol=0)

    def test_combined_device_and_dtype_move_to_meta_and_inference_copy(self):
        for wrap in (False, True):
            metric = twof.TwoFModel(channel_dim=-2)
            holder = torch.nn.ModuleList([metric]) if wrap else metric
            holder.to(device="meta", dtype=torch.float16)
            self.assertEqual(metric._total.device, torch.device("meta"))
            self.assertEqual(metric._count.device, torch.device("meta"))
            self.assertEqual(metric._total.dtype, torch.float64)
            self.assertEqual(metric._count.dtype, torch.int64)
            holder.type(torch.float32)
            self.assertEqual(metric._total.device, torch.device("meta"))
            self.assertEqual(metric._count.device, torch.device("meta"))
            self.assertEqual(metric._total.dtype, torch.float64)
            self.assertEqual(metric._count.dtype, torch.int64)

        # Inference buffers moved with a combined same-device copy + float cast
        # must keep _total and _count aligned in inference status.
        x = torch.zeros(1, 1, 16)
        with torch.inference_mode():
            m1 = twof.TwoFModel(channel_dim=-2)
            m1.update(x, x)
        m1.to(device="cpu:0", dtype=torch.float16)
        self.assertFalse(torch.is_inference(m1._total))
        self.assertFalse(torch.is_inference(m1._count))
        self.assertEqual(m1._total.dtype, torch.float64)
        self.assertEqual(m1._count.dtype, torch.int64)
        m1.update(x, x)
        self.assertEqual(m1._count.item(), 2)
        self.assertEqual(m1.compute().item(), 100.0)

        m2 = twof.TwoFModel(channel_dim=-2)
        m2.update(x, x)
        with torch.inference_mode():
            m2.to(device="cpu:0", dtype=torch.float16)
            self.assertTrue(torch.is_inference(m2._total))
            self.assertTrue(torch.is_inference(m2._count))
            self.assertEqual(m2._total.dtype, torch.float64)
            self.assertEqual(m2._count.dtype, torch.int64)
            m2.update(x, x)
            self.assertEqual(m2._count.item(), 2)
        with self.assertRaises(RuntimeError):
            m2.update(x, x)

    def test_sync_outside_distributed_and_atomic_on_collective_error(self):
        self.assertFalse(dist.is_available() and dist.is_initialized())
        (_, _), (preds_b, target_b) = _joint_stereo_batches()
        metric = twof.TwoFModel(channel_dim=-2)
        metric.update(preds_b[:1], target_b[:1])
        before = metric._total.clone(), metric._count.clone()
        metric.sync()
        self.assertTrue(torch.equal(metric._total, before[0]))
        self.assertTrue(torch.equal(metric._count, before[1]))
        with self.assertRaises(RuntimeError):
            metric.sync(group=object())

        # Atomic failure control: if the second all_reduce fails, local buffers stay untouched.
        calls = 0

        def fail_second(tensor, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                tensor.mul_(2)
            else:
                raise RuntimeError("injected collective failure")

        with (
            patch.object(dist, "is_available", return_value=True),
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "all_reduce", side_effect=fail_second),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected collective failure"):
                metric.sync()
        self.assertTrue(torch.equal(metric._total, before[0]))
        self.assertTrue(torch.equal(metric._count, before[1]))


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
        self.assertEqual(metric._total.item(), 0.0)
        self.assertEqual(metric._count.item(), 0)
        with self.assertRaises(RuntimeError):
            metric.compute()

        metric.update(p2, t2)
        self.assertEqual(metric._count.item(), 3)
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


class _ModelWithMetric(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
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
            assert metric._count.item() == 1
        else:
            metric.update(p2[1:], t2[1:])
            assert metric._count.item() == 2
        local_before = metric.compute().item()
        assert abs(local_before - ref_b2_mean.item()) > 0.5, (rank, local_before, ref_b2_mean.item())

        metric.sync()
        assert metric._total.dtype == torch.float64
        assert metric._count.dtype == torch.int64
        assert metric._count.item() == 3
        torch.testing.assert_close(metric.compute(), ref_b2_mean, rtol=0, atol=1e-12)

        # 2. Zero-example rank + active rank: rank 0 has 0 pairs, rank 1 has 2 pairs.
        metric.reset()
        if rank == 1:
            metric.update(p2[1:], t2[1:])
        metric.sync()
        assert metric._count.item() == 2
        torch.testing.assert_close(metric.compute(), ref_b2[1:].mean(), rtol=0, atol=1e-12)

        # 3. All-zero ranks still raise RuntimeError on compute().
        metric.reset()
        metric.sync()
        assert metric._count.item() == 0
        try:
            metric.compute()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected RuntimeError on empty synced metric")

        # 4. Reset followed by a different active nonidentity batch with reversed unequal sizes.
        # Rank 0 scores 2 pairs from batch 1; rank 1 scores 1 pair from batch 2.
        mixed_ref = torch.cat((two_f_model(p1, t1, channel_dim=-2), ref_b2[:1])).mean()
        if rank == 0:
            metric.update(p1, t1)
        else:
            metric.update(p2[:1], t2[:1])
        metric.sync()
        assert metric._count.item() == 3
        torch.testing.assert_close(metric.compute(), mixed_ref, rtol=0, atol=1e-12)
        assert abs(metric.compute().item() - ref_b2_mean.item()) > 0.5

        # 5. Inference-mode buffers: sync() rejects writes outside inference_mode, succeeds inside.
        with torch.inference_mode():
            inf_metric = twof.TwoFModel(channel_dim=-2)
            if rank == 0:
                inf_metric.update(p2[:1], t2[:1])
            else:
                inf_metric.update(p2[1:], t2[1:])
            before_inf = inf_metric._total.clone(), inf_metric._count.clone()
        try:
            inf_metric.sync()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected RuntimeError syncing inference buffers outside inference_mode")
        assert torch.equal(inf_metric._total, before_inf[0])
        assert torch.equal(inf_metric._count, before_inf[1])
        with torch.inference_mode():
            inf_metric.sync()
            assert torch.is_inference(inf_metric._total) and torch.is_inference(inf_metric._count)
            assert inf_metric._count.item() == 3
            torch.testing.assert_close(inf_metric.compute(), ref_b2_mean, rtol=0, atol=1e-12)

        # 6a. DDP negative control: broadcast_buffers=True overwrites rank 1's metric buffers.
        dummy_in = torch.ones(2)
        ddp_broadcast = DistributedDataParallel(_ModelWithMetric(), broadcast_buffers=True)
        m_bad = ddp_broadcast.module.metric
        if rank == 0:
            m_bad.update(p2[:1], t2[:1])
        else:
            m_bad.update(p2[1:], t2[1:])
        _ = ddp_broadcast(dummy_in)
        assert m_bad._count.item() == 1, f"Expected rank 0 broadcast to overwrite count, got {m_bad._count.item()}"
        torch.testing.assert_close(m_bad.compute(), ref_b2[0], rtol=0, atol=1e-12)

        # 6b. DDP positive control: broadcast_buffers=False preserves independent per-rank state.
        ddp_nobroadcast = DistributedDataParallel(_ModelWithMetric(), broadcast_buffers=False)
        m_ok = ddp_nobroadcast.module.metric
        if rank == 0:
            m_ok.update(p2[:1], t2[:1])
        else:
            m_ok.update(p2[1:], t2[1:])
        _ = ddp_nobroadcast(dummy_in)
        assert m_ok._count.item() == (1 if rank == 0 else 2)
        m_ok.sync()
        assert m_ok._count.item() == 3
        torch.testing.assert_close(m_ok.compute(), ref_b2_mean, rtol=0, atol=1e-12)

        # 6c. Recommended pattern: keep TwoFModel outside DistributedDataParallel.
        ddp_plain = DistributedDataParallel(torch.nn.Linear(2, 2), broadcast_buffers=True)
        outside = twof.TwoFModel(channel_dim=-2)
        _ = ddp_plain(dummy_in)
        if rank == 0:
            outside.update(p2[:1], t2[:1])
        else:
            outside.update(p2[1:], t2[1:])
        outside.sync()
        assert outside._count.item() == 3
        torch.testing.assert_close(outside.compute(), ref_b2_mean, rtol=0, atol=1e-12)

        dist.barrier()
    finally:
        dist.destroy_process_group()


class DistributedTwoFModel(unittest.TestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(),
        "torch.distributed with the gloo backend is unavailable",
    )
    def test_two_rank_unequal_batches_and_ddp_buffer_broadcast(self):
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

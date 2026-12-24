"""Thread-count determinism and 1-thread parity checks for scores, gradients, and HVPs.

Regression coverage for https://github.com/turian/torch2fmodel/issues/373.

On Linux x86-64 CPUs, PyTorch's elementwise ``pow`` dispatches full SIMD vector
steps to SLEEF and each OpenMP worker's trailing remainder to scalar ``libm``,
which can differ by 1 ULP. When ``at::parallel_for`` splits a tensor larger
than ``GRAIN_SIZE`` (32,768) across threads, thread-chunk boundaries shift
which elements hit the scalar tail. Because CI runs with ``OMP_NUM_THREADS=1``
on 4-vCPU runners, these tests explicitly set ``torch.set_num_threads(8)`` and
``torch.set_num_threads(1)`` (restoring the previous setting in ``finally``).
"""

import unittest
from unittest.mock import patch

import torch

from _bitwise import same_bits
import torch2fmodel as twof
from torch2fmodel import detection, excitation, modulation

SAMPLES = 26 * 1024


def _pair(seed: int, channels: int = 2, samples: int = SAMPLES):
    return _batch_pair(seed, batch_size=1, channels=channels, samples=samples)


def _batch_pair(seed: int, batch_size: int, channels: int = 2, samples: int = SAMPLES):
    g = torch.Generator().manual_seed(seed)
    reference = (3000 * torch.randn((batch_size, channels, samples), generator=g, dtype=torch.float64)).round().short()
    test = (
        reference.double() + 1500 * torch.randn((batch_size, channels, samples), generator=g, dtype=torch.float64)
    ).clamp(-32768, 32767)
    target = reference.double() / 32768
    preds = (test / 32768).clamp(-1, 1)
    return preds, target


def _score_and_grad(preds: torch.Tensor, target: torch.Tensor, threads: int, *, chunk_frames: int = 16):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        x = preds.clone().requires_grad_()
        scores = twof.two_f_model(x, target, channel_dim=-2, chunk_frames=chunk_frames)
        grad, = torch.autograd.grad(scores.sum(), x)
        return scores.detach(), grad.detach()
    finally:
        torch.set_num_threads(previous)


def _raw_pow(base, exponent):
    if isinstance(base, torch.Tensor):
        return base.pow(exponent)
    return base ** exponent


def _raw_row_pow(base: torch.Tensor, exponent: torch.Tensor, *, unsqueeze_last: bool = False) -> torch.Tensor:
    return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)


class ThreadDeterminism(unittest.TestCase):
    def test_bit_comparison_distinguishes_signed_zero(self):
        positive = torch.tensor(0., dtype=torch.float64)
        self.assertTrue(torch.equal(positive, -positive))
        self.assertFalse(same_bits(positive, -positive))
        self.assertTrue(same_bits(positive, positive.clone()))

    def _assert_thread_invariant(
        self, preds: torch.Tensor, target: torch.Tensor, thread_counts=(1, 8), *, chunk_frames: int = 16
    ):
        ref_threads = thread_counts[0]
        ref_scores, ref_grad = _score_and_grad(preds, target, ref_threads, chunk_frames=chunk_frames)
        self.assertTrue(((ref_scores > 0) & (ref_scores < 100)).all())
        self.assertGreater(ref_grad.abs().max().item(), 0.0)
        for count in thread_counts[1:]:
            scores, grad = _score_and_grad(preds, target, count, chunk_frames=chunk_frames)
            self.assertTrue(
                same_bits(scores, ref_scores),
                f"scores differ between threads={ref_threads} and threads={count}",
            )
            self.assertTrue(
                same_bits(grad, ref_grad),
                f"gradients differ between threads={ref_threads} and threads={count} "
                f"(n_diff={(grad != ref_grad).sum().item()}, max_diff={(grad - ref_grad).abs().max().item():.3e})",
            )
        return ref_scores, ref_grad

    def test_issue_373_seed43_bitwise_across_1_2_3_4_and_8_threads(self):
        """Exact GradientContract seed=43 fixture matches bitwise across 1, 2, 3, 4, and 8 threads."""
        preds, target = _pair(43)
        # Check both 1-thread baseline and 8-thread baseline (mirroring 8-core hosts
        # where setUpClass runs at 8 threads before switching to 1 thread).
        _, grad_from_1 = self._assert_thread_invariant(preds, target, (1, 2, 3, 4, 8))
        _, grad_from_8 = self._assert_thread_invariant(preds, target, (8, 1))
        self.assertTrue(same_bits(grad_from_1, grad_from_8))

    def test_multiple_seeds_bitwise_between_1_and_8_threads(self):
        """All seeds that previously drifted at 8 threads match bitwise between 1 and 8 threads."""
        for seed in (43, 44, 47, 48):
            with self.subTest(seed=seed):
                preds, target = _pair(seed)
                self._assert_thread_invariant(preds, target, (1, 8))

    def test_bitwise_parity_with_raw_pow_for_contiguous_noncontiguous_and_large_batches(self):
        """_cpu_pow and end-to-end calls match 1-thread raw pow bit-for-bit above GRAIN_SIZE."""
        previous = torch.get_num_threads()
        try:
            g = torch.Generator().manual_seed(383)
            # Contiguous 5D tensor above GRAIN_SIZE (237,620 elements).
            contig = 1.0 + 1e6 * torch.rand((1, 10, 2, 109, 109), generator=g, dtype=torch.float64)
            # Non-contiguous views matching _spread's cs[..., -1, :] layout above 16,384 and 32,768.
            buf_3x32 = 1.0 + 1e6 * torch.rand((3, 32, 2, 2, 109), generator=g, dtype=torch.float64)
            noncontig_20k = buf_3x32[..., -1, :]  # (3, 32, 2, 109) = 20,928 elements
            buf_10x16 = 1.0 + 1e6 * torch.rand((10, 16, 2, 2, 109), generator=g, dtype=torch.float64)
            noncontig_34k = buf_10x16[..., -1, :]  # (10, 16, 2, 109) = 34,880 > GRAIN_SIZE
            # Non-contiguous view matching modulation._SafePow03's unbind(1) layout.
            buf_mod = 1.0 + 1e6 * torch.rand((200, 3, 2, 109), generator=g, dtype=torch.float64)
            noncontig_mod = buf_mod[:, 1]  # (200, 2, 109) = 43,600 > GRAIN_SIZE
            # Same-shape tensor-tensor and scalar-base inputs above GRAIN_SIZE.
            ratio = 0.5 + 3.0 * torch.rand((12, 16, 2, 109), generator=g, dtype=torch.float64)
            exp46 = torch.where(torch.rand((12, 16, 2, 109), generator=g) > 0.5, 4, 6)

            for label, base, exp in (
                ("contiguous 237k pow(0.4)", contig, 0.4),
                ("noncontig 20k pow(2.5)", noncontig_20k, 2.5),
                ("noncontig 34k pow(2.5)", noncontig_34k, 2.5),
                ("noncontig mod 43k pow(0.3)", noncontig_mod, 0.3),
                ("contiguous 41k ratio**exp46", ratio, exp46),
                ("contiguous 41k 0.5**ratio", 0.5, ratio),
            ):
                with self.subTest(label):
                    torch.set_num_threads(1)
                    expected = _raw_pow(base, exp)
                    actual_1 = excitation._cpu_pow(base, exp)
                    self.assertTrue(same_bits(actual_1, expected))
                    for count in (3, 8):
                        torch.set_num_threads(count)
                        actual_n = excitation._cpu_pow(base, exp)
                        self.assertTrue(same_bits(actual_n, expected), f"{label} threads={count}")

            # Broadcast row-wise pow at prime row counts (M=503 and M=41) above GRAIN_SIZE.
            bands = torch.arange(109)
            u_503 = 0.2 + 0.7 * torch.rand((503, 109), generator=g, dtype=torch.float64)
            u_41 = 0.2 + 0.7 * torch.rand((41, 109), generator=g, dtype=torch.float64)
            dpos = (bands.unsqueeze(0) - bands.unsqueeze(1)).clamp_min(0)
            torch.set_num_threads(1)
            exp_u503 = u_503.pow(109 - bands)
            exp_u41 = u_41.unsqueeze(-1).pow(dpos)
            for count in (1, 3, 7, 8):
                torch.set_num_threads(count)
                self.assertTrue(same_bits(excitation._cpu_row_pow(u_503, 109 - bands), exp_u503))
                self.assertTrue(same_bits(excitation._cpu_row_pow(u_41, dpos, unsqueeze_last=True), exp_u41))
        finally:
            torch.set_num_threads(previous)

        # End-to-end parity against 1-thread raw pow on batches whose spread view exceeds 16,384 and 32,768.
        for label, seed, batch_size, samples, chunk_frames in (
            ("B=3 1s chunk_frames=32", 52, 3, 48000, 32),
            ("B=10 0.5s chunk_frames=16", 53, 10, 24000, 16),
        ):
            with self.subTest(label):
                preds, target = _batch_pair(seed, batch_size=batch_size, samples=samples)
                with (
                    patch.object(excitation, "_cpu_pow", side_effect=_raw_pow),
                    patch.object(excitation, "_cpu_row_pow", side_effect=_raw_row_pow),
                    patch.object(detection, "_cpu_pow", side_effect=_raw_pow),
                    patch.object(modulation, "_cpu_pow", side_effect=_raw_pow),
                ):
                    raw_scores, raw_grad = _score_and_grad(preds, target, threads=1, chunk_frames=chunk_frames)
                scores_1, grad_1 = self._assert_thread_invariant(
                    preds, target, (1, 3, 8), chunk_frames=chunk_frames
                )
                self.assertTrue(same_bits(scores_1, raw_scores))
                self.assertTrue(same_bits(grad_1, raw_grad))

    def test_stage_invariance_and_1_thread_parity_above_grain_size(self):
        """Stage invariance and 1-thread parity check for _spread, _detection, and _SafePow03 above GRAIN_SIZE."""
        previous = torch.get_num_threads()
        try:
            g = torch.Generator().manual_seed(373)
            ehs_ref = 10.0 ** (8.0 * torch.rand((12, 16, 2, 109), generator=g, dtype=torch.float64))
            ehs_tst = ehs_ref * 10.0 ** (3.3 * (torch.rand((12, 16, 2, 109), generator=g, dtype=torch.float64) - 0.5))
            es_mod = 10.0 ** (8.0 * torch.rand((200, 2, 109), generator=g, dtype=torch.float64))
            constants = excitation._excitation_constants(torch.device("cpu"))
            pitch = 1.0 + 1e6 * torch.rand((1, 10, 2, 109), generator=g, dtype=torch.float64)

            def eval_stages(threads: int):
                torch.set_num_threads(threads)
                p = pitch.clone().requires_grad_()
                sp = excitation._spread(p, constants.center)
                gsp, = torch.autograd.grad(sp.sum(), p)

                dt_in = ehs_tst.clone().requires_grad_()
                d = detection._detection(ehs_ref, dt_in)
                gd, = torch.autograd.grad(d.qc.sum(), dt_in)

                m_in = es_mod.clone().requires_grad_()
                m = modulation._SafePow03.apply(m_in)
                gm, = torch.autograd.grad(m.sum(), m_in)
                return sp.detach(), gsp, d.pc.detach(), d.qc.detach(), gd, m.detach(), gm

            with (
                patch.object(excitation, "_cpu_pow", side_effect=_raw_pow),
                patch.object(excitation, "_cpu_row_pow", side_effect=_raw_row_pow),
                patch.object(detection, "_cpu_pow", side_effect=_raw_pow),
                patch.object(modulation, "_cpu_pow", side_effect=_raw_pow),
            ):
                raw_1 = eval_stages(1)

            actual_1 = eval_stages(1)
            actual_8 = eval_stages(8)
            for name, r1, a1, a8 in zip(
                ("spread", "grad_spread", "pc", "qc", "grad_det", "mod", "grad_mod"),
                raw_1,
                actual_1,
                actual_8,
                strict=True,
            ):
                with self.subTest(stage=name):
                    self.assertTrue(same_bits(a1, r1))
                    self.assertTrue(same_bits(a8, r1))
        finally:
            torch.set_num_threads(previous)

    def test_double_backward_bitwise_between_1_and_8_threads(self):
        """Second-order Hessian-vector product matches 1-thread raw pow bitwise at 1 and 8 threads."""
        preds, target = _pair(43)
        g = torch.Generator().manual_seed(374)
        direction = torch.randn(preds.shape, generator=g, dtype=torch.float64)
        previous = torch.get_num_threads()
        try:
            def eval_hvp(threads: int):
                torch.set_num_threads(threads)
                x = preds.clone().requires_grad_()
                grad, = torch.autograd.grad(twof.two_f_model(x, target, channel_dim=-2).sum(), x, create_graph=True)
                hvp, = torch.autograd.grad((grad * direction).sum(), x)
                return grad.detach(), hvp.detach()

            with (
                patch.object(excitation, "_cpu_pow", side_effect=_raw_pow),
                patch.object(excitation, "_cpu_row_pow", side_effect=_raw_row_pow),
                patch.object(detection, "_cpu_pow", side_effect=_raw_pow),
                patch.object(modulation, "_cpu_pow", side_effect=_raw_pow),
            ):
                raw_grad, raw_hvp = eval_hvp(1)

            for count in (1, 8):
                grad, hvp = eval_hvp(count)
                self.assertTrue(same_bits(grad, raw_grad))
                self.assertTrue(same_bits(hvp, raw_hvp))
        finally:
            torch.set_num_threads(previous)

    def test_cpu_pow_rejects_invalid_exponent_types_and_shapes(self):
        x = torch.ones((2, 3), dtype=torch.float64)
        with self.assertRaises(TypeError):
            excitation._cpu_pow(x, True)
        with self.assertRaises(ValueError):
            excitation._cpu_pow(x, torch.ones((3,), dtype=torch.float64))
        with self.assertRaises(TypeError):
            excitation._cpu_pow(True, x)

    def test_parallel_alignment_helpers_terminate_and_satisfy_worker_invariants(self):
        grain = excitation._ATEN_GRAIN_SIZE
        vec_step = excitation._ATEN_VEC_STEP
        for threads in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32):
            for k in range(1, threads + 3):
                for delta in (-vec_step, 0, vec_step):
                    length = k * grain + delta
                    if length <= 0:
                        continue
                    padded = excitation._aligned_parallel_len(length, threads)
                    w = min(threads, (padded + grain - 1) // grain)
                    self.assertGreaterEqual(padded, length)
                    self.assertEqual(padded % (vec_step * w), 0)
            for row_size in (109, 109 * 109):
                for rows in (1, 3, 5, 7, 11, 13, 17, 20, 32, 41, 64, 137, 503):
                    padded_rows = excitation._aligned_parallel_rows(rows, row_size, threads)
                    w = min(threads, (padded_rows * row_size + grain - 1) // grain)
                    self.assertGreaterEqual(padded_rows, rows)
                    self.assertEqual(padded_rows % w, 0)
            for rows in range(3, 257):
                groups = excitation._aligned_band_groups(rows, 109, 109, threads)
                if groups:
                    self.assertEqual(sum(groups), 109)
                    for size in groups:
                        w = min(threads, (rows * size * 109 + grain - 1) // grain)
                        self.assertEqual(rows * size % w, 0)

    def test_negative_control_catches_thread_dependent_backward_drift(self):
        """Architecture-independent control: a 1-ULP backward-only shift at 8 threads must fail."""
        preds, target = _pair(43)
        orig_cpu_pow = excitation._cpu_pow

        def thread_drifting_pow(base, exponent):
            out = orig_cpu_pow(base, exponent)
            if torch.get_num_threads() == 8 and out.requires_grad and out.ndim == 5 and out.numel() > 0:
                def _nudge_grad(grad):
                    bumped = grad.clone()
                    flat = bumped.reshape(-1)
                    idx = flat.abs().argmax().item()
                    flat[idx] = torch.nextafter(flat[idx], flat[idx] + 1.0)
                    return bumped
                out.register_hook(_nudge_grad)
            return out

        with patch.object(excitation, "_cpu_pow", side_effect=thread_drifting_pow):
            with self.assertRaisesRegex(AssertionError, "gradients differ between threads=1 and threads=8"):
                self._assert_thread_invariant(preds, target, (1, 8))

    def test_negative_control_unchunked_pow_drifts_on_simd_tail_hosts(self):
        """On hosts where SIMD and scalar pow(0.4) disagree, unchunked pow must fail our checker."""
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            probe = 1.0 + 1e6 * torch.rand(512, generator=torch.Generator().manual_seed(373), dtype=torch.float64)
            vec_pow = probe.pow(0.4)
            scalar_pow = torch.cat([probe[i:i + 1].pow(0.4) for i in range(512)])
            host_has_pow_tail_drift = not same_bits(vec_pow, scalar_pow)
        finally:
            torch.set_num_threads(previous)

        if not host_has_pow_tail_drift:
            self.skipTest("host CPU pow(0.4) exhibits no SIMD/scalar tail difference")

        with patch.object(excitation, "_cpu_pow", side_effect=_raw_pow):
            caught = False
            for seed in (43, 44, 47, 48, 49, 50, 51, 52):
                p_seed, t_seed = _pair(seed)
                try:
                    self._assert_thread_invariant(p_seed, t_seed, (1, 8))
                except AssertionError:
                    caught = True
                    break
            self.assertTrue(
                caught,
                "Expected unchunked pow negative control to fail on a host with pow SIMD/scalar tail drift",
            )


if __name__ == "__main__":
    unittest.main()

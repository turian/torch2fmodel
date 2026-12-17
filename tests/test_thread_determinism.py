"""Thread-count determinism checks for scores, gradients, and second derivatives.

Regression coverage for https://github.com/turian/torch2fmodel/issues/373.

On Linux x86-64 CPUs, PyTorch's elementwise ``pow`` dispatches full SIMD chunks
to SLEEF and each OpenMP thread's trailing remainder to scalar ``libm``, which
can differ by 1 ULP. When ``at::parallel_for`` splits a tensor larger than
``GRAIN_SIZE`` (32,768) across 8 threads, thread-chunk boundaries shift which
elements hit the scalar tail. Because CI runs with ``OMP_NUM_THREADS=1`` on
4-vCPU runners, these tests explicitly set ``torch.set_num_threads(8)`` and
``torch.set_num_threads(1)`` (restoring the previous setting in ``finally``).
"""

import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import detection, excitation, modulation

SAMPLES = 26 * 1024


def _pair(seed: int, channels: int = 2, samples: int = SAMPLES):
    g = torch.Generator().manual_seed(seed)
    reference = (3000 * torch.randn((channels, samples), generator=g, dtype=torch.float64)).round().short()
    test = (reference.double() + 1500 * torch.randn((channels, samples), generator=g, dtype=torch.float64)).clamp(
        -32768, 32767
    )
    target = reference.double()[None] / 32768
    preds = (test[None] / 32768).clamp(-1, 1)
    return preds, target


def _score_and_grad(preds: torch.Tensor, target: torch.Tensor, threads: int):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        x = preds.clone().requires_grad_()
        scores = twof.two_f_model(x, target, channel_dim=-2)
        grad, = torch.autograd.grad(scores.sum(), x)
        return scores.detach(), grad.detach()
    finally:
        torch.set_num_threads(previous)


def _raw_pow(base, exponent):
    if isinstance(base, torch.Tensor):
        return base.pow(exponent)
    return base ** exponent


class ThreadDeterminism(unittest.TestCase):
    def _assert_thread_invariant(self, preds: torch.Tensor, target: torch.Tensor, thread_counts=(1, 8)):
        ref_threads = thread_counts[0]
        ref_scores, ref_grad = _score_and_grad(preds, target, ref_threads)
        self.assertTrue(((ref_scores > 0) & (ref_scores < 100)).all())
        self.assertGreater(ref_grad.abs().max().item(), 0.0)
        for count in thread_counts[1:]:
            scores, grad = _score_and_grad(preds, target, count)
            self.assertTrue(
                torch.equal(scores, ref_scores),
                f"scores differ between threads={ref_threads} and threads={count}",
            )
            self.assertTrue(
                torch.equal(grad, ref_grad),
                f"gradients differ between threads={ref_threads} and threads={count} "
                f"(n_diff={(grad != ref_grad).sum().item()}, max_diff={(grad - ref_grad).abs().max().item():.3e})",
            )
        return ref_scores, ref_grad

    def test_issue_373_seed43_bitwise_across_1_2_4_and_8_threads(self):
        """Exact GradientContract seed=43 fixture matches bitwise across 1, 2, 4, and 8 threads."""
        preds, target = _pair(43)
        # Check both 1-thread baseline and 8-thread baseline (mirroring 8-core hosts
        # where setUpClass runs at 8 threads before switching to 1 thread).
        _, grad_from_1 = self._assert_thread_invariant(preds, target, (1, 2, 4, 8))
        _, grad_from_8 = self._assert_thread_invariant(preds, target, (8, 1))
        self.assertTrue(torch.equal(grad_from_1, grad_from_8))

    def test_multiple_seeds_bitwise_between_1_and_8_threads(self):
        """All seeds that previously drifted at 8 threads match bitwise between 1 and 8 threads."""
        for seed in (43, 44, 47, 48):
            with self.subTest(seed=seed):
                preds, target = _pair(seed)
                self._assert_thread_invariant(preds, target, (1, 8))

    def test_stage_cpu_pow_above_grain_size_bitwise_between_1_and_8_threads(self):
        """Excitation, detection, and modulation stages stay bitwise invariant above GRAIN_SIZE."""
        previous = torch.get_num_threads()
        try:
            g = torch.Generator().manual_seed(373)
            # Detection input with 12 * 16 * 2 * 109 = 41,856 > 32,768 elements.
            ehs_ref = 10.0 ** (8.0 * torch.rand((12, 16, 2, 109), generator=g, dtype=torch.float64))
            ehs_tst = ehs_ref * 10.0 ** (3.3 * (torch.rand((12, 16, 2, 109), generator=g, dtype=torch.float64) - 0.5))
            # Modulation input with 200 * 2 * 109 = 43,600 > 32,768 elements.
            es_mod = 10.0 ** (8.0 * torch.rand((200, 2, 109), generator=g, dtype=torch.float64))
            # Excitation spreading input with 10 * 2 * 109 * 109 = 237,620 > 32,768 elements.
            constants = excitation._excitation_constants(torch.device("cpu"))
            pitch = 1.0 + 1e6 * torch.rand((1, 10, 2, 109), generator=g, dtype=torch.float64)

            torch.set_num_threads(1)
            p1 = pitch.clone().requires_grad_()
            sp1 = excitation._spread(p1, constants.center)
            gsp1, = torch.autograd.grad(sp1.sum(), p1)

            dt1_in = ehs_tst.clone().requires_grad_()
            d1 = detection._detection(ehs_ref, dt1_in)
            gd1, = torch.autograd.grad(d1.qc.sum(), dt1_in)

            m1_in = es_mod.clone().requires_grad_()
            m1 = modulation._SafePow03.apply(m1_in)
            gm1, = torch.autograd.grad(m1.sum(), m1_in)

            torch.set_num_threads(8)
            p8 = pitch.clone().requires_grad_()
            sp8 = excitation._spread(p8, constants.center)
            gsp8, = torch.autograd.grad(sp8.sum(), p8)

            dt8_in = ehs_tst.clone().requires_grad_()
            d8 = detection._detection(ehs_ref, dt8_in)
            gd8, = torch.autograd.grad(d8.qc.sum(), dt8_in)

            m8_in = es_mod.clone().requires_grad_()
            m8 = modulation._SafePow03.apply(m8_in)
            gm8, = torch.autograd.grad(m8.sum(), m8_in)

            self.assertTrue(torch.equal(sp1.detach(), sp8.detach()))
            self.assertTrue(torch.equal(gsp1, gsp8))
            self.assertTrue(torch.equal(d1.pc.detach(), d8.pc.detach()))
            self.assertTrue(torch.equal(d1.qc.detach(), d8.qc.detach()))
            self.assertTrue(torch.equal(gd1, gd8))
            self.assertTrue(torch.equal(m1.detach(), m8.detach()))
            self.assertTrue(torch.equal(gm1, gm8))
        finally:
            torch.set_num_threads(previous)

    def test_double_backward_bitwise_between_1_and_8_threads(self):
        """Second-order Hessian-vector product matches bitwise between 1 and 8 threads."""
        preds, target = _pair(43)
        g = torch.Generator().manual_seed(374)
        direction = torch.randn(preds.shape, generator=g, dtype=torch.float64)
        previous = torch.get_num_threads()
        try:
            outputs = {}
            for count in (1, 8):
                torch.set_num_threads(count)
                x = preds.clone().requires_grad_()
                grad, = torch.autograd.grad(twof.two_f_model(x, target, channel_dim=-2).sum(), x, create_graph=True)
                hvp, = torch.autograd.grad((grad * direction).sum(), x)
                outputs[count] = (grad.detach(), hvp.detach())
            self.assertTrue(torch.equal(outputs[1][0], outputs[8][0]))
            self.assertTrue(torch.equal(outputs[1][1], outputs[8][1]))
        finally:
            torch.set_num_threads(previous)

    def test_negative_control_catches_thread_dependent_backward_drift(self):
        """Fail-closed controls prove our assertion catches 1-ULP thread-dependent drift."""
        preds, target = _pair(43)

        # Control 1 (architecture-independent): injecting a 1-ULP backward shift
        # in _cpu_pow only at 8 threads keeps forward scores identical while
        # drifting gradients, and must fail _assert_thread_invariant.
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

        # Control 2 (real unchunked pow on hosts whose SIMD/scalar pow differs):
        # directly compare vectorized pow(0.4) against len-1 scalar pow(0.4);
        # when the host CPU exhibits SLEEF-vs-libm pow tail drift (e.g., Linux
        # x86-64 AVX2/AVX-512), reverting _cpu_pow to raw pow must cause our
        # checker to fail on one of the regression seeds (starting with seed 43).
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            probe = 1.0 + 1e6 * torch.rand(512, generator=torch.Generator().manual_seed(373), dtype=torch.float64)
            vec_pow = probe.pow(0.4)
            scalar_pow = torch.cat([probe[i:i + 1].pow(0.4) for i in range(512)])
            host_has_pow_tail_drift = not torch.equal(vec_pow, scalar_pow)
        finally:
            torch.set_num_threads(previous)

        if host_has_pow_tail_drift:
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

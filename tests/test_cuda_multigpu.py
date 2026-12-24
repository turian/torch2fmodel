"""Non-current CUDA device safety and multi-GPU parity tests for torch2fmodel.

Regression coverage for https://github.com/turian/torch2fmodel/issues/435.

Fast CPU unit tests (device-guard contract, CPU ldexp parity, and source scan
for unguarded ldexp in torch2fmodel) run in PR CI. Real multi-GPU tests skip
when fewer than two CUDA devices are available.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import Tensor

import torch2fmodel as twof
from torch2fmodel import batch, excitation, modulation, power, reducers, temporal

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
MULTI_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2
RATE = 48_000


def _raw_bits(tensor: Tensor) -> Tensor:
    flat = tensor.detach().cpu().contiguous().reshape(-1)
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


def _assert_bitwise_equal(test: unittest.TestCase, lhs: Tensor, rhs: Tensor, label: str) -> None:
    test.assertEqual(lhs.dtype, rhs.dtype, f"{label}: dtype mismatch")
    test.assertEqual(lhs.shape, rhs.shape, f"{label}: shape mismatch")
    lhs_bits = _raw_bits(lhs)
    rhs_bits = _raw_bits(rhs)
    diff = lhs_bits != rhs_bits
    if diff.any().item():
        idx = int(diff.nonzero(as_tuple=False)[0].item())
        test.fail(
            f"{label}: bitwise mismatch at flat index {idx} "
            f"(lhs=0x{int(lhs_bits[idx].item()):x}, rhs=0x{int(rhs_bits[idx].item()):x})"
        )


_LDEXP_NAMES = frozenset({"ldexp", "ldexp_", "ldexp_out"})


def _ldexp_references(tree: ast.AST) -> list[ast.AST]:
    """Find every spelling of torch's ldexp, called or merely referenced.

    Any receiver counts (torch.ldexp, x.ldexp_, torch.Tensor.ldexp), so an alias
    such as ``f = x.ldexp`` or ``import torch as th`` is caught too. Only the
    standard library's math.ldexp is exempt. Names built at run time, such as
    getattr(torch, "ld" + "exp"), are out of reach of a source scan.
    """
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _LDEXP_NAMES:
            if not (isinstance(node.value, ast.Name) and node.value.id == "math"):
                found.append(node)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "torch":
            if any(alias.name in _LDEXP_NAMES for alias in node.names):
                found.append(node)
    return found


def _make_non_saturated_pcm_batch(*, stereo: bool = True, length: int = 32_768) -> tuple[Tensor, Tensor]:
    """Build a deterministic mixed [B, C, T] PCM16/float64 batch with active and silent lanes.

    Active lanes use distinct frequency/phase distortion so AvgModDiff1B, ADBB,
    and clipped 2f scores sit strictly inside (15, 90) and cannot hide bugs
    behind [0, 100] clipping.
    """
    g = torch.Generator().manual_seed(4350 + int(stereo))
    channels = 2 if stereo else 1
    t = torch.arange(length, dtype=torch.float64) / RATE

    def quantize(x: Tensor) -> Tensor:
        return (x.clamp(-1.0, 1.0) * 32768.0).round().clamp(-32768.0, 32767.0).to(torch.int16)

    refs, tests = [], []
    # Lane 0: active harmonic signal with moderate additive and phase distortion.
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

    # Lane 1: completely silent lane (exercises masking/inactive-lane isolation).
    refs.append(torch.zeros((channels, length), dtype=torch.int16))
    tests.append(torch.zeros((channels, length), dtype=torch.float64))

    # Lane 2: active multi-tone signal with stronger distortion in the second half.
    ch_r2, ch_t2 = [], []
    for c in range(channels):
        f = 780.0 * (1.0 + 0.25 * c)
        r_norm = 0.30 * torch.sin(2 * math.pi * f * t) + 0.15 * torch.cos(2 * math.pi * (1.5 * f) * t)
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


class CudaDeviceGuardUnitTests(unittest.TestCase):
    """Fast CPU checks for _cuda_device_guard, _safe_ldexp, and source hygiene."""

    def test_cuda_device_guard_cpu_skips_torch_cuda_device(self):
        with patch.object(torch.cuda, "device", side_effect=AssertionError("must not enter CUDA guard")):
            with reducers._cuda_device_guard(torch.device("cpu")):
                out = reducers._safe_ldexp(
                    torch.ones(4, dtype=torch.float64),
                    torch.tensor([1, -3, 0, 5], dtype=torch.int64),
                )
        expected = torch.tensor([2.0, 0.125, 1.0, 32.0], dtype=torch.float64)
        _assert_bitwise_equal(self, out, expected, "cpu _safe_ldexp")

    def test_cuda_device_guard_enters_and_exits_for_cuda_device_even_on_error(self):
        events: list[tuple[str, torch.device]] = []

        @contextmanager
        def fake_cuda_device(dev):
            events.append(("enter", dev))
            try:
                yield
            finally:
                events.append(("exit", dev))

        target = torch.device("cuda", 1)
        with patch.object(torch.cuda, "device", side_effect=fake_cuda_device):
            with reducers._cuda_device_guard(target):
                events.append(("body", target))
            with self.assertRaisesRegex(RuntimeError, "boom"):
                with reducers._cuda_device_guard(target):
                    raise RuntimeError("boom")

        self.assertEqual(
            events,
            [
                ("enter", target),
                ("body", target),
                ("exit", target),
                ("enter", target),
                ("exit", target),
            ],
        )

    def test_safe_ldexp_uses_guard_on_mocked_cuda_operand(self):
        events: list[tuple[str, object]] = []
        target = torch.device("cuda", 1)

        @contextmanager
        def fake_cuda_device(dev):
            events.append(("enter", dev))
            try:
                yield
            finally:
                events.append(("exit", dev))

        class _FakeCudaTensor:
            def __init__(self, device: torch.device):
                self.device = device

        def fake_ldexp(x, exp):
            events.append(("ldexp", (x.device, exp.device)))
            return "sentinel"

        x_fake = _FakeCudaTensor(target)
        e_fake = _FakeCudaTensor(target)
        with (
            patch.object(torch.cuda, "device", side_effect=fake_cuda_device),
            patch.object(torch, "ldexp", side_effect=fake_ldexp),
        ):
            result = reducers._safe_ldexp(x_fake, e_fake)

        self.assertEqual(result, "sentinel")
        self.assertEqual(
            events,
            [("enter", target), ("ldexp", (target, target)), ("exit", target)],
        )

    def test_safe_ldexp_cpu_matches_torch_ldexp_bitwise(self):
        x = torch.tensor([0.0, -0.0, 1.0, -1.5, 2.0**-1022, 2.0**-1074, 1.75], dtype=torch.float64)
        exp = torch.tensor([0, 10, 5, -3, -20, 50, 100], dtype=torch.int64)
        _assert_bitwise_equal(self, reducers._safe_ldexp(x, exp), torch.ldexp(x, exp), "cpu bitwise parity")

    def test_bitwise_helper_rejects_single_ulp_and_signed_zero(self):
        base = torch.tensor([0.0, 1.0], dtype=torch.float64)
        ulp = torch.tensor([0.0, torch.nextafter(torch.tensor(1.0, dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)).item()], dtype=torch.float64)
        neg_zero = torch.tensor([-0.0, 1.0], dtype=torch.float64)
        with self.assertRaises(AssertionError):
            _assert_bitwise_equal(self, base, ulp, "1-ulp control")
        with self.assertRaises(AssertionError):
            _assert_bitwise_equal(self, base, neg_zero, "signed-zero control")

    def test_no_unguarded_torch_ldexp_in_package(self):
        pkg_dir = Path(twof.__file__).resolve().parent
        raw_uses: list[str] = []
        safe_ldexp_uses = 0

        for path in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            allowed_nodes: set[int] = set()
            if path.name == "reducers.py":
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name == "_safe_ldexp":
                        allowed_nodes = {id(inner) for inner in _ldexp_references(node)}
                        safe_ldexp_uses += len(allowed_nodes)
            for node in _ldexp_references(tree):
                if id(node) not in allowed_nodes:
                    raw_uses.append(f"{path.name}:{node.lineno}")

        self.assertEqual(safe_ldexp_uses, 1, "Expected exactly one guarded torch.ldexp inside reducers._safe_ldexp")
        self.assertEqual(raw_uses, [], f"Found unguarded ldexp: {raw_uses}")

    def test_ldexp_scan_catches_every_spelling(self):
        planted = (
            "torch.ldexp(x, e)",
            "x.ldexp(e)",
            "x.ldexp_(e)",
            "torch.Tensor.ldexp(x, e)",
            "torch.ldexp_out(x, e, out=y)",
            "scale = torch.ldexp",
            "import torch as th\nth.ldexp(x, e)",
            "from torch import ldexp",
            "from torch import ldexp as scale",
            "from torch.special import ldexp",
        )
        for source in planted:
            with self.subTest(source=source):
                self.assertEqual(len(_ldexp_references(ast.parse(source))), 1)
        for source in ("math.ldexp(1.0, 3)", "_safe_ldexp(x, e)", "from math import ldexp"):
            with self.subTest(source=source):
                self.assertEqual(_ldexp_references(ast.parse(source)), [])


@unittest.skipUnless(MULTI_GPU, "requires at least 2 CUDA devices")
class MultiGpuNonCurrentDeviceTests(unittest.TestCase):
    """Verify every CUDA path on cuda:1 while cuda:0 is current, at 0 ULP parity."""

    def setUp(self) -> None:
        self.dev0 = torch.device("cuda", 0)
        self.dev1 = torch.device("cuda", 1)
        torch.cuda.set_device(0)
        self.assertEqual(torch.cuda.current_device(), 0)

    def tearDown(self) -> None:
        torch.cuda.set_device(0)

    def test_safe_ldexp_and_pow2_helpers_on_noncurrent_device(self):
        exps = torch.tensor([1, -3, 0, 5, -1050, 1050, -2050, 2050], dtype=torch.int64)
        xs = torch.tensor([1.0, 1.5, -2.25, 0.75, 1e200, 1e-200, 2.0**1020, 2.0**-1070], dtype=torch.float64)
        exps_hvp = torch.tensor([1, -3, 0, 5, -200, 200], dtype=torch.int64)
        xs_hvp = torch.tensor([1.0, 1.5, -2.25, 0.75, 1e50, 1e-50], dtype=torch.float64)

        def run(dev: torch.device):
            torch.cuda.set_device(0)
            x = xs.to(dev).requires_grad_(True)
            e = exps.to(dev)
            y_ld = reducers._safe_ldexp(torch.ones_like(x), e.clamp(-1000, 1000))
            y_s = reducers._scale_pow2(x, e)
            y_safe = reducers._scale_pow2_safe(x, e)
            g1, = torch.autograd.grad((y_s + y_safe).sum(), x)

            xh = xs_hvp.to(dev).requires_grad_(True)
            eh = exps_hvp.to(dev)
            yh = reducers._scale_pow2(xh, eh) + reducers._scale_pow2_safe(xh, eh)
            gh1, = torch.autograd.grad(yh.square().sum(), xh, create_graph=True)
            v = torch.full_like(xh, 0.25)
            hvp, = torch.autograd.grad((gh1 * v).sum(), xh)
            torch.cuda.synchronize(dev)
            self.assertEqual(torch.cuda.current_device(), 0)
            self.assertEqual(y_ld.device, dev)
            self.assertEqual(y_s.device, dev)
            self.assertEqual(y_safe.device, dev)
            return y_ld.detach(), y_s.detach(), y_safe.detach(), g1.detach(), hvp.detach()

        r0 = run(self.dev0)
        r1 = run(self.dev1)
        for name, a, b in zip(("ldexp", "scale_pow2", "scale_pow2_safe", "vjp", "hvp"), r0, r1, strict=True):
            self.assertFalse(torch.isnan(b).any(), f"{name} must not contain NaN")
            _assert_bitwise_equal(self, a, b, f"pow2.{name}")
        for name, b in zip(("ldexp", "scale_pow2", "scale_pow2_safe", "hvp"), (r1[0], r1[1], r1[2], r1[4]), strict=True):
            self.assertTrue(torch.isfinite(b).all(), f"{name} must be finite")

    def test_weighted_channel_mean_fwd_vjp_jvp_hvp_on_noncurrent_device(self):
        # Include a subnormal-weight row so the _scale_pow2 underflow branch runs.
        x_cpu = torch.tensor(
            [[1.25, 2.5, 0.75, 3.0], [0.5, 4.0, 1.5, 2.0]],
            dtype=torch.float64,
        )
        w_cpu = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [1e-310, 2e-310, 3e-310, 4e-310]],
            dtype=torch.float64,
        )
        vx_cpu = torch.tensor(
            [[0.1, -0.2, 0.3, -0.1], [0.2, 0.1, -0.3, 0.4]],
            dtype=torch.float64,
        )
        vw_cpu = torch.tensor(
            [[0.05, 0.1, -0.05, 0.2], [1e-311, -2e-311, 1e-311, 3e-311]],
            dtype=torch.float64,
        )

        def run(dev: torch.device):
            torch.cuda.set_device(0)
            x = x_cpu.to(dev).requires_grad_(True)
            w = w_cpu.to(dev).requires_grad_(True)
            vx, vw = vx_cpu.to(dev), vw_cpu.to(dev)
            y = reducers._WeightedChannelMean.apply(x, w)
            gx, gw = torch.autograd.grad(y.sum(), (x, w), create_graph=True)
            hx, hw = torch.autograd.grad((gx * vx).sum() + (gw * vw).sum(), (x, w))
            jvp_out, jvp_tan = torch.autograd.functional.jvp(
                lambda a, b: reducers._WeightedChannelMean.apply(a, b),
                (x.detach(), w.detach()),
                (vx, vw),
            )
            _, (fh_x, fh_w) = torch.autograd.functional.hvp(
                lambda a, b: reducers._WeightedChannelMean.apply(a, b).sum(),
                (x.detach(), w.detach()),
                (vx, vw),
            )
            torch.cuda.synchronize(dev)
            self.assertEqual(torch.cuda.current_device(), 0)
            return (
                y.detach(),
                gx.detach(),
                gw.detach(),
                hx.detach(),
                hw.detach(),
                jvp_out.detach(),
                jvp_tan.detach(),
                fh_x.detach(),
                fh_w.detach(),
            )

        r0 = run(self.dev0)
        r1 = run(self.dev1)
        names = ("fwd", "gx", "gw", "hx", "hw", "jvp_out", "jvp_tan", "fh_x", "fh_w")
        for name, a, b in zip(names, r0, r1, strict=True):
            self.assertEqual(b.device, self.dev1, name)
            self.assertFalse(torch.isnan(b).any(), f"{name} must not contain NaN")
            # Row 0 has normal weights so all derivatives are finite; row 1 exercises subnormal
            # weight underflow (1e-310) where gw ~ 1/1e-309 legitimately overflows to +-inf.
            self.assertTrue(torch.isfinite(b[0]).all(), f"{name}[0] must be finite")
            _assert_bitwise_equal(self, a, b, f"_WeightedChannelMean.{name}")
        for name, b in zip(("fwd", "gx", "jvp_out", "jvp_tan"), (r1[0], r1[1], r1[5], r1[6]), strict=True):
            self.assertTrue(torch.isfinite(b).all(), f"{name} must be finite on both rows")

    def test_safe_log10_mean_and_adb_b_batch_on_noncurrent_device(self):
        # Exercise both normal and small-normal/subnormal detected-step totals.
        retained_cpu = torch.tensor([[True, True, True, False], [True, True, True, True]])
        prob_cpu = torch.tensor([[0.9, 0.8, 0.2, 0.9], [0.9, 0.7, 0.6, 0.1]], dtype=torch.float64)
        steps_cpu = torch.tensor(
            [[1.25, 2.75, 0.5, 4.0], [1e-120, 2e-120, 3e-120, 1e-120]],
            dtype=torch.float64,
        )
        v_cpu = torch.tensor([[0.2, -0.1, 0.3, 0.1], [1e-121, 2e-121, -1e-121, 0.0]], dtype=torch.float64)

        def run(dev: torch.device):
            torch.cuda.set_device(0)
            ret = retained_cpu.to(dev)
            prob = prob_cpu.to(dev)
            steps = steps_cpu.to(dev).requires_grad_(True)
            v = v_cpu.to(dev)
            adb = batch._adb_b_batch(ret, prob, steps)
            g1, = torch.autograd.grad(adb.sum(), steps, create_graph=True)
            hvp, = torch.autograd.grad((g1 * v).sum(), steps)
            # Also exercise _SafeLog10Mean directly via forward-mode jvp and functional.hvp.
            tot = torch.tensor([4.0, 6e-120], dtype=torch.float64, device=dev)
            vt = torch.tensor([0.5, 1e-121], dtype=torch.float64, device=dev)
            jvp_out, jvp_tan = torch.autograd.functional.jvp(
                lambda t: reducers._SafeLog10Mean.apply(t, t.detach() / 3.0),
                (tot,),
                (vt,),
            )
            _, (fh,) = torch.autograd.functional.hvp(
                lambda t: reducers._SafeLog10Mean.apply(t, t.detach() / 3.0).sum(),
                (tot,),
                (vt,),
            )
            torch.cuda.synchronize(dev)
            self.assertEqual(torch.cuda.current_device(), 0)
            return adb.detach(), g1.detach(), hvp.detach(), jvp_out.detach(), jvp_tan.detach(), fh.detach()

        r0 = run(self.dev0)
        r1 = run(self.dev1)
        for name, a, b in zip(("adb", "vjp", "hvp", "jvp_out", "jvp_tan", "func_hvp"), r0, r1, strict=True):
            self.assertEqual(b.device, self.dev1, name)
            self.assertTrue(torch.isfinite(b).all(), f"{name} must be finite")
            _assert_bitwise_equal(self, a, b, f"_SafeLog10Mean.{name}")

    def test_safe_pow03_fwd_vjp_jvp_hvp_on_noncurrent_device(self):
        es_cpu = torch.tensor([0.0, 1e-100, 1.5, 42.0], dtype=torch.float64)
        v_cpu = torch.tensor([0.1, 1e-101, -0.25, 0.5], dtype=torch.float64)

        def run(dev: torch.device):
            torch.cuda.set_device(0)
            es = es_cpu.to(dev).requires_grad_(True)
            v = v_cpu.to(dev)
            y = modulation._SafePow03.apply(es)
            g1, = torch.autograd.grad(y.sum(), es, create_graph=True)
            hvp, = torch.autograd.grad((g1 * v).sum(), es)
            jvp_out, jvp_tan = torch.autograd.functional.jvp(
                lambda t: modulation._SafePow03.apply(t),
                (es.detach(),),
                (v,),
            )
            _, (fh,) = torch.autograd.functional.hvp(
                lambda t: modulation._SafePow03.apply(t).sum(),
                (es.detach(),),
                (v,),
            )
            torch.cuda.synchronize(dev)
            self.assertEqual(torch.cuda.current_device(), 0)
            return y.detach(), g1.detach(), hvp.detach(), jvp_out.detach(), jvp_tan.detach(), fh.detach()

        r0 = run(self.dev0)
        r1 = run(self.dev1)
        for name, a, b in zip(("fwd", "vjp", "hvp", "jvp_out", "jvp_tan", "func_hvp"), r0, r1, strict=True):
            self.assertEqual(b.device, self.dev1, name)
            self.assertTrue(torch.isfinite(b).all(), f"{name} must be finite")
            _assert_bitwise_equal(self, a, b, f"_SafePow03.{name}")

    def test_features_batch_and_score_batch_on_noncurrent_device(self):
        for stereo in (False, True):
            ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=stereo)
            g_tan = torch.Generator().manual_seed(4359 + int(stereo))
            tan_cpu = 0.05 * torch.randn(tst_cpu.shape, generator=g_tan, dtype=torch.float64)

            def run(dev: torch.device):
                torch.cuda.set_device(0)
                ref = ref_cpu.to(dev)
                tst = tst_cpu.to(dev).requires_grad_(True)
                tan = tan_cpu.to(dev)

                feats = batch.features_batch(ref, tst, chunk_frames=7)
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertEqual(feats.avg_mod_diff_1b.device, dev)
                self.assertEqual(feats.adb_b.device, dev)

                scored = batch.score_batch(ref, tst, chunk_frames=7)
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertEqual(scored.raw.device, dev)
                self.assertEqual(scored.clipped.device, dev)

                g1, = torch.autograd.grad(scored.raw.sum(), tst, create_graph=True)
                self.assertEqual(torch.cuda.current_device(), 0)
                hvp, = torch.autograd.grad((g1 * tan).sum(), tst)
                self.assertEqual(torch.cuda.current_device(), 0)
                torch.cuda.synchronize(dev)
                return (
                    feats.avg_mod_diff_1b.detach(),
                    feats.adb_b.detach(),
                    scored.raw.detach(),
                    scored.clipped.detach(),
                    g1.detach(),
                    hvp.detach(),
                )

            r0 = run(self.dev0)
            r1 = run(self.dev1)
            # Active lanes 0 and 2 must be strictly non-saturated; silent lane 1 must be 100.0 with zero grads.
            clipped_vals = r1[3].cpu().tolist()
            self.assertTrue(15.0 < clipped_vals[0] < 90.0, f"expected non-saturated lane 0, got {clipped_vals}")
            self.assertEqual(clipped_vals[1], 100.0)
            self.assertTrue(15.0 < clipped_vals[2] < 90.0, f"expected non-saturated lane 2, got {clipped_vals}")
            self.assertEqual(r1[4][1].abs().max().item(), 0.0)
            self.assertEqual(r1[5][1].abs().max().item(), 0.0)
            self.assertGreater(r1[4][0].abs().max().item(), 0.0)
            self.assertGreater(r1[5][0].abs().max().item(), 0.0)

            for name, a, b in zip(("avg_mod_diff_1b", "adb_b", "raw", "clipped", "vjp", "hvp"), r0, r1, strict=True):
                self.assertEqual(b.device, self.dev1, name)
                self.assertTrue(torch.isfinite(b).all(), f"{name} must be finite")
                _assert_bitwise_equal(self, a, b, f"batch(stereo={stereo}).{name}")

    def test_two_f_model_functional_on_noncurrent_device(self):
        ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=True)
        target_f64 = ref_cpu.double() / 32768.0
        preds_f64 = (tst_cpu / 32768.0).clamp(-1.0, 1.0)
        g_tan = torch.Generator().manual_seed(4361)
        tan_f64 = 0.02 * torch.randn(preds_f64.shape, generator=g_tan, dtype=torch.float64)

        for dtype in (torch.float64, torch.float32):
            def run(dev: torch.device):
                torch.cuda.set_device(0)
                preds = preds_f64.to(device=dev, dtype=dtype).requires_grad_(True)
                target = target_f64.to(device=dev, dtype=dtype)
                tan = tan_f64.to(device=dev, dtype=dtype)
                scores = twof.two_f_model(preds, target, channel_dim=-2, chunk_frames=7)
                self.assertEqual(torch.cuda.current_device(), 0)
                g1, = torch.autograd.grad(scores.sum(), preds, create_graph=True)
                hvp, = torch.autograd.grad((g1 * tan).sum(), preds)
                # Also exercise torch.func.vjp on cuda:1 with cuda:0 current.
                out_vjp, vjp_fn = torch.func.vjp(
                    lambda p: twof.two_f_model(p, target, channel_dim=-2, chunk_frames=7),
                    preds.detach(),
                )
                (func_g1,) = vjp_fn(torch.ones_like(out_vjp))
                torch.cuda.synchronize(dev)
                self.assertEqual(torch.cuda.current_device(), 0)
                return scores.detach(), g1.detach(), hvp.detach(), out_vjp.detach(), func_g1.detach()

            r0 = run(self.dev0)
            r1 = run(self.dev1)
            for name, a, b in zip(("scores", "vjp", "hvp", "func_fwd", "func_vjp"), r0, r1, strict=True):
                self.assertEqual(b.device, self.dev1, name)
                self.assertTrue(torch.isfinite(b).all(), f"{name} must be finite")
                _assert_bitwise_equal(self, a, b, f"two_f_model({dtype}).{name}")

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_two_f_model_metric_and_cross_gpu_merge_on_noncurrent_device(self):
        ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=True)
        target_cpu = ref_cpu.double() / 32768.0
        preds_cpu = (tst_cpu / 32768.0).clamp(-1.0, 1.0)

        # Compare TwoFModel on cuda:0 vs cuda:1 while cuda:0 stays current.
        torch.cuda.set_device(0)
        p0 = preds_cpu.to(self.dev0).requires_grad_(True)
        t0 = target_cpu.to(self.dev0)
        m0 = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(self.dev0)
        fwd0 = m0(p0, t0)
        fwd0.backward()
        g0 = p0.grad.detach().clone()
        comp0 = m0.compute().detach().clone()

        torch.cuda.set_device(0)
        p1 = preds_cpu.to(self.dev1).requires_grad_(True)
        t1 = target_cpu.to(self.dev1)
        m1 = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(self.dev1)
        fwd1 = m1(p1, t1)
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertEqual(fwd1.device, self.dev1)
        fwd1.backward()
        self.assertEqual(torch.cuda.current_device(), 0)
        g1 = p1.grad.detach().clone()
        comp1 = m1.compute().detach().clone()
        self.assertEqual(comp1.device, self.dev1)
        self.assertEqual(torch.cuda.current_device(), 0)

        _assert_bitwise_equal(self, fwd0, fwd1, "TwoFModel.forward")
        _assert_bitwise_equal(self, g0, g1, "TwoFModel.backward")
        _assert_bitwise_equal(self, comp0, comp1, "TwoFModel.compute")

        # Update + cross-GPU merge_state in both directions (1 example on cuda:0, 2 on cuda:1).
        m_a = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(self.dev0)
        m_b = twof.TwoFModel(channel_dim=-2, chunk_frames=7).to(self.dev1)
        m_a.update(preds_cpu[:1].to(self.dev0), target_cpu[:1].to(self.dev0))
        m_b.update(preds_cpu[1:].to(self.dev1), target_cpu[1:].to(self.dev1))
        self.assertEqual(torch.cuda.current_device(), 0)

        recv0 = m_a.clone()
        recv0.merge_state(m_b)
        recv1 = m_b.clone()
        recv1.merge_state(m_a)
        self.assertEqual(torch.cuda.current_device(), 0)
        self.assertEqual(recv0.total.item(), 3)
        self.assertEqual(recv1.total.item(), 3)
        self.assertEqual(recv0.compute().device, self.dev0)
        self.assertEqual(recv1.compute().device, self.dev1)
        _assert_bitwise_equal(self, recv0.compute(), recv1.compute(), "merge_state symmetry")
        torch.testing.assert_close(recv0.compute().cpu(), comp0.cpu(), atol=1e-12, rtol=0.0)
        torch.testing.assert_close(recv1.compute().cpu(), comp0.cpu(), atol=1e-12, rtol=0.0)

    def test_constant_caches_isolated_across_devices_with_noncurrent_device(self):
        torch.cuda.set_device(0)
        w0 = power._calibrated_window(self.dev0)
        w1 = power._calibrated_window(self.dev1)
        c0 = excitation._excitation_constants(self.dev0)
        c1 = excitation._excitation_constants(self.dev1)
        r0 = temporal._basic_retention(0.030, self.dev0)
        r1 = temporal._basic_retention(0.030, self.dev1)
        n0 = batch._noise_weight(self.dev0)
        n1 = batch._noise_weight(self.dev1)
        ret1 = temporal.mcgill_retention(c1.center, 0.050)
        self.assertEqual(torch.cuda.current_device(), 0)

        for name, t0, t1 in (
            ("window", w0, w1),
            ("center", c0.center, c1.center),
            ("gain", c0.gain, c1.gain),
            ("retention", r0, r1),
            ("noise_weight", n0, n1),
        ):
            self.assertEqual(t0.device, self.dev0, name)
            self.assertEqual(t1.device, self.dev1, name)
            _assert_bitwise_equal(self, t0, t1, f"const.{name}")
        self.assertEqual(ret1.device, self.dev1)
        _assert_bitwise_equal(self, ret1, temporal._basic_retention(0.050, self.dev0), "mcgill_retention")

    def test_cpu_only_public_reducers_still_reject_noncurrent_cuda(self):
        torch.cuda.set_device(0)
        p1 = torch.tensor([0.9, 0.8], dtype=torch.float64, device=self.dev1)
        q1 = torch.tensor([1.0, 2.0], dtype=torch.float64, device=self.dev1)
        with self.assertRaises(ValueError):
            reducers.adb_b(p1, q1)
        with self.assertRaises(ValueError):
            reducers.avg_mod_diff_1b(p1.unsqueeze(0), q1.unsqueeze(0), warmup_frames=0)
        es1 = torch.ones((2, 1, 109), dtype=torch.float64, device=self.dev1)
        with self.assertRaises(ValueError):
            modulation.mcgill_modulation(es1)
        self.assertEqual(torch.cuda.current_device(), 0)

    def test_noncurrent_cuda0_while_cuda1_is_current(self):
        ref_cpu, tst_cpu = _make_non_saturated_pcm_batch(stereo=False)
        torch.cuda.set_device(0)
        ref0 = ref_cpu.to(self.dev0)
        tst0_base = tst_cpu.to(self.dev0).requires_grad_(True)
        out_base = batch.score_batch(ref0, tst0_base, chunk_frames=7)
        g_base, = torch.autograd.grad(out_base.raw.sum(), tst0_base)

        torch.cuda.set_device(1)
        self.assertEqual(torch.cuda.current_device(), 1)
        tst0 = tst_cpu.to(self.dev0).requires_grad_(True)
        out = batch.score_batch(ref0, tst0, chunk_frames=7)
        g, = torch.autograd.grad(out.raw.sum(), tst0)
        torch.cuda.synchronize(self.dev0)
        self.assertEqual(torch.cuda.current_device(), 1)
        self.assertEqual(out.raw.device, self.dev0)
        _assert_bitwise_equal(self, out_base.raw, out.raw, "cuda0_under_cuda1.raw")
        _assert_bitwise_equal(self, out_base.clipped, out.clipped, "cuda0_under_cuda1.clipped")
        _assert_bitwise_equal(self, g_base, g, "cuda0_under_cuda1.vjp")


if __name__ == "__main__":
    unittest.main()

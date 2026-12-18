"""Verify the @torch.compiler.disable contract across public torch2fmodel entry points."""

import importlib.util
import os
import subprocess
import sys
import unittest

import torch

_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _run_compile_subprocess(code: str) -> None:
    """Run torch.compile checks in an isolated subprocess so Dynamo weakref caches
    cannot perturb sys.settrace-based interrupt tests in the main test process."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"compile contract subprocess failed (rc={proc.returncode})\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


_AOT_EAGER_AND_FULLGRAPH_SCRIPT = r"""
import importlib.util
import torch
import torch2fmodel as twof
from torch2fmodel.score import _COMPILE_DISABLE_REASON

def normalized_pair(samples=5120, device="cpu"):
    idx = torch.arange(samples, device=device, dtype=torch.float32)
    target = ((idx // 24) % 2 * 2 - 1) * 0.25
    preds = (target * 0.8 + 0.02 * torch.sin(idx * 0.07)).clamp(-0.9, 0.9)
    return preds, target

def pcm_pair(samples=5120, device="cpu"):
    preds, target = normalized_pair(samples, device=device)
    ref = (target.double() * 32768).round().clamp_max(32767).short()
    est = preds.double() * 32768
    return ref, est

def outer_preprocess(x):
    return (x * 0.5).clamp(-0.875, 0.875)

preds, target = normalized_pair(5120)
ref_pcm, est_pcm = pcm_pair(5120)
ref_2d, est_2d = ref_pcm[None, :], est_pcm[None, :]
ref_3d, est_3d = ref_pcm[None, None, :], est_pcm[None, None, :]

def run_two_f_model(x, r):
    return twof.two_f_model(outer_preprocess(x), r) * 0.5 + 1.25

def run_score_batch(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    return twof.score_batch(r, est).raw.sum() * 0.5 + 1.25

def run_features_batch(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    feats = twof.features_batch(r, est)
    return (feats.avg_mod_diff_1b + feats.adb_b).sum() * 0.5

def run_score(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    return twof.score(r, est).raw * 0.5 + 1.25

def run_features(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    feats = twof.features(r, est)
    return (feats.avg_mod_diff_1b + feats.adb_b) * 0.5

# 1. aot_eager bitwise forward & backward parity for every public waveform scoring entry point
for name, fn, x_base, r_base in [
    ("two_f_model", run_two_f_model, preds, target),
    ("score_batch", run_score_batch, est_3d, ref_3d),
    ("features_batch", run_features_batch, est_3d, ref_3d),
    ("score", run_score, est_2d, ref_2d),
    ("features", run_features, est_2d, ref_2d),
]:
    x_e = x_base.detach().clone().requires_grad_(True)
    y_e = fn(x_e, r_base)
    (g_e,) = torch.autograd.grad(y_e, x_e)

    compiled = torch.compile(fn, backend="aot_eager")
    x_c = x_base.detach().clone().requires_grad_(True)
    y_c = compiled(x_c, r_base)
    (g_c,) = torch.autograd.grad(y_c, x_c)

    assert torch.equal(y_e, y_c), f"{name}: forward mismatch vs eager"
    assert torch.equal(g_e, g_c), f"{name}: backward mismatch vs eager"
    assert bool(torch.isfinite(y_c).all() and torch.isfinite(g_c).all())

# 2. Planted negative control: an unguarded traceable function compiles with fullgraph=True
def unguarded_control(x, r):
    return (torch.tanh(x * 0.9) - r).square().mean()

ctrl_compiled = torch.compile(unguarded_control, backend="aot_eager", fullgraph=True)
assert torch.equal(ctrl_compiled(preds, target), unguarded_control(preds, target))

# 3. fullgraph=True rejects every disabled entry point with a clear graph-break error
for name, fn, a, b in [
    ("two_f_model", lambda x, r: twof.two_f_model(outer_preprocess(x), r), preds, target),
    ("score_batch", lambda x, r: twof.score_batch(r, (x * 0.5).clamp(-28000.0, 28000.0)).clipped, est_3d, ref_3d),
    ("features_batch", lambda x, r: twof.features_batch(r, (x * 0.5).clamp(-28000.0, 28000.0)).adb_b, est_3d, ref_3d),
    ("score", lambda x, r: twof.score(r, (x * 0.5).clamp(-28000.0, 28000.0)).clipped, est_2d, ref_2d),
    ("features", lambda x, r: twof.features(r, (x * 0.5).clamp(-28000.0, 28000.0)).adb_b, est_2d, ref_2d),
]:
    compiled_fg = torch.compile(fn, backend="aot_eager", fullgraph=True)
    try:
        compiled_fg(a, b)
    except torch._dynamo.exc.Unsupported as exc:
        msg = str(exc)
        assert "torch.compiler.disable" in msg and _COMPILE_DISABLE_REASON in msg, (
            f"{name}: expected torch.compiler.disable graph-break reason, got {exc!r}"
        )
    else:
        raise AssertionError(f"{name}: expected Unsupported under fullgraph=True")

# 4. TwoFModel inherits the @torch.compiler.disable boundary via two_f_model without touching metric.py
if importlib.util.find_spec("torchmetrics") is not None:
    m_eager = twof.TwoFModel()
    m_comp = twof.TwoFModel()

    def step_eager(x, r):
        return m_eager(outer_preprocess(x), r) * 0.5 + 1.0

    def step_comp(x, r):
        return m_comp(outer_preprocess(x), r) * 0.5 + 1.0

    x_e = preds.detach().clone().requires_grad_(True)
    y_e = step_eager(x_e, target)
    (g_e,) = torch.autograd.grad(y_e, x_e)

    x_c = preds.detach().clone().requires_grad_(True)
    y_c = torch.compile(step_comp, backend="aot_eager")(x_c, target)
    (g_c,) = torch.autograd.grad(y_c, x_c)

    assert torch.equal(y_e, y_c)
    assert torch.equal(g_e, g_c)
    assert torch.equal(m_eager.sum_score, m_comp.sum_score)
    assert torch.equal(m_eager.total, m_comp.total)

    m_fg = twof.TwoFModel()
    m_fg.update(preds, target)
    for label, fn in [
        ("forward", lambda x, r: m_fg(outer_preprocess(x), r)),
        ("update", lambda x, r: (m_fg.update(outer_preprocess(x), r), x.sum())[1]),
        ("compute", lambda x, r: m_fg.compute() + x.sum()),
    ]:
        compiled_fg = torch.compile(fn, backend="aot_eager", fullgraph=True)
        try:
            compiled_fg(preds, target)
        except torch._dynamo.exc.Unsupported as exc:
            msg = str(exc)
            assert "torch.compiler.disable" in msg and _COMPILE_DISABLE_REASON in msg, (
                f"TwoFModel.{label}: expected torch.compiler.disable graph-break reason, got {exc!r}"
            )
        else:
            raise AssertionError(f"TwoFModel.{label}: expected Unsupported under fullgraph=True")
"""


_INDUCTOR_SMOKE_SCRIPT = r"""
import importlib.util
import torch
import torch2fmodel as twof

def normalized_pair(samples=5120, device="cpu"):
    idx = torch.arange(samples, device=device, dtype=torch.float32)
    target = ((idx // 24) % 2 * 2 - 1) * 0.25
    preds = (target * 0.8 + 0.02 * torch.sin(idx * 0.07)).clamp(-0.9, 0.9)
    return preds, target

def outer_preprocess(x):
    return (x * 0.5).clamp(-0.875, 0.875)

devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")

has_metrics = importlib.util.find_spec("torchmetrics") is not None

for dev in devices:
    preds, target = normalized_pair(5120, device=dev)

    def outer(x, r):
        return twof.two_f_model(outer_preprocess(x), r) * 0.5 + 1.25

    x_e = preds.detach().clone().requires_grad_(True)
    y_e = outer(x_e, target)
    (g_e,) = torch.autograd.grad(y_e, x_e)

    x_c = preds.detach().clone().requires_grad_(True)
    y_c = torch.compile(outer, backend="inductor")(x_c, target)
    (g_c,) = torch.autograd.grad(y_c, x_c)

    assert torch.equal(y_e, y_c), f"inductor {dev} two_f_model forward mismatch"
    assert torch.equal(g_e, g_c), f"inductor {dev} two_f_model backward mismatch"

    if has_metrics:
        m_e = twof.TwoFModel().to(dev)
        m_c = twof.TwoFModel().to(dev)
        xm_e = preds.detach().clone().requires_grad_(True)
        xm_c = preds.detach().clone().requires_grad_(True)
        ym_e = m_e(outer_preprocess(xm_e), target) * 0.5
        (gm_e,) = torch.autograd.grad(ym_e, xm_e)
        ym_c = torch.compile(
            lambda x, r: m_c(outer_preprocess(x), r) * 0.5, backend="inductor"
        )(xm_c, target)
        (gm_c,) = torch.autograd.grad(ym_c, xm_c)
        assert torch.equal(ym_e, ym_c), f"inductor {dev} TwoFModel forward mismatch"
        assert torch.equal(gm_e, gm_c), f"inductor {dev} TwoFModel backward mismatch"
        assert torch.equal(m_e.sum_score, m_c.sum_score)
        assert torch.equal(m_e.total, m_c.total)
"""


class TestCompileContract(unittest.TestCase):
    def test_public_entries_carry_compiler_disable_marker(self):
        import torch2fmodel as twof

        for fn in (
            twof.two_f_model,
            twof.score_batch,
            twof.features_batch,
            twof.score,
            twof.features,
        ):
            self.assertTrue(
                getattr(fn, "_torchdynamo_disable", False),
                f"{fn!r} missing @torch.compiler.disable marker",
            )
        if _HAS_TORCHMETRICS:
            from torch2fmodel import metric as metric_module

            for fn in (
                metric_module.TwoFModel.forward,
                metric_module._run_wrapped_update,
                metric_module._run_wrapped_compute,
            ):
                self.assertTrue(
                    getattr(fn, "_torchdynamo_disable", False),
                    f"{fn!r} missing @torch.compiler.disable marker",
                )

    @unittest.skipIf(
        sys.version_info >= (3, 15),
        "torch.compile is not supported on Python 3.15+",
    )
    def test_aot_eager_fullgraph_and_twofmodel_boundary(self):
        _run_compile_subprocess(_AOT_EAGER_AND_FULLGRAPH_SCRIPT)

    @unittest.skipIf(
        sys.version_info >= (3, 15),
        "torch.compile is not supported on Python 3.15+",
    )
    @unittest.skipUnless(
        torch.cuda.is_available() or os.environ.get("TORCH2FMODEL_TEST_INDUCTOR") == "1",
        "Inductor smoke runs on CUDA or when TORCH2FMODEL_TEST_INDUCTOR=1",
    )
    def test_inductor_outer_loop_bitwise_parity(self):
        _run_compile_subprocess(_INDUCTOR_SMOKE_SCRIPT)


if __name__ == "__main__":
    unittest.main()

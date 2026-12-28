"""Verify the @torch.compiler.disable contract across public torch2fmodel entry points."""

import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import pkgutil
import subprocess
import sys
import unittest
import warnings

import torch

_HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _run_compile_subprocess(code: str, *args: str) -> None:
    """Run torch.compile checks in a fresh process."""
    # Inject the same test helper when running outside unittest discovery.
    helper = Path(__file__).with_name("_bitwise.py")
    code = f"import runpy\nsame_bits = runpy.run_path({str(helper)!r})['same_bits']\n" + code
    proc = subprocess.run(
        [sys.executable, "-c", code, *args],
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


_IMPORT_SPEED_AND_LAZY_DYNAMO_SCRIPT = r"""
import gc
import importlib.util
import sys
import time
import warnings

import torch

assert "torch._dynamo" not in sys.modules, "expected torch._dynamo absent after import torch"
filters_before = list(warnings.filters)

# A collection of PyTorch's own objects takes about 50 ms, and can fall inside our import.
# We leave them out and still count what the collector spends on ours.
gc.collect()
gc.freeze()
t0 = time.perf_counter()
import torch2fmodel as twof
elapsed_s = time.perf_counter() - t0
gc.unfreeze()

assert "torch._dynamo" not in sys.modules, "import torch2fmodel eagerly loaded torch._dynamo"
assert list(warnings.filters) == filters_before, "import torch2fmodel mutated warnings.filters"
assert elapsed_s < 0.1, f"warm import torch2fmodel took {elapsed_s * 1000:.1f} ms (limit 100 ms)"

idx = torch.arange(5120, dtype=torch.float32)
target = ((idx // 24) % 2 * 2 - 1) * 0.25
preds = (target * 0.8 + 0.02 * torch.sin(idx * 0.07)).clamp(-0.9, 0.9)
ref_pcm = (target.double() * 32768).round().clamp_max(32767).short()
est_pcm = preds.double() * 32768

from torch2fmodel import batch, score as score_mod, waveform

_ = twof.two_f_model(preds, target)
_ = twof.two_f_model_details(reference=target, degraded=preds)
_ = waveform.score(ref_pcm[None, :], est_pcm[None, :])
_ = waveform.features(ref_pcm[None, :], est_pcm[None, :])
_ = batch.score_batch(ref_pcm[None, None, :], est_pcm[None, None, :])
_ = batch.features_batch(ref_pcm[None, None, :], est_pcm[None, None, :])
_ = score_mod.score_from_features(torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64))
assert "torch._dynamo" not in sys.modules, "eager functional calls loaded torch._dynamo"
assert list(warnings.filters) == filters_before, "eager functional calls mutated warnings.filters"

if importlib.util.find_spec("torchmetrics") is not None:
    # Importing TorchMetrics loads SciPy when it is installed, and SciPy adds filters.
    import torchmetrics  # noqa: F401

    filters_before = list(warnings.filters)
    metric = twof.TwoFModel()
    _ = metric(preds, target)
    metric.update(preds, target)
    _ = metric.compute()
    assert "torch._dynamo" not in sys.modules, "eager TwoFModel calls loaded torch._dynamo"
    assert list(warnings.filters) == filters_before, "eager TwoFModel calls mutated warnings.filters"

if sys.version_info < (3, 15):
    import torch._dynamo  # noqa: F401

    filters_after_dynamo = list(warnings.filters)
    _ = twof.two_f_model(preds, target)
    assert list(warnings.filters) == filters_after_dynamo, (
        "calling two_f_model after torch._dynamo import mutated warnings.filters"
    )
"""


_AOT_EAGER_AND_FULLGRAPH_SCRIPT = r"""
import importlib.util
import sys
import torch
import torch2fmodel as twof
from torch2fmodel import batch, score as score_mod, waveform
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel._compile import _COMPILE_DISABLE_REASON

assert "torch._dynamo" not in sys.modules, "torch._dynamo loaded before torch.compile"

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

# Warm eager call before any compile must not load torch._dynamo.
_ = twof.two_f_model(preds, target)
assert "torch._dynamo" not in sys.modules

def run_two_f_model(x, r):
    return twof.two_f_model(outer_preprocess(x), r) * 0.5 + 1.25

def run_two_f_model_details(x, r):
    return twof.two_f_model_details(reference=r, degraded=outer_preprocess(x)).raw * 0.5 + 1.25

def run_straight_through(x, r):
    return two_f_model_details_straight_through(reference=r, degraded=outer_preprocess(x)).raw * 0.5 + 1.25

def run_score_batch(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    return batch.score_batch(r, est).raw.sum() * 0.5 + 1.25

def run_features_batch(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    feats = batch.features_batch(r, est)
    return (feats.avg_mod_diff_1b + feats.adb_b).sum() * 0.5

def run_score(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    return waveform.score(r, est).raw * 0.5 + 1.25

def run_features(x, r):
    est = (x * 0.5).clamp(-28000.0, 28000.0)
    feats = waveform.features(r, est)
    return (feats.avg_mod_diff_1b + feats.adb_b) * 0.5

# 1. aot_eager bitwise forward & backward parity for every waveform scoring entry point
for name, fn, x_base, r_base in [
    ("two_f_model", run_two_f_model, preds, target),
    ("two_f_model_details", run_two_f_model_details, preds, target),
    ("straight_through", run_straight_through, preds, target),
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

    assert same_bits(y_e, y_c), f"{name}: forward mismatch vs eager"
    assert same_bits(g_e, g_c), f"{name}: backward mismatch vs eager"
    assert bool(torch.isfinite(y_c).all() and torch.isfinite(g_c).all())

# 1b. score_from_features matches eager bitwise under aot_eager across a clean graph break
def run_score_from_features(m, a):
    return score_mod.score_from_features(m * 1.1, a * 0.9).clipped * 0.5

m_e = torch.tensor([12.5, 4.0], dtype=torch.float64, requires_grad=True)
a_e = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
ys_e = run_score_from_features(m_e, a_e)
gm_e, ga_e = torch.autograd.grad(ys_e.sum(), (m_e, a_e))

m_c = m_e.detach().clone().requires_grad_(True)
a_c = a_e.detach().clone().requires_grad_(True)
ys_c = torch.compile(run_score_from_features, backend="aot_eager")(m_c, a_c)
gm_c, ga_c = torch.autograd.grad(ys_c.sum(), (m_c, a_c))
assert same_bits(ys_e, ys_c), "score_from_features: elementwise forward mismatch vs eager"
assert bool(((ys_c > 0.0) & (ys_c < 50.0)).all()), f"expected interior scaled scores, got {ys_c}"
assert same_bits(gm_e, gm_c) and same_bits(ga_e, ga_c), "score_from_features: backward mismatch vs eager"
assert bool((gm_c != 0).all() and (ga_c != 0).all()), f"expected nonzero gradients, got {gm_c}, {ga_c}"
assert bool(torch.isfinite(ys_c).all() and torch.isfinite(gm_c).all() and torch.isfinite(ga_c).all())

# 1c. Exactly one clean graph break across reset()
for _ in range(2):
    torch.compiler.reset()
    exp = torch._dynamo.explain(run_two_f_model)(preds, target)
    assert exp.graph_count == 2 and exp.graph_break_count == 1, (
        f"expected 2 graphs and 1 graph break, got {exp.graph_count} / {exp.graph_break_count}"
    )

# 2. Planted negative control: an unguarded traceable function compiles with fullgraph=True
def unguarded_control(x, r):
    return (torch.tanh(x * 0.9) - r).square().mean()

ctrl_compiled = torch.compile(unguarded_control, backend="aot_eager", fullgraph=True)
assert same_bits(ctrl_compiled(preds, target), unguarded_control(preds, target))

# 3. fullgraph=True rejects every disabled entry point naming its own boundary
mod_f = torch.tensor([12.5, 4.0], dtype=torch.float64)
adb_f = torch.tensor([0.2, -0.3], dtype=torch.float64)
for name, expected_fn, fn, a, b in [
    ("two_f_model", "two_f_model", lambda x, r: twof.two_f_model(outer_preprocess(x), r), preds, target),
    ("two_f_model_details", "two_f_model_details", lambda x, r: twof.two_f_model_details(reference=r, degraded=outer_preprocess(x)).clipped, preds, target),
    ("straight_through", "two_f_model_details_straight_through", run_straight_through, preds, target),
    ("score_batch", "score_batch", lambda x, r: batch.score_batch(r, (x * 0.5).clamp(-28000.0, 28000.0)).clipped, est_3d, ref_3d),
    ("features_batch", "features_batch", lambda x, r: batch.features_batch(r, (x * 0.5).clamp(-28000.0, 28000.0)).adb_b, est_3d, ref_3d),
    ("score", "score", lambda x, r: waveform.score(r, (x * 0.5).clamp(-28000.0, 28000.0)).clipped, est_2d, ref_2d),
    ("features", "features", lambda x, r: waveform.features(r, (x * 0.5).clamp(-28000.0, 28000.0)).adb_b, est_2d, ref_2d),
    ("score_from_features", "score_from_features", lambda m, a: score_mod.score_from_features(m * 1.1, a * 0.9).clipped, mod_f, adb_f),
]:
    compiled_fg = torch.compile(fn, backend="aot_eager", fullgraph=True)
    try:
        compiled_fg(a, b)
    except torch._dynamo.exc.Unsupported as exc:
        msg = str(exc)
        assert (
            "torch.compiler.disable" in msg
            and _COMPILE_DISABLE_REASON in msg
            and f"<function {expected_fn} at" in msg
        ), f"{name}: expected torch.compiler.disable graph-break naming {expected_fn}, got {exc!r}"
    else:
        raise AssertionError(f"{name}: expected Unsupported under fullgraph=True")

# 4. TwoFModel decorates forward, _run_wrapped_update, and _run_wrapped_compute directly in metric.py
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

    assert same_bits(y_e, y_c)
    assert same_bits(g_e, g_c)
    assert same_bits(m_eager.sum_score, m_comp.sum_score)
    assert same_bits(m_eager.total, m_comp.total)

    m_fg = twof.TwoFModel()
    m_fg.update(preds, target)
    for label, expected_fn, fn in [
        ("forward", "TwoFModel.forward", lambda x, r: m_fg(outer_preprocess(x), r)),
        ("update", "_run_wrapped_update", lambda x, r: (m_fg.update(outer_preprocess(x), r), x.sum())[1]),
        ("compute", "_run_wrapped_compute", lambda x, r: m_fg.compute() + x.sum()),
    ]:
        compiled_fg = torch.compile(fn, backend="aot_eager", fullgraph=True)
        try:
            compiled_fg(preds, target)
        except torch._dynamo.exc.Unsupported as exc:
            msg = str(exc)
            assert (
                "torch.compiler.disable" in msg
                and _COMPILE_DISABLE_REASON in msg
                and f"<function {expected_fn} at" in msg
            ), f"TwoFModel.{label}: expected graph-break naming {expected_fn}, got {exc!r}"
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

    assert same_bits(y_e, y_c), f"inductor {dev} two_f_model forward mismatch"
    assert same_bits(g_e, g_c), f"inductor {dev} two_f_model backward mismatch"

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
        assert same_bits(ym_e, ym_c), f"inductor {dev} TwoFModel forward mismatch"
        assert same_bits(gm_e, gm_c), f"inductor {dev} TwoFModel backward mismatch"
        assert same_bits(m_e.sum_score, m_c.sum_score)
        assert same_bits(m_e.total, m_c.total)
"""


_COMPILED_STEP_SCRIPT = r"""
import importlib.util
from pathlib import Path
import sys
import torch
import torch._dynamo
import torch2fmodel as twof
from torch2fmodel.modulation import _SafePow03 as PLANTED

BACKEND = sys.argv[1]
ROOT = Path(twof.__file__).parent
SCORE = twof.two_f_model
METRIC = twof.TwoFModel if importlib.util.find_spec("torchmetrics") is not None else None
idx = torch.arange(8192, dtype=torch.float32)
target = ((idx // 24) % 2 * 2 - 1) * 0.25
preds = (target * 0.8 + 0.02 * torch.sin(idx * 0.07)).clamp(-0.9, 0.9)

# Count the package's own functions that TorchDynamo compiles. There must be none, except
# "wrapper" and "checked", which only pass their arguments on to a function that stays eager.
compiled = []
def record(code, _new):
    if Path(code.co_filename).parent == ROOT and code.co_name not in ("wrapper", "checked"):
        compiled.append(f"{Path(code.co_filename).name}:{code.co_name}")
torch._dynamo.convert_frame.register_bytecode_hook(record)

def compile_(fn):
    torch._dynamo.reset()
    compiled.clear()
    return torch.compile(fn, backend=BACKEND)

# 1. The whole step inside torch.compile, with backward. On CPU, PyTorch runs our
#    custom backward functions while TorchDynamo is still watching.
def step(x, r):
    loss = SCORE((x * 0.5).clamp(-0.875, 0.875), r).sum() * 0.5
    loss.backward()
    return loss.detach()

def run(fn):
    x = preds.detach().clone().requires_grad_(True)
    return fn(x, target), x.grad

loss_e, grad_e = run(step)
loss_c, grad_c = run(compile_(step))
assert not compiled, f"TorchDynamo compiled our code in a compiled step: {compiled}"
assert same_bits(loss_e, loss_c) and same_bits(grad_e, grad_c), "compiled step differs from eager"
assert bool(torch.isfinite(grad_c).all() and grad_c.any())

# 2. The scorer passed straight to torch.compile. Following it to the undecorated function
#    would trace the scorer, which takes minutes or raises InternalTorchDynamoError.
direct = compile_(SCORE)(preds, target)
assert not compiled, f"TorchDynamo compiled the scorer: {compiled}"
assert same_bits(direct, SCORE(preds, target))

# 3. A metric's bound method. Older PyTorch lost self here.
if METRIC is not None:
    m = METRIC()
    value = compile_(m.forward)(preds, target)
    assert not compiled and same_bits(value, METRIC()(preds, target)) and int(m.total) == 1

# 4. Metric state written inside a compiled step. With mode="reduce-overhead" on CUDA,
#    PyTorch reuses the memory of a compiled graph's outputs, so state must come from eager code.
if METRIC is not None:
    other = METRIC()
    other.update(preds, target)
    def reset_and_merge(x, r):
        m.reset()
        m.update(x, r)
        m.merge_state(other)
        m.unsync(should_unsync=False)
        return m.compute()
    value = compile_(reset_and_merge)(preds, target)
    assert not compiled, f"TorchDynamo compiled our metric: {compiled}"
    assert same_bits(value, other.compute()) and int(m.total) == 2

# Planted mistake: one backward function without the decorator. The count must see it.
orig = PLANTED.backward
PLANTED.backward = staticmethod(orig.__wrapped__)
try:
    run(compile_(step))
finally:
    PLANTED.backward = staticmethod(orig)
assert any(name.endswith(":backward") for name in compiled), "the count misses a compiled backward function"
"""


# Before PyTorch 2.12 a compiled jacrev or vjp over our score could return zeros. We refuse
# such a call there, and later releases must give the eager gradient.
_COMPILED_JACOBIAN_SCRIPT = r"""
import torch
import torch._dynamo
import torch2fmodel as twof
from torch2fmodel import _compile as guard

idx = torch.arange(5120, dtype=torch.float32)
target = ((idx // 24) % 2 * 2 - 1) * 0.25
preds = (target * 0.8 + 0.02 * torch.sin(idx * 0.07)).clamp(-0.9, 0.9)

def score(x):
    return twof.two_f_model(x, target)

def more(x):
    # Arithmetic after the score is what exposed PyTorch's zeros.
    return 3 - score(x) * 2 + x.square().mean()

def model_then_score(x):
    return score((x * 0.9).clamp(-0.875, 0.875))

def vjp(f):
    def pullback(x):
        value, pull = torch.func.vjp(f, x)
        return pull(torch.ones_like(value))[0]
    return pullback

def inside(f):
    jacobian = torch.func.jacrev(f)
    return lambda x: jacobian(x) + 0

def backward(f):
    def step(x):
        x = x.detach().requires_grad_()
        f(x).backward()
        return x.grad
    return step

def compiled(f):
    torch._dynamo.reset()
    return torch.compile(f, backend="aot_eager")

def check(name, got, want):
    assert want.any(), f"{name}: eager result is zero"
    assert torch.allclose(got, want, rtol=1e-6, atol=0), f"{name}: differs from eager, max {got.abs().max()}"

def refused(f):
    try:
        compiled(f)(preds)
    except RuntimeError as error:
        assert "zero gradient" in str(error) and "torch2fmodel" in str(error), error
        return True
    return False

affected = torch.torch_version.TorchVersion(torch.__version__) < "2.12"
assert guard._LOSES_PULLBACK == affected
lossy = [(f"{t.__name__} of {f.__name__}", t(f))
         for t in (torch.func.jacrev, vjp, inside) for f in (score, model_then_score, more)]

# 1. The right gradient, or an error. Never zeros.
for name, eager in lossy:
    want = eager(preds)
    if affected:
        assert refused(eager), f"{name}: expected an error on PyTorch {torch.__version__}"
    else:
        check(name, compiled(eager)(preds), want)

# 2. After an error, torch._dynamo.reset() leaves a compiled jacrev without our score right.
square = torch.func.jacrev(lambda a: a**2)
seven = torch.linspace(0.5, 1.5, 7)
check("a later jacrev", compiled(square)(seven), square(seven))

# 3. We refuse nothing else, even where the check is on. We turn it on for every release, so that
#    this also tests how we recognize the call on the release that runs here.
guard._LOSES_PULLBACK = True
for name, eager in lossy:
    eager(preds)
    assert refused(eager), f"{name}: the check does not recognize a compiled call"
mapped = lambda x: torch.func.vmap(lambda c: c * torch.func.jacrev(more)(x))(torch.ones(2))
mapped(preds)
assert refused(mapped), "jacrev under vmap: the check does not recognize a compiled call"
for transform in (torch.func.grad, backward):
    for f in (score, more):
        check(f"{transform.__name__} of {f.__name__}", compiled(transform(f))(preds), transform(f)(preds))
hessian = torch.func.hessian(lambda t: more(preds * t[0] + 0.01 * torch.cos(idx * 0.11) * t[1]))
check("hessian", compiled(hessian)(torch.tensor([1.0, 0.5])), hessian(torch.tensor([1.0, 0.5])))
eager = torch.func.jacrev(more)
uncompiled = torch.compiler.disable(eager)
check("an uncompiled jacrev in a compiled function", compiled(lambda x: uncompiled(x) * 1)(preds), eager(preds))

# 4. Planted mistake: without the check, an affected release returns zeros.
guard._LOSES_PULLBACK = False
got = compiled(eager)(preds)
if affected:
    assert not got.any(), "PyTorch no longer returns zeros here, so the check may be too broad"
else:
    check("jacrev without the check", got, eager(preds))
"""


# Inside a compiled torch.func transform PyTorch differentiates the forward of a custom
# autograd.Function and ignores its jvp and backward. Data-dependent checks in the stage
# functions keep our Functions out of the compiled graph.
_COMPILED_STAGE_TRANSFORMS_SCRIPT = r"""
import torch
from torch.func import grad, jacfwd, jvp
from torch2fmodel.modulation import mcgill_modulation
from torch2fmodel.reducers import adb_b

# Control: before PyTorch 2.16 the compiled transform loses the derivative of a Function that it traces.
class Frozen(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(x):
        return x.detach().log10()

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def jvp(ctx, dx):
        return dx

def push(x):
    return jvp(Frozen.apply, (x,), (torch.ones_like(x),))[1]

x = torch.tensor([2.0], dtype=torch.float64)
assert push(x).item() != 0
lost = torch.torch_version.TorchVersion(torch.__version__) < "2.16"
assert torch.compile(push, backend="eager")(x).item() == (0 if lost else push(x).item())

probability = torch.tensor([0.6, 0.7, 0.8], dtype=torch.float64)
steps = probability * 2
excitation = torch.full((2, 1, 109), 50.0, dtype=torch.float64)
excitation[:, :, 5] = 0  # The forward of es**0.3 has an infinite slope here, and our rule gives 0.
excitation[1, :, 6:] = 80
for stage, point in ((lambda s: adb_b(probability, s), steps),
                     (lambda es: mcgill_modulation(es).modulation.sum(), excitation)):
    for transform in (grad, jacfwd):
        torch.compiler.reset()
        derivative = transform(stage)
        want = derivative(point)
        got = torch.compile(derivative, backend="aot_eager")(point)
        assert want.any() and same_bits(got, want), (want, got)
"""


_DRAFT_EXPORT_FIRST_SCRIPT = r"""
import torch
import torch2fmodel as twof
from torch2fmodel import batch, excitation, power, temporal

generator = torch.Generator().manual_seed(0)
reference = (torch.rand(8192, generator=generator) - 0.5) * 0.5
degraded = reference + (torch.rand(8192, generator=generator) - 0.5) * 0.4

class Score(torch.nn.Module):
    def forward(self, preds, target):
        return twof.two_f_model(preds, target)

tables = (power._calibrated_window_cpu, excitation._excitation_constants_cpu,
          excitation._spread_lower_cpu, excitation._basic_upper_base_cpu,
          temporal._basic_retention_cpu, batch._noise_weight_cpu)
assert not any(table.cache_info().currsize for table in tables)
torch.export.draft_export(Score(), (degraded, reference))
# The export must have filled every table, or the checks below prove nothing.
assert all(table.cache_info().currsize for table in tables), [t.cache_info() for t in tables]

score = twof.two_f_model(degraded, reference)
assert type(score) is torch.Tensor, type(score)
# A leftover fake score leaves a real total at zero without raising.
total = torch.zeros((), dtype=torch.float64)
total += score
assert same_bits(total, score), (total, score)

for table in tables:
    table.cache_clear()
assert same_bits(score, twof.two_f_model(degraded, reference))
"""


_DRAFT_EXPORT_GRADIENT_SCRIPT = r"""
import torch
import torch2fmodel as twof
from torch.func import grad, jvp

generator = torch.Generator().manual_seed(0)
reference = (torch.rand(8192, generator=generator, dtype=torch.float64) - 0.5) * 0.5
degraded = reference + (torch.rand(8192, generator=generator, dtype=torch.float64) - 0.5) * 0.4
direction = torch.rand(8192, generator=generator, dtype=torch.float64) - 0.5

class Score(torch.nn.Module):
    def forward(self, preds):
        return twof.two_f_model_details(reference=reference, degraded=preds).raw

# The ADB term must contribute, or losing its derivative would not show.
assert twof.two_f_model_details(reference=reference, degraded=degraded).adb_b > 0
exported = torch.export.draft_export(Score(), (degraded,)).module()

def backward(fn, x):
    preds = x.clone().requires_grad_()
    return torch.autograd.grad(fn(preds), preds)[0]

def forward(fn, x):
    return jvp(fn, (x,), (direction,))[1]

def second(fn, x):
    preds = x.clone().requires_grad_()
    gradient, = torch.autograd.grad(fn(preds), preds, create_graph=True)
    return torch.autograd.grad((gradient * direction).sum(), preds)[0]

# The second point is not the example the program was exported with.
for x in (degraded, 0.9 * degraded):
    assert same_bits(exported(x), Score()(x))
    for derivative in (backward, lambda fn, x: grad(fn)(x), forward, second):
        want, got = derivative(Score(), x), derivative(exported, x)
        # A captured graph differentiates the forward operations, so only rounding may differ.
        assert want.any() and (got - want).norm() <= 1e-10 * want.norm(), (
            (got - want).norm() / want.norm(), got.norm() / want.norm())
"""


_CHECKPOINT_FIRST_SCRIPT = r"""
from functools import partial
import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
import torch2fmodel as twof

generator = torch.Generator().manual_seed(0)
reference = (torch.rand(8192, generator=generator) - 0.5) * 0.5
degraded = reference + (torch.rand(8192, generator=generator) - 0.5) * 0.4
saved = []

def policy(context, op, *args, **kwargs):
    if str(op) != "aten.pow.Tensor_Tensor":
        return CheckpointPolicy.PREFER_RECOMPUTE
    saved.append(op)
    return CheckpointPolicy.MUST_SAVE

def gradient():
    preds = degraded.clone().requires_grad_()
    checkpoint(twof.two_f_model, preds, reference, use_reentrant=False,
               context_fn=partial(create_selective_checkpoint_contexts, policy)).backward()
    return preds.grad

# The first call builds the constant tables. A table missing from the recomputation
# hands a saved result to the wrong operation, and the gradient is silently zero.
cold = gradient()
warm = gradient()
assert saved
assert warm.any() and same_bits(cold, warm), (cold.abs().sum(), warm.abs().sum())
"""


_COPIED_METRIC_SCRIPT = r"""
import copy
import copyreg
import torch
import torch2fmodel as twof

metric = twof.TwoFModel()
metric.persistent(True)
metric.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})


def compiled_metric_stays_compiled():
    compiled = torch.compile(metric, backend="eager")
    parent = torch.nn.ModuleDict({"metric": compiled})
    assert type(copy.deepcopy(compiled)) is type(compiled), "alone"
    for copied in (copy.deepcopy(parent), torch.optim.swa_utils.AveragedModel(parent).module):
        assert type(copied["metric"]) is type(compiled), "in a parent"
        copied["metric"].reset()
        copied.load_state_dict(parent.state_dict())
        assert (copied["metric"].total.item(), copied["metric"].compute().item()) == (2, 75.0)


def compiled_code_keeps_the_totals_and_the_gradient():
    for transform, expected in ((torch.func.vmap, 1.0), (torch.func.jacrev, 2.0)):
        for make in (copy.deepcopy, twof.TwoFModel.state_dict):
            made = []

            def body(value):
                squared = (value * value).sum()
                made.append(make(metric))
                return squared

            torch._dynamo.reset()
            try:
                result = torch.compile(lambda value: transform(body)(value), backend="aot_eager")(torch.ones(3))
            except RuntimeError as error:  # We refuse a pullback that PyTorch before 2.12 would lose.
                assert "zero gradient" in str(error) and transform is torch.func.jacrev, error
                continue
            assert result.tolist() == [expected] * 3, (transform, make, result)
            assert (made[0]["total"] if isinstance(made[0], dict) else made[0].total).item() == 2


def compiled_code_can_load_a_checkpoint():
    saved = {"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)}
    for backend in ("eager", "aot_eager"):
        for prefix in ("", "metric."):
            loaded = twof.TwoFModel()
            module = torch.nn.ModuleDict({"metric": loaded}) if prefix else loaded

            def step(value):
                module.load_state_dict({prefix + key: value for key, value in saved.items()})
                return value * 2

            torch._dynamo.reset()
            assert torch.compile(step, backend=backend)(torch.ones(2)).tolist() == [2.0, 2.0]
            assert (loaded.total.item(), loaded.compute().item()) == (2, 75.0), (backend, prefix)


class OwnReduce(twof.TwoFModel):
    def __reduce_ex__(self, protocol):
        return copyreg.__newobj__, (type(self),), self.__getstate__()


def compiled_code_inside_functionalize_refuses_a_copy_it_would_get_wrong():
    own = OwnReduce()
    own.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})
    made = []

    def body(value):
        made.append(copy.deepcopy(own))
        return value * 2

    try:
        torch.func.functionalize(torch.compile(body, backend="eager"))(torch.ones(2))
    except RuntimeError as error:
        assert "cannot copy this metric inside torch.func.functionalize" in str(error), error
    else:
        raise AssertionError(f"copied {made[0].total.item()} examples instead of 2")
    assert made == []


import sys
globals()[sys.argv[1]]()
"""


class TestCompileContract(unittest.TestCase):
    def test_import_and_eager_calls_do_not_load_dynamo_or_mutate_warnings(self):
        _run_compile_subprocess(_IMPORT_SPEED_AND_LAZY_DYNAMO_SCRIPT)

    def test_draft_export_before_first_score_leaves_real_tables(self):
        _run_compile_subprocess(_DRAFT_EXPORT_FIRST_SCRIPT)

    def test_draft_export_keeps_the_gradient(self):
        _run_compile_subprocess(_DRAFT_EXPORT_GRADIENT_SCRIPT)

    def test_selective_checkpoint_around_the_first_score_keeps_the_gradient(self):
        _run_compile_subprocess(_CHECKPOINT_FIRST_SCRIPT)

    @unittest.skipIf(sys.version_info >= (3, 14), "torch.jit.trace is not supported on Python 3.14+")
    def test_jit_trace_is_refused(self):
        # A trace records the example's frame selection as constants. Traced on
        # silence, the scorer gave 100 for every later input.
        import torch2fmodel as twof
        from torch2fmodel import experimental

        silent = torch.zeros(5120)
        entries = {
            "two_f_model": twof.two_f_model,
            "two_f_model_details": lambda p, t: twof.two_f_model_details(reference=t, degraded=p).clipped,
            "straight_through": lambda p, t: experimental.two_f_model_details_straight_through(
                reference=t, degraded=p).clipped,
        }
        if _HAS_TORCHMETRICS:
            entries["TwoFModel"] = twof.TwoFModel()
        # PyTorch 2.16 removed the public name. The tracer itself is still there.
        trace = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
        for name, fn in entries.items():
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaisesRegex(RuntimeError, "does not support torch.jit.trace"):
                    trace(fn, (silent, silent), check_trace=False)

    @unittest.skipIf(sys.version_info >= (3, 15), "torch.compile is not supported on Python 3.15+")
    def test_compiled_jacobian_is_right_or_refused(self):
        _run_compile_subprocess(_COMPILED_JACOBIAN_SCRIPT)

    def test_public_entries_carry_compiler_disable_marker(self):
        import torch2fmodel as twof
        from torch2fmodel import batch, experimental, score as score_mod, waveform
        from torch2fmodel._compile import _COMPILE_DISABLE_REASON

        entries = [
            twof.two_f_model,
            twof.two_f_model_details,
            experimental.two_f_model_details_straight_through,
            batch.score_batch,
            batch.features_batch,
            waveform.score,
            waveform.features,
            score_mod.score_from_features,
        ]
        if _HAS_TORCHMETRICS:
            from torch2fmodel import metric as metric_module

            entries.extend(
                [
                    metric_module.TwoFModel.forward,
                    metric_module._run_wrapped_update,
                    metric_module._run_wrapped_compute,
                ]
            )
        for fn in entries:
            self.assertTrue(
                getattr(fn, "_torchdynamo_disable", False),
                f"{fn!r} missing @torch.compiler.disable marker",
            )
            self.assertEqual(
                getattr(fn, "_torchdynamo_disable_msg", None),
                _COMPILE_DISABLE_REASON,
            )
            self.assertTrue(getattr(fn, "_torchdynamo_disable_recursive", False))
            # torch.compile(fn) would follow this attribute and trace the scorer.
            self.assertFalse(hasattr(fn, "_torchdynamo_orig_callable"))
        # observe_gate reads the installed source of the function behind the decorator.
        score_module = sys.modules["torch2fmodel.score"]
        self.assertEqual(
            Path(inspect.getfile(inspect.unwrap(score_mod.score_from_features))).resolve(),
            Path(score_module.__file__).resolve(),
        )

    def test_every_custom_backward_stays_eager(self):
        import torch2fmodel

        for module in pkgutil.iter_modules(torch2fmodel.__path__):
            if module.name != "metric":  # needs torchmetrics and defines no custom function
                importlib.import_module(f"torch2fmodel.{module.name}")
        functions = [f for f in torch.autograd.Function.__subclasses__() if f.__module__.startswith("torch2fmodel.")]
        self.assertGreaterEqual(len(functions), 8)
        for function in functions:
            # A custom function may define vjp instead of backward.
            name = "backward" if "backward" in vars(function) else "vjp"
            self.assertTrue(
                getattr(getattr(function, name), "_torchdynamo_disable", False),
                f"{function.__qualname__}.{name} needs @_compiler_disable",
            )

    @unittest.skipIf(
        sys.version_info >= (3, 15),
        "torch.compile is not supported on Python 3.15+",
    )
    def test_compiled_step_and_scorer_leave_our_code_eager(self):
        _run_compile_subprocess(_COMPILED_STEP_SCRIPT, "aot_eager")

    @unittest.skipIf(
        sys.version_info >= (3, 15),
        "torch.compile is not supported on Python 3.15+",
    )
    def test_aot_eager_fullgraph_and_twofmodel_boundary(self):
        _run_compile_subprocess(_AOT_EAGER_AND_FULLGRAPH_SCRIPT)

    @unittest.skipUnless(_HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    @unittest.skipIf(
        sys.version_info >= (3, 15),
        "torch.compile is not supported on Python 3.15+",
    )
    def test_copied_metric_with_torch_compile(self):
        for check in (
            "compiled_metric_stays_compiled",
            "compiled_code_keeps_the_totals_and_the_gradient",
            "compiled_code_can_load_a_checkpoint",
            "compiled_code_inside_functionalize_refuses_a_copy_it_would_get_wrong",
        ):
            with self.subTest(check):
                _run_compile_subprocess(_COPIED_METRIC_SCRIPT, check)

    @unittest.skipIf(
        sys.version_info >= (3, 15),
        "torch.compile is not supported on Python 3.15+",
    )
    def test_compiled_stage_transforms_match_eager(self):
        _run_compile_subprocess(_COMPILED_STAGE_TRANSFORMS_SCRIPT)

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
        _run_compile_subprocess(_COMPILED_STEP_SCRIPT, "inductor")


if __name__ == "__main__":
    unittest.main()

"""Derivatives of every order through PyTorch's legacy vmap (is_grads_batched, vectorize)."""
import ast
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

import torch2fmodel
from torch2fmodel import two_f_model_details
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.modulation import _SafePow03
from torch2fmodel.reducers import _SafeLog10Mean, _WeightedChannelMean


def _noise(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def _derivatives(function, inputs, cotangents, batched):
    """Differentiate once per entry of batched, by the inputs and all earlier cotangents.

    Each entry says whether one legacy-vmap call or a Python loop runs the rows.
    Row k of every order depends only on row k of the first cotangents.
    """
    variables = [x.detach().requires_grad_() for x in inputs]
    y = function(*variables)
    for order, together in enumerate(batched):
        rows = (torch.diag(_noise(len(cotangents), order)) if order else cotangents).detach().requires_grad_()
        options = dict(retain_graph=True, create_graph=order + 1 < len(batched), allow_unused=True)
        if together:
            grads = torch.autograd.grad(y, variables, rows, is_grads_batched=True, **options)
        else:
            loop = [torch.autograd.grad(y, variables, row, **options) for row in rows]
            grads = [None if g[0] is None else torch.stack(g) for g in zip(*loop, strict=True)]
        variables.append(rows)
        y = sum((g * _noise(g.shape, 20 + i)).flatten(1).sum(1) for i, g in enumerate(grads) if g is not None)
    return grads


def _nested_applies(sources):
    """Find each .apply that a backward or jvp names, directly or through our functions and module-level aliases.

    This reads names only, so an .apply built or passed around at run time can escape it.
    The numerical tests are the real protection.
    """
    functions, starts = {}, []
    for tree in map(ast.parse, sources):
        for node in tree.body:
            for target in node.targets if isinstance(node, ast.Assign) else ():
                if isinstance(target, ast.Name):
                    functions.setdefault(target.id, []).append(node)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                functions.setdefault(node.name, []).append(node)
                if node.name in ("backward", "vjp", "jvp"):
                    starts.append(node)
    found, seen = [], set()
    while starts:
        function = starts.pop()
        if function in seen or getattr(function, "name", None) == "_apply":
            continue
        seen.add(function)
        for node in ast.walk(function):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
            if name == "apply" or isinstance(node, ast.Constant) and node.value == "apply":
                found.append(f"line {node.lineno}: {ast.unparse(node)}")
            starts += functions.get(name, [])
    return found


class BatchedDerivatives(unittest.TestCase):
    def check(self, function, inputs, cotangents, patterns):
        want = _derivatives(function, inputs, cotangents, (False, False, False))
        for batched in patterns:
            with self.subTest(batched=batched):
                try:
                    got = _derivatives(function, inputs, cotangents, batched)
                except RuntimeError as error:
                    # PyTorch may refuse a batched third derivative, but it may not be silently wrong.
                    if not batched[2] or "Batching rule not implemented" not in str(error):
                        raise
                    continue
                self.assertEqual([g is None for g in got], [g is None for g in want])
                for a, b in zip(got, want, strict=True):
                    for row, wanted in zip(a, b, strict=True) if b is not None else ():
                        self.assertTrue(wanted.any())
                        torch.testing.assert_close(row, wanted, rtol=1e-9, atol=1e-9 * wanted.abs().max().item())

    def test_each_function(self):
        x = _noise((2, 6), 1).abs() + 0.1
        w = _noise((2, 6), 2).abs() + 0.1
        w[0, 2] = w[1, 4] = 0
        patterns = list(product((False, True), repeat=3))[1:]
        for name, function, inputs, shape in (
            ("pow", _SafePow03.apply, (x,), (3, 2, 6)),
            ("log10", lambda t: _SafeLog10Mean.apply(t, t.detach() / 7), (x[0],), (3, 6)),
            ("weighted mean", _WeightedChannelMean.apply, (x, w), (3, 2)),
            ("weighted mean, weights only", lambda v: _WeightedChannelMean.apply(x, v), (w,), (3, 2)),
        ):
            with self.subTest(function=name):
                self.check(function, inputs, _noise(shape, 3), patterns)

    def test_a_zero_weight(self):
        # H[i, j] = -((x_i - mean) + (x_j - mean)) / total**2 = [[4, 2], [2, 0]]
        w = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
        mean = _WeightedChannelMean.apply(torch.tensor([1.0, 3.0], dtype=torch.float64), w)
        one = torch.ones(1, dtype=torch.float64)
        first, = torch.autograd.grad(mean, w, one, is_grads_batched=True, create_graph=True)
        second, = torch.autograd.grad(first.sum(), w)
        self.assertEqual(second.tolist(), [6.0, 2.0])

    def test_nested_batches(self):
        # is_grads_batched calls this function. Two calls give the cotangents two batch levels.
        from torch._vmap_internals import _vmap

        x = (_noise(3, 1).abs() + 0.1).requires_grad_()
        outer, inner = _noise((2, 3), 2), _noise((4, 3), 3)
        y = _SafePow03.apply(x)

        def first(u, v):
            return torch.autograd.grad(y, x, u * v, create_graph=True)[0]

        got = _vmap(lambda u: _vmap(lambda v: first(u, v))(inner))(outer)
        want = torch.stack([torch.stack([first(u, v) for v in inner]) for u in outer])
        torch.testing.assert_close(got, want, rtol=1e-12, atol=0)
        got, want = (torch.autograd.grad((g * _noise(g.shape, 4)).sum(), x)[0] for g in (got, want))
        torch.testing.assert_close(got, want, rtol=1e-12, atol=0)

    def test_score(self):
        reference = (0.1 * _noise((2, 1, 27 * 1024), 4)).clamp(-1, 1)
        degraded = (0.6 * reference + 0.01 * _noise(reference.shape, 5)).clamp(-1, 1)
        one_score_per_row = torch.eye(3, dtype=torch.float64)[..., None] * _noise((3, 3, 2), 6)
        for scorer in (two_f_model_details, two_f_model_details_straight_through):
            def scores(x):
                out = scorer(reference=reference, degraded=x, channel_dim=1)
                return torch.stack((out.raw, out.adb_b, out.avg_mod_diff_1b))

            with self.subTest(scorer=scorer.__name__):
                self.check(scores, (degraded,), one_score_per_row, [(True, False, False), (False, True, False)])

    def test_a_backward_after_a_batched_forward_mode_jacobian(self):
        # PyTorch refuses create_graph=True here, but the Jacobian stays attached to the graph.
        reference = (0.1 * _noise((2, 1, 27 * 1024), 4)).clamp(-1, 1)
        degraded = (0.6 * reference + 0.01 * _noise(reference.shape, 5)).clamp(-1, 1)
        directions = 0.01 * _noise((3, *reference.shape), 7)
        for name in ("raw", "adb_b", "avg_mod_diff_1b"):
            def score(p):
                x = degraded + torch.einsum("i,ibct->bct", p, directions)
                return getattr(two_f_model_details(reference=reference, degraded=x, channel_dim=1), name)

            with self.subTest(output=name):
                p = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64, requires_grad=True)
                y = score(p)
                want = torch.stack([torch.autograd.grad(row, p, create_graph=True)[0] for row in y])
                got = torch.autograd.functional.jacobian(score, p, vectorize=True, strategy="forward-mode")
                torch.testing.assert_close(got, want, rtol=1e-9, atol=0)
                got, want = (torch.autograd.grad((j * _noise(j.shape, 8)).sum(), p)[0] for j in (got, want))
                torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9 * want.abs().max().item())

    def test_no_backward_calls_apply_directly(self):
        nested = """
class Planted(Function):
    @staticmethod
    def backward(ctx, g):
        return %s
def helper(g):
    first = Other.apply
    return first(g)
alias = Other.apply
"""
        self.assertEqual(len(_nested_applies([nested % "Other.apply(g)"])), 1)
        self.assertEqual(len(_nested_applies([nested % "helper(g)"])), 1)
        self.assertEqual(len(_nested_applies([nested % "alias(g)"])), 1)
        self.assertEqual(len(_nested_applies([nested % 'getattr(Other, "apply")(g)'])), 1)
        self.assertEqual(_nested_applies([nested % "_apply(Other, g)"]), [])
        # A custom vmap rule may call .apply: functorch has already unwrapped its inputs.
        sources = [p.read_text(encoding="utf-8") for p in Path(torch2fmodel.__file__).parent.rglob("*.py")]
        self.assertGreater(sum(source.count("def backward(") for source in sources), 7)
        self.assertEqual(_nested_applies(sources), [], "call reducers._apply(Function, ...) instead")

    def test_scoring_and_first_derivatives_do_not_need_the_private_torch_function(self):
        # Without it the package must still import and score, and only later derivatives are lost.
        script = """
import torch
vars(torch._C._functorch).pop("is_legacy_batchedtensor", None)
from torch2fmodel import two_f_model_details
import test_batched_second_derivative as t
reference = (0.1 * t._noise((2, 1, 40 * 1024), 4)).clamp(-1, 1)
x = (0.6 * reference).requires_grad_()
out = two_f_model_details(reference=reference, degraded=x, channel_dim=1).raw
gradient, = torch.autograd.grad(out.sum(), x, retain_graph=True)
batched, = torch.autograd.grad(out, x, torch.eye(2, dtype=torch.float64), is_grads_batched=True)
assert gradient.any() and gradient.isfinite().all()
torch.testing.assert_close(batched.sum(0), gradient)
try:
    t.BatchedDerivatives().test_each_function()
except (AssertionError, RuntimeError):
    pass
else:
    raise SystemExit("PyTorch no longer needs our workaround: remove it and this test")
"""
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)]))
        run = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()

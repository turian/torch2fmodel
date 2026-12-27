"""Score inside torch.func.functionalize, where PyTorch has no rule for our custom gradients."""
import subprocess
import sys
import unittest
from unittest import mock

import torch
from torch.func import functionalize, grad, jvp, vjp, vmap

from torch2fmodel import TwoFModelDetails, two_f_model, two_f_model_details
from torch2fmodel.batch import features_batch, score_batch
from torch2fmodel.experimental import two_f_model_details_straight_through

WRAPPED = "torch2fmodel cannot score a tensor that torch.func.functionalize"
BACKWARD = "torch2fmodel cannot run a backward pass inside torch.func.functionalize"

FIRST_CALL = """
import sys
import torch
import torch2fmodel

torch.manual_seed(0)
reference = 0.2 * torch.randn(9216, dtype=torch.float64, device=sys.argv[2])
degraded = 0.8 * reference
score = getattr(torch2fmodel, sys.argv[1])
call = lambda: score(degraded=degraded, reference=reference).clipped if "details" in sys.argv[1] else score(degraded, reference)
one = torch.ones((), device=sys.argv[2])
inside = torch.func.functionalize(lambda y: y * call())(one)
assert torch.equal(inside, call()) and 0 < inside < 100, inside
"""


def _tensors(value):
    """All tensors in nested results, whose coverage report is a second tuple."""
    return [value] if isinstance(value, torch.Tensor) else [t for item in value for t in _tensors(item)]


def _through(f, one, transform):
    """Differentiate or map y times a score, which gives the score."""
    if transform is grad:
        return grad(f)(one)
    if transform is vjp:
        return vjp(f, one)[1](one)[0]
    if transform is jvp:
        return jvp(f, (one,), (one,))[1]
    return vmap(f)(one[None])[0]


class Functionalize(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        # The second clip is silent, so it retains no frame. The first has more than the
        # 24 active frames that AvgModDiff1B needs.
        reference = 0.2 * torch.randn(2, 30 * 1024, generator=generator, dtype=torch.float64)
        noise = 0.02 * torch.randn(2, 30 * 1024, generator=generator, dtype=torch.float64)
        silence = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
        self.reference = (reference * silence).to(self.device)
        self.degraded = ((0.8 * reference + noise) * silence).to(self.device)
        self.one = torch.ones((), dtype=torch.float64, device=self.device)

    def _scorers(self):
        return {
            "two_f_model": two_f_model,
            "details": lambda p, t: two_f_model_details(reference=t, degraded=p),
            "coverage": lambda p, t: two_f_model_details(reference=t, degraded=p, return_coverage=True),
            "straight through": lambda p, t: two_f_model_details_straight_through(reference=t, degraded=p),
        }

    def _gradient(self, run):
        x = self.degraded.clone().requires_grad_()
        return torch.autograd.grad(run(x), x)[0]

    def test_plain_waveforms_score_as_outside(self):
        for name, score in self._scorers().items():
            for remove in ("mutations", "mutations_and_views"):
                with self.subTest(scorer=name, remove=remove):
                    held = []

                    def body(y):
                        held.extend(_tensors(score(self.degraded, self.reference)))
                        return y * 2

                    functionalize(body, remove=remove)(self.one)
                    outside = _tensors(score(self.degraded, self.reference))
                    self.assertEqual(len(held), len(outside))
                    for inside, expected in zip(held, outside):
                        self.assertFalse(torch._C._functorch.is_functorch_wrapped_tensor(inside))
                        self.assertTrue(torch.equal(inside, expected))

    def test_the_batch_functions(self):
        # These take PCM counts. A conversion inside would wrap them.
        reference = (self.reference * 32768).round().clamp(-32768, 32767).short()[:, None]
        degraded = (self.degraded * 32768).clamp(-32768, 32767)[:, None]
        for score in (score_batch, features_batch):
            with self.subTest(score.__name__):
                held = []
                functionalize(lambda y: (held.extend(score(reference, degraded)), y * 2)[1])(self.one)
                for inside, expected in zip(held, score(reference, degraded), strict=True):
                    self.assertFalse(torch._C._functorch.is_functorch_wrapped_tensor(inside))
                    self.assertTrue(torch.equal(inside, expected))
                with self.assertRaisesRegex(RuntimeError, WRAPPED):
                    functionalize(lambda x: score(reference, x)[0])(degraded)

    def test_a_first_call_scores_as_outside(self):
        # It builds our tables, so it needs a process of its own.
        for name in ("two_f_model", "two_f_model_details"):
            with self.subTest(name):
                result = subprocess.run([sys.executable, "-c", FIRST_CALL, name, self.device],
                                        capture_output=True, text=True, timeout=300)
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_nested_transforms_of_another_variable(self):
        expected = two_f_model(self.degraded, self.reference).sum()

        def scaled(y):
            return y * two_f_model(self.degraded, self.reference).sum()

        for transform in (grad, vjp, jvp, vmap):
            with self.subTest(transform=transform.__name__):
                inner = functionalize(lambda y: _through(scaled, y, transform))(self.one)
                outer = _through(functionalize(scaled), self.one, transform)
                self.assertTrue(torch.equal(inner, expected) and torch.equal(outer, expected))

    def test_gradient_outside_of_a_score_inside(self):
        def raw(x):
            return two_f_model_details(reference=self.reference, degraded=x).raw.sum()

        expected = self._gradient(raw)
        self.assertTrue(expected[0].any())
        for transform in (functionalize, lambda f: grad(functionalize(f)), lambda f: functionalize(grad(f))):
            actual = self._gradient(lambda x: transform(lambda y: y * raw(x))(self.one))
            self.assertTrue(torch.equal(actual, expected))

    def test_missing_scores_become_nan(self):
        def marked(x):
            return two_f_model_details(reference=self.reference, degraded=x).score_or_nan

        def inside(x):
            return functionalize(lambda y: y * marked(x))(self.one)

        def equal(a, b):
            return torch.equal(a.nan_to_num(-1), b.nan_to_num(-1))

        self.assertEqual(inside(self.degraded).isnan().tolist(), [False, True])
        self.assertTrue(equal(inside(self.degraded), marked(self.degraded)))
        actual, expected = (self._gradient(lambda x: run(x).sum()) for run in (inside, marked))
        self.assertTrue(expected[1].isnan().all() and expected[0].any())
        self.assertTrue(equal(actual, expected))

    def test_wrapped_waveforms_are_refused(self):
        p, t = self.degraded, self.reference
        for name, score in self._scorers().items():
            def total(p, t):
                return _tensors(score(p, t))[0].sum()

            calls = {
                "both": lambda: functionalize(total)(p, t),
                "estimate": lambda: functionalize(lambda x: total(x, t))(p),
                "reference": lambda: functionalize(lambda x: total(p, x))(t),
                "grad outside": lambda: grad(functionalize(lambda x: total(x, t)))(p),
                "grad inside": lambda: functionalize(grad(lambda x: total(x, t)))(p),
                "wrapped by grad only": lambda: grad(
                    lambda x: functionalize(lambda y: y * total(x, t))(self.one))(p),
            }
            for kind, call in calls.items():
                with self.subTest(scorer=name, wrapped=kind), self.assertRaisesRegex(RuntimeError, WRAPPED):
                    call()

    def test_mapped_waveforms_keep_their_own_error(self):
        def score(x):
            return two_f_model(x, self.reference[0])

        for call in (
            lambda: functionalize(vmap(score))(self.degraded),
            lambda: vmap(functionalize(score))(self.degraded),
            lambda: functionalize(lambda y: y * vmap(score)(self.degraded))(self.one),
        ):
            with self.assertRaisesRegex(RuntimeError, "does not support torch.func.vmap"):
                call()

    def test_backward_inside_is_refused(self):
        x = self.degraded.clone().requires_grad_()
        scores = two_f_model(x, self.reference)

        def backward(y, create_graph=False):
            return torch.autograd.grad(scores[0], x, y, retain_graph=True, create_graph=create_graph)[0]

        gradient = backward(self.one, create_graph=True)
        for call in (
            backward,
            lambda y: backward(y, create_graph=True),
            lambda y: y * torch.autograd.grad(two_f_model(x, self.reference)[0], x)[0],
            lambda y: torch.autograd.grad(gradient.square().sum(), x, y, retain_graph=True)[0],
        ):
            with self.assertRaisesRegex(RuntimeError, BACKWARD):
                functionalize(call)(self.one)
        # The refusal leaves the graph usable outside.
        self.assertTrue(torch.equal(backward(self.one), gradient))


class _MeanScore(torch.nn.Module):
    """Read score_or_nan of details that hold these scores."""

    def forward(self, clipped, active):
        clipped = clipped * 1
        details = TwoFModelDetails(clipped, clipped, clipped, clipped, active.long(), active)
        return details.score_or_nan.nanmean()


@unittest.skipIf(sys.version_info >= (3, 15), "torch.compile is not supported on Python 3.15+")
class Compiled(unittest.TestCase):
    """Compiled and exported code that reads score_or_nan, with and without functionalize."""

    def setUp(self):
        self.arguments = torch.tensor([60.0, 100.0], dtype=torch.float64), torch.tensor([True, False])
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)

    @unittest.skipIf(torch.torch_version.TorchVersion(torch.__version__) < "2.11",
                     "older releases cannot trace our custom gradient")
    def test_a_full_graph_reads_scores(self):
        compiled = torch.compile(_MeanScore(), backend="eager", fullgraph=True)
        self.assertEqual(compiled(*self.arguments).item(), 60)
        exported = torch.export.export(_MeanScore(), self.arguments, strict=True).module()
        self.assertEqual(exported(*self.arguments).item(), 60)

    def test_a_compiled_read_works_inside_grad_of_functionalize(self):
        # A check that finds functionalize from traced code would refuse this read.
        compiled = torch.compile(_MeanScore(), backend="eager")
        value = grad(functionalize(lambda y: y * compiled(*self.arguments)))(torch.ones((), dtype=torch.float64))
        self.assertEqual(value.item(), 60)

    def test_wrapped_waveforms_are_refused_around_compiled_code(self):
        generator = torch.Generator().manual_seed(0)
        reference = 0.2 * torch.randn(9216, generator=generator, dtype=torch.float64)

        def score(x):
            return two_f_model(x, reference) * 2

        # PyTorch 2.13 fails on this call itself.
        with self.assertRaises((RuntimeError, AssertionError)):
            torch.compile(lambda x: functionalize(score)(x), backend="eager")(0.8 * reference)

        def details(x):
            return two_f_model_details(reference=reference, degraded=x).score_or_nan * 2

        class Inside(torch.nn.Module):
            def __init__(self, scorer):
                super().__init__()
                self.scorer = scorer

            def forward(self, x):
                return functionalize(self.scorer)(x)

        x = 0.8 * reference
        for scorer in (score, details):
            with self.subTest(scorer=scorer.__name__, export=True), self.assertRaisesRegex(RuntimeError, WRAPPED):
                torch.export.export(Inside(scorer), (x,), strict=False)
            for backend in ("eager", "aot_eager"):
                torch.compiler.reset()
                compiled = torch.compile(scorer, backend=backend)
                calls = {
                    "functionalize of compiled": functionalize(compiled),
                    "grad of functionalize of compiled": grad(functionalize(lambda x: compiled(x).sum())),
                    "compiled grad of functionalize": torch.compile(
                        lambda x: grad(functionalize(lambda x: scorer(x).sum()))(x), backend=backend),
                }
                for name, call in calls.items():
                    with self.subTest(scorer=scorer.__name__, backend=backend, call=name):
                        with self.assertRaisesRegex(RuntimeError, WRAPPED):
                            call(x)
        # Non-strict export runs us eagerly with this flag set.
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            with self.assertRaisesRegex(RuntimeError, WRAPPED):
                functionalize(score)(0.8 * reference)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FunctionalizeOnCuda(Functionalize):
    device = "cuda"


if __name__ == "__main__":
    unittest.main()

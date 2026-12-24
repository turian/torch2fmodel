"""torch.func.vmap over waveforms is refused, with or without PyTorch's private helpers."""
from functools import partial
from pathlib import Path
import subprocess
import sys
import unittest

import torch

import torch2fmodel as twof
from torch2fmodel.batch import features_batch, score_batch
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.waveform import features, score

HELPERS = ("is_functorch_wrapped_tensor", "is_batchedtensor", "get_unwrapped")
PACKAGE = r"torch2fmodel does not support torch\.func\.vmap.*two_f_model_details"
PYTORCH = "data-dependent control flow"


def _details(scorer, reference, degraded):
    return tuple(scorer(reference=reference, degraded=degraded))


# Each takes (reference, degraded) and returns a tuple of tensors.
NORMALIZED = {
    "two_f_model": lambda r, d: (twof.two_f_model(d, r),),
    "two_f_model_details": partial(_details, twof.two_f_model_details),
    "straight_through": partial(_details, two_f_model_details_straight_through),
}
PCM = {"score_batch": score_batch, "features_batch": features_batch, "score": score, "features": features}


def _cases():
    """Yield each entry point with one unmapped pair, for each input type it accepts."""
    time = torch.arange(30 * 1024, dtype=torch.float64) / 48_000
    reference = 0.25 * torch.sin(2 * torch.pi * 440 * time)
    degraded = 0.8 * reference + 0.02 * torch.sin(2 * torch.pi * 2200 * time)
    for name, call in NORMALIZED.items():
        yield name, call, reference, degraded
    counts = (reference * 32768).round()[None], (degraded * 32768).round()[None]
    for name, call in PCM.items():
        r, d = (x[None] if name.endswith("_batch") else x for x in counts)
        for label, quiet in (("", 1), (", silent reference", 0)):
            yield f"{name}, int16{label}", call, (r * quiet).short(), d.short()
            yield f"{name}, float64{label}", call, (r * quiet).short(), d


def _mapped(reference, degraded):
    """Yield calls that map either waveform, both, or one inside an outer vmap."""
    for size in (1, 2):
        r, d = (torch.stack([x] * size) for x in (reference, degraded))
        yield f"degraded, {size}", lambda f: torch.func.vmap(lambda y: f(reference, y))(d)
        yield f"reference, {size}", lambda f: torch.func.vmap(lambda x: f(x, degraded))(r)
        yield f"both, {size}", lambda f: torch.func.vmap(f)(r, d)
        yield f"outer, {size}", lambda f: torch.func.vmap(
            lambda y: torch.func.vmap(lambda w: tuple(w * v for v in f(reference, y)))(torch.ones(2)))(d)


def _per_example_gradient(call, reference, degraded):
    gradient = torch.func.grad(lambda y: call(reference, y)[0].sum())
    return torch.func.vmap(gradient)(torch.stack([degraded, degraded]))


class VmapRefusal(unittest.TestCase):
    def test_every_entry_point_gives_the_package_message(self):
        for name, call, reference, degraded in _cases():
            for mapping, run in _mapped(reference, degraded):
                with self.subTest(name, mapping=mapping), self.assertRaisesRegex(RuntimeError, PACKAGE):
                    run(call)
            if degraded.is_floating_point():
                with self.subTest(name, mapping="grad"), self.assertRaisesRegex(RuntimeError, PACKAGE):
                    _per_example_gradient(call, reference, degraded)

    def test_the_message_comes_before_shape_device_and_type_errors(self):
        for name, call, reference, degraded in _cases():
            bad = {
                "shape": degraded[..., :-1],
                "device": degraded.to("meta"),
                "type": degraded.to(torch.complex64),
            }
            for problem, other in bad.items():
                with self.subTest(name, problem=problem):
                    # The same mismatch without vmap keeps its own error.
                    with self.assertRaises((TypeError, ValueError)):
                        call(reference, other)
                    with self.assertRaisesRegex(RuntimeError, PACKAGE):
                        torch.func.vmap(lambda r: call(r, other))(reference[None])
                    with self.assertRaisesRegex(RuntimeError, PACKAGE):
                        torch.func.vmap(lambda y: call(reference, y))(other[None])

    def test_scoring_and_refusal_survive_missing_private_torch_functions(self):
        for missing in (*((name,) for name in HELPERS), HELPERS):
            with self.subTest(missing=missing):
                # A fresh process, because the package looks these up when it is imported.
                script = (
                    f"import sys, torch\nsys.path[:0] = {[str(Path(__file__).parent), *sys.path]!r}\n"
                    f"for name in {missing!r}: delattr(torch._C._functorch, name)\n"
                    f"import test_vmap\ntest_vmap._check_without({missing!r})\n"
                )
                run = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("checked", run.stdout)


def _check_without(missing):
    """Score normally, then map every entry point, in a process that lacks these helpers."""
    assert not any(hasattr(torch._C._functorch, name) for name in missing)
    case = unittest.TestCase()
    whole = set(missing) == set(HELPERS)
    refusals = 0
    for name, call, reference, degraded in _cases():
        want = call(reference, degraded)
        if degraded.is_floating_point():
            x = degraded.clone().requires_grad_()
            slope, = torch.autograd.grad(call(reference, x)[0].sum(), x)
            assert slope.isfinite().all(), name
            assert "silent" in name or slope.any(), name
            with case.assertRaisesRegex(RuntimeError, f"{PACKAGE}|{PYTORCH}"):
                _per_example_gradient(call, reference, degraded)
        for mapping, run in _mapped(reference, degraded):
            try:
                got = run(call)
            except RuntimeError as error:
                case.assertRegex(str(error), PYTORCH if whole else f"{PACKAGE}|{PYTORCH}")
                refusals += 1
            else:
                # Nothing depends on the samples here, so an answer is allowed if it is right.
                assert "silent" in name, (name, mapping)
                for g, w in zip(got, want, strict=True):
                    assert torch.equal(g, w.expand_as(g)), (name, mapping)
                print("answered", name, mapping)
    print("checked", refusals)


if __name__ == "__main__":
    unittest.main()

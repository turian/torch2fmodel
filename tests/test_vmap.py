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

    def test_the_message_comes_before_errors_about_the_waveforms(self):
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

    def test_silent_short_and_empty_audio_is_refused_too(self):
        for name, call, reference, degraded in _cases():
            audio = {"silent": (reference * 0, degraded * 0)}
            audio.update((n, (reference[..., :n], degraded[..., :n])) for n in (0, 100))
            for kind, pair in audio.items():
                for mapping, run in _mapped(*pair):
                    with self.subTest(name, audio=kind, mapping=mapping):
                        with self.assertRaisesRegex(RuntimeError, PACKAGE):
                            run(call)

    def test_scoring_and_refusal_survive_missing_private_torch_functions(self):
        for missing in (*((name,) for name in HELPERS), HELPERS, None):
            with self.subTest(missing=missing):
                # A fresh process, because the package looks these up when it is imported.
                script = (
                    f"import sys, torch\nsys.path[:0] = {[str(Path(__file__).parent), *sys.path]!r}\n"
                    "private = torch._C._functorch\n"
                    f"owner, names = (private, {missing!r}) if {missing!r} else (torch._C, ['_functorch'])\n"
                    "removed = {name: getattr(owner, name) for name in names}\n"
                    "for name in names: delattr(owner, name)\n"
                    "import test_vmap\ntest_vmap._check_without(owner, removed)\n"
                )
                run = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("checked", run.stdout)


def _check_without(owner, removed):
    """Score, differentiate and map every entry point after an import without these attributes."""
    case = unittest.TestCase()
    cases = list(_cases())
    want, slopes = [], []
    for name, call, reference, degraded in cases:
        want.append(call(reference, degraded))
        slopes.append(None)
        if degraded.is_floating_point():
            x = degraded.clone().requires_grad_()
            slopes[-1], = torch.autograd.grad(call(reference, x)[0].sum(), x)
            assert slopes[-1].isfinite().all(), name
            assert "silent" in name or slopes[-1].any(), name
    assert not any(hasattr(owner, name) for name in removed)

    def restore():
        # PyTorch's own transforms use these. The package keeps what it found at import.
        for name, value in removed.items():
            setattr(owner, name, value)

    whole = "_functorch" in removed
    if whole:
        restore()
    expected = PYTORCH if whole or set(removed) == set(HELPERS) else f"{PACKAGE}|{PYTORCH}"
    refusals = 0
    for (name, call, reference, degraded), answer in zip(cases, want, strict=True):
        if degraded.is_floating_point():
            with case.assertRaisesRegex(RuntimeError, expected):
                _per_example_gradient(call, reference, degraded)
        for mapping, run in _mapped(reference, degraded):
            try:
                got = run(call)
            except RuntimeError as error:
                case.assertRegex(str(error), expected)
                refusals += 1
            else:
                # Nothing depends on the samples here, so an answer is allowed if it is right.
                assert "silent" in name, (name, mapping)
                for g, w in zip(got, answer, strict=True):
                    assert torch.equal(g, w.expand_as(g)), (name, mapping)
                print("answered", name, mapping)
    restore()
    for (name, call, reference, degraded), slope in zip(cases, slopes, strict=True):
        if slope is not None:
            got = torch.func.grad(lambda y: call(reference, y)[0].sum())(degraded)
            torch.testing.assert_close(got, slope, msg=name)
    print("checked", refusals)


if __name__ == "__main__":
    unittest.main()

"""Check that no Modal launcher passes after Ctrl-C, against a stand-in for Modal."""
from argparse import Namespace
import contextlib
import hashlib
import importlib.util
import io
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
SHA = "c" * 40


def _load(path):
    spec = importlib.util.spec_from_file_location(f"{Path(path).stem}_launcher", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wheel = _load("experiments/cuda/modal_wheel.py")
with patch.dict(sys.modules, modal_wheel=wheel):
    stress = _load("experiments/cuda/modal_stress.py")
isolation = _load("experiments/cuda/modal_isolation.py")
pypi = _load("experiments/cuda/pypi_check.py")
fuzz = _load("experiments/octave-fuzz/modal_fuzz.py")
cuda_audit = _load("tools/cuda_audit.py")
multigpu = _load("tools/multigpu_audit.py")


class App:
    app_id = "ap"

    @contextlib.contextmanager
    def run(self):
        # modal 1.7.0 swallows Ctrl-C: runner.py, _run_app, `except KeyboardInterrupt`.
        try:
            yield
        except KeyboardInterrupt:
            pass


def _interrupted():
    yield "line\n"
    raise KeyboardInterrupt


def _modal(stdout, code=0):
    modal = MagicMock(__version__="1.7.0", App=lambda name: App(), enable_output=contextlib.nullcontext)
    process = modal.Sandbox.create.return_value.exec.return_value
    process.stdout, process.stderr, process.wait.return_value = stdout, [], code
    return modal


def _isolation(tmp):
    archive = tmp / "w.whl"
    archive.touch()
    (tmp / "stage").mkdir()
    with patch.object(isolation.subprocess, "run"):
        return isolation.launch(Namespace(commit=SHA, probe=SHA, wheel=archive, run=True,
                                          sha256=hashlib.sha256(b"").hexdigest()), tmp / "stage")


def _wheel(tmp):
    args = wheel.parse_args(["--wheel", "w.whl", "--sha256", "0", "--commit", SHA])
    return wheel.run_rows(["T4", "L40S"], lambda gpu: wheel.measure(args, tmp))


def _pypi(tmp):
    args = Namespace(version="1", sha256="0", commit=SHA, probe=SHA)
    return wheel.run_rows(["T4", "L40S"], lambda gpu: pypi.measure(args, tmp, "w.whl", gpu))


# Each launcher, and what it returns when its run succeeds.
LAUNCHERS = {
    "modal_stress": (lambda tmp: stress.run_modal(
        Namespace(gpu="none", platform="modal", commit=SHA, harness=SHA, tests=[]), tmp), 0),
    "modal_wheel": (_wheel, True),
    "pypi_check": (_pypi, True),
    "modal_isolation": (_isolation, None),
    "modal_fuzz": (lambda tmp: fuzz.run_modal(fuzz.parse_args([]), tmp, SHA), 0),
    "cuda_audit": (lambda tmp: cuda_audit.modal_run(
        Namespace(gpu="L4", timeout=60, batches=25, commit=SHA), tmp), 0),
    "multigpu_audit": (lambda tmp: multigpu.main(["modal", "--cells", "P0.3"]), 0),
    "ldexp_repro": (lambda tmp: multigpu.main(["ldexp-repro"]), 0),
}


class ModalLauncherTests(unittest.TestCase):
    def _run(self, name, modal):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modal=modal, modal_wheel=wheel), \
                patch.object(multigpu, "_stage_repo", return_value=(SHA, False)), \
                contextlib.redirect_stdout(io.StringIO()):
            return LAUNCHERS[name][0](Path(tmp))

    def test_an_interrupted_run_stops_and_does_not_pass(self):
        for name, early in itertools.product(LAUNCHERS, (False, True)):
            modal = _modal(_interrupted())
            if early:  # Ctrl-C while Modal is still creating the sandbox.
                modal.Sandbox.create.side_effect = KeyboardInterrupt
            with self.subTest(launcher=name, early=early):
                try:
                    outcome = self._run(name, modal)
                except KeyboardInterrupt:
                    outcome = "interrupted"
                self.assertIn(outcome, ("interrupted", 1))
                self.assertEqual(modal.Sandbox.create.call_count, 1)  # No further GPU is rented.
                self.assertEqual(modal.Sandbox.create.return_value.terminate.call_count, int(not early))

    def test_a_successful_run_still_passes(self):
        for name, (_, expected) in LAUNCHERS.items():
            with self.subTest(launcher=name):
                self.assertEqual(self._run(name, _modal(["line\n"])), expected)

    def test_fuzz_launcher_limits_what_the_sandbox_can_use(self):
        modal = _modal([])
        self._run("modal_fuzz", modal)
        options = modal.Sandbox.create.call_args.kwargs
        self.assertEqual((options["cpu"], options["memory"]), ((8, 8), (16384, 16384)))


if __name__ == "__main__":
    unittest.main()

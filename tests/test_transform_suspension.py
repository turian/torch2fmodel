"""A PyTorch that cannot suspend torch.func transforms gets a clear refusal.

We build constant tables and metric state outside any transform. A fresh process
removes the private helper for that, so its table caches start empty.
"""
import subprocess
import sys
import unittest

SCRIPT = """
import torch
from torch._functorch import pyfunctorch
import torch2fmodel
from torch2fmodel.metric import TwoFModel

del pyfunctorch.temporarily_clear_interpreter_stack
time = torch.arange(30 * 1024, dtype=torch.float64) / 48_000
reference = 0.25 * torch.sin(2 * torch.pi * 440 * time)
degraded = 0.8 * reference + 0.02 * torch.sin(2 * torch.pi * 2200 * time)
score = lambda p: torch2fmodel.two_f_model(p, reference).sum()

def attempt(label, run):
    try:
        run()
    except Exception as error:
        print(label, type(error).__name__, str(error).splitlines()[0])
    else:
        print(label, "ok")

def build(x):
    TwoFModel()
    return x.sum()

def same_gradient():
    p = degraded.clone().requires_grad_()
    expected, = torch.autograd.grad(score(p), p)
    actual = torch.func.grad(score)(degraded)
    assert expected.any() and torch.allclose(actual, expected), "wrong gradient"

attempt("cold tables:", lambda: torch.func.grad(score)(degraded))
attempt("metric:", lambda: torch.func.grad(build)(degraded))
attempt("plain:", lambda: score(degraded))
attempt("warm tables:", same_gradient)
"""


class TransformSuspension(unittest.TestCase):
    def test_refuses_and_caches_nothing_from_the_transform(self):
        run = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", SCRIPT], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        print(run.stdout, file=sys.stderr)
        for line, label in zip(lines, ("cold tables:", "metric:")):
            self.assertRegex(line, f"^{label} RuntimeError .*outside torch.func transforms")
        self.assertEqual(lines[2:], ["plain: ok", "warm tables: ok"])

"""A PyTorch that cannot suspend torch.func transforms gets a clear refusal.

We build constant tables and metric state outside any transform. A fresh process
removes the private helper for that, so its table caches start empty.
"""
import subprocess
import sys
import unittest

SCRIPT = """
import sys
import torch
from torch._functorch import pyfunctorch
import torch2fmodel
from torch2fmodel import batch, excitation, power, temporal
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

TABLES = {
    "excitation": lambda: excitation._excitation_constants("cpu"),
    "spread": lambda: excitation._spread_lower(109, "cpu"),
    "upper": lambda: excitation._basic_upper_base("cpu"),
    "window": lambda: power._calibrated_window("cpu"),
    "retention": lambda: temporal._basic_retention(0.03, "cpu"),
    "noise": lambda: batch._noise_weight("cpu"),
}

def read(table):
    value = table()
    for tensor in value if isinstance(value, tuple) else (value,):
        assert not torch._C._functorch.is_functorch_wrapped_tensor(tensor), "cached a transform wrapper"
        tensor.numpy()

CACHES = (excitation._excitation_constants_cpu, excitation._spread_lower_cpu, excitation._basic_upper_base_cpu,
          power._calibrated_window_cpu, temporal._basic_retention_cpu, batch._noise_weight_cpu)
print("cached at import:", [c.cache_info().currsize for c in CACHES], file=sys.stderr)

for name, table in TABLES.items():
    for cache in CACHES:
        cache.cache_clear()
    attempt(name + " under grad:", lambda: torch.func.grad(lambda x: (table(), x.sum())[1])(degraded))
    attempt(name + " after:", lambda: read(table))
for cache in CACHES:
    cache.cache_clear()
torch.func.grad(lambda x: (excitation._excitation_constants("cpu"), power._calibrated_window("cpu"), x.sum())[2])(degraded)
def probe(label, run):
    try:
        print(label, run(), file=sys.stderr)
    except Exception as error:
        print(label, type(error).__name__, str(error).splitlines()[0], file=sys.stderr)
probe("later plain score:", lambda: score(degraded).item())
probe("later gradient norm:", lambda: torch.func.grad(score)(degraded).norm().item())
for cache in CACHES:
    cache.cache_clear()
probe("clean plain score:", lambda: score(degraded).item())
probe("clean gradient norm:", lambda: torch.func.grad(score)(degraded).norm().item())
attempt("metric:", lambda: torch.func.grad(build)(degraded))
for cache in CACHES:
    cache.cache_clear()
attempt("cold score:", same_gradient)
attempt("warm score:", same_gradient)
"""


class TransformSuspension(unittest.TestCase):
    def test_refuses_and_caches_nothing_from_the_transform(self):
        run = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", SCRIPT], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        print(run.stdout, run.stderr, file=sys.stderr)
        tables = ("excitation", "spread", "upper", "window", "retention", "noise")
        for name, refused, after in zip(tables, lines[0:12:2], lines[1:12:2]):
            self.assertRegex(refused, f"^{name} under grad: RuntimeError .*outside torch.func transforms")
            self.assertEqual(after, f"{name} after: ok")
        self.assertRegex(lines[12], "^metric: RuntimeError .*outside torch.func transforms")
        # Scoring builds its tables where PyTorch has already set the transform aside.
        self.assertEqual(lines[13:], ["cold score: ok", "warm score: ok"])

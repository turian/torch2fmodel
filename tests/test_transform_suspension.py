"""A PyTorch that cannot suspend torch.func transforms still scores under them.

A table built inside a transform we cannot suspend holds its wrappers, so we do not
cache it. Metric state outlives the transform, so we refuse to create a metric there.
Each fresh process removes the private helper and goes straight to a transform, with
empty table caches. The metric refusal needs the optional metrics extra.
"""
import importlib.util
import subprocess
import sys
import unittest

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None

PRELUDE = """
import sys
import torch
from torch._functorch import pyfunctorch
import torch2fmodel
from torch2fmodel import batch, excitation, power, temporal

del pyfunctorch.temporarily_clear_interpreter_stack
time = torch.arange(30 * 1024, dtype=torch.float64) / 48_000
reference = 0.25 * torch.sin(2 * torch.pi * 440 * time)
degraded = 0.8 * reference + 0.02 * torch.sin(2 * torch.pi * 2200 * time)
score = lambda p: torch2fmodel.two_f_model(p, reference).sum()
TRANSFORMS = {
    "grad": lambda f: torch.func.grad(f)(degraded),
    "vjp": lambda f: torch.func.vjp(f, degraded)[1](torch.ones((), dtype=torch.float64))[0],
    "jacrev": lambda f: torch.func.jacrev(f)(degraded),
}
transform = TRANSFORMS[sys.argv[1]]
"""

SCORE = PRELUDE + """
TABLES = (
    (excitation._excitation_constants_cpu, ()),
    (excitation._spread_lower_cpu, (109,)),
    (excitation._basic_upper_base_cpu, ()),
    (power._calibrated_window_cpu, ()),
    (temporal._basic_retention_cpu, (0.03,)),
    (batch._noise_weight_cpu, ()),
)

def check_tables():
    for table, args in TABLES:
        value = table(*args)
        for tensor in value if isinstance(value, tuple) else (value,):
            assert not torch._C._functorch.is_functorch_wrapped_tensor(tensor), "cached a transform wrapper"
            assert not tensor.requires_grad, "cached a table that requires grad"

actual = transform(score)
check_tables()
p = degraded.clone().requires_grad_()
expected, = torch.autograd.grad(score(p), p)
assert expected.any() and torch.allclose(actual, expected), "wrong gradient"

for table, args in TABLES:
    for cache, _ in TABLES:
        cache.cache_clear()
    transform(lambda x: (table(*args), x.sum())[1])
    assert table.cache_info().currsize == 0, "cached a table built under the transform"
    check_tables()
print("checked")
"""

METRIC = PRELUDE + """
from torch2fmodel.metric import TwoFModel

def create(x):
    TwoFModel()
    return x.sum()

try:
    transform(create)
except RuntimeError as error:
    assert "outside torch.func transforms" in str(error), error
else:
    raise AssertionError("created a metric under a transform we cannot suspend")
TwoFModel()
print("checked")
"""


class TransformSuspension(unittest.TestCase):
    def check(self, script):
        for transform in ("grad", "vjp", "jacrev"):
            with self.subTest(transform):
                run = subprocess.run(
                    [sys.executable, "-I", "-W", "ignore", "-c", script, transform], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout, "checked\n")

    def test_a_first_call_under_a_transform(self):
        self.check(SCORE)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_no_metric_under_a_transform(self):
        self.check(METRIC)

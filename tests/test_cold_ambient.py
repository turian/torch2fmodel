"""Default dtype and CPU autocast set before the first call must not change a score or a derivative.

Scoring caches constant tables on first use, so each setting runs in a fresh interpreter.
"""
import subprocess
import sys
import unittest

# Arguments: default dtype, autocast dtype or "none", and "plant" or "clean".
CODE = """
import contextlib, hashlib, importlib.util, sys
import torch
default, autocast, plant = sys.argv[1:]
torch.set_default_dtype(getattr(torch, default))
import torch2fmodel
import torch2fmodel.batch

if plant == "plant":  # A table that takes its precision from the default dtype.
    table = torch2fmodel.batch._noise_weight_cpu
    torch2fmodel.batch._noise_weight_cpu = lambda: table().to(torch.get_default_dtype()).double()

def show(name, value):
    value = value.detach().contiguous()
    print(name, value.dtype, hashlib.sha256(bytes(value.view(torch.uint8).tolist())).hexdigest())

g = torch.Generator().manual_seed(544)
shape = (2, 2, 8 * 1024)
target = 0.3 * (2 * torch.rand(shape, generator=g, dtype=torch.float64) - 1)
preds = target + 0.02 * torch.randn(shape, generator=g, dtype=torch.float64)
direction = torch.randn(shape, generator=g, dtype=torch.float64)
target[1] = 0  # No retained frames, so score_or_nan must be NaN.
guard = contextlib.nullcontext() if autocast == "none" else torch.autocast("cpu", dtype=getattr(torch, autocast))
with guard:
    for dtype in (torch.float64, torch.float32):
        reference, delta = target.to(dtype), direction.to(dtype)
        leaf = preds.to(dtype).requires_grad_()
        details = torch2fmodel.two_f_model_details(reference=reference, degraded=leaf, channel_dim=-2)
        assert details.score_or_nan.isnan().tolist() == [False, True], details.score_or_nan
        assert 0 < details.raw[0] < 100, details.raw
        show("raw", details.raw)
        show("score_or_nan", details.score_or_nan[:1])
        (grad,) = torch.autograd.grad(details.raw[0], leaf, create_graph=True)
        assert grad.abs().sum() > 0
        show("grad", grad)
        show("hvp", torch.autograd.grad((grad * delta).sum(), leaf)[0])
        score = lambda x: torch2fmodel.two_f_model(x, reference, channel_dim=-2)
        show("jvp", torch.func.jvp(score, (preds.to(dtype),), (delta,))[1])
        if importlib.util.find_spec("torchmetrics") is not None:
            metric = torch2fmodel.TwoFModel(channel_dim=-2)
            value = metric(leaf, reference)
            show("forward", value)
            show("forward_grad", torch.autograd.grad(value, leaf)[0])
            metric.update(preds.to(dtype), reference)
            show("compute", metric.compute())
"""


def run(default, autocast="none", plant="clean"):
    result = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", CODE, default, autocast, plant],
                            capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise AssertionError(f"{default} {autocast} {plant}: exit {result.returncode}\n{result.stderr[-3000:]}")
    return result.stdout.splitlines()


class ColdAmbientState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = run("float32")

    def test_default_dtype_and_autocast_leave_results_bitwise_unchanged(self):
        for setting in (("float64",), ("float16",), ("bfloat16",), ("float32", "bfloat16"),
                        ("float32", "float16"), ("bfloat16", "bfloat16")):
            with self.subTest(setting=setting):
                self.assertEqual(run(*setting), self.expected)

    def test_control_table_built_in_the_default_dtype_is_caught(self):
        self.assertNotEqual(run("float16", plant="plant"), self.expected)


if __name__ == "__main__":
    unittest.main()

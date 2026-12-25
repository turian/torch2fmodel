"""Check what the compiled Jacobian observer reports for the source tree."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]

# A subprocess, because the fault we observe breaks later compiled calls in its process.
_SCRIPT = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("observer", sys.argv[1])
observer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = observer  # torch._dynamo imports it by name.
spec.loader.exec_module(observer)
print(json.dumps(observer.observe_recipe(sys.stdin.buffer.read())))
"""


@unittest.skipIf(sys.version_info >= (3, 15), "torch.compile is not supported on Python 3.15+")
class CompiledJacobianObserverTest(unittest.TestCase):
    def test_observer_reports_the_gradient_or_the_refusal(self):
        recipe = {
            "schema": "compiled-jacobian-recipe-v1",
            "reference": [(i * 997) % 8001 - 4000 for i in range(4096)],
            "degraded": [(i * 997) % 8001 - 4000 + (i * 331) % 801 - 400 for i in range(4096)],
            "probe": [0.5, 1.5],
            "offset": 100.0,
            "step": 1e-6,
        }
        path = ROOT / "experiments/verification/compiled_jacobian.py"
        run = subprocess.run(
            [sys.executable, "-c", _SCRIPT, str(path)], input=json.dumps(recipe).encode(),
            capture_output=True, cwd=ROOT, timeout=600,
        )
        self.assertEqual(run.returncode, 0, run.stderr.decode())
        observed = json.loads(run.stdout)
        values = {key: [entry["value"] for entry in observed[key] or ()]
                  for key in ("square_before", "compiled", "eager", "square_after", "square_restored")}
        square = [1.0, 0.0, 0.0, 3.0]
        self.assertEqual(values["square_before"], square)
        self.assertEqual(values["square_restored"], square)
        self.assertTrue(any(values["eager"]))
        if torch.torch_version.TorchVersion(torch.__version__) < "2.12":
            self.assertIsNone(observed["compiled"])
            self.assertIn("zero gradient", observed["refusal"])
        else:
            self.assertIsNone(observed["refusal"])
            torch.testing.assert_close(torch.tensor(values["compiled"]), torch.tensor(values["eager"]))
            self.assertEqual(values["square_after"], square)


if __name__ == "__main__":
    unittest.main()

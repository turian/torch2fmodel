"""Fast CLI/JSON contract tests for unpackaged paired-verification observers."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
OBSERVERS_DIR = ROOT / "experiments" / "verification"
HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _load_observer(name: str):
    path = OBSERVERS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_observer_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load observer module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VerificationObserversContractTest(unittest.TestCase):
    def test_autograd_edges_observer_json_contract(self):
        mod = _load_observer("autograd_edges")
        recipe = {
            "schema": "autograd-edges-recipe-v1",
            "cases": [
                {
                    "id": "det-plus-one-ulp",
                    "kind": "detection_pow_perturbation",
                    "ref_value": 100.0,
                    "delta_db": 0.0,
                    "pow_mode": "plus_one_ulp_at_zero",
                    "compute_grads": False,
                },
                {
                    "id": "pow03-small-finite",
                    "kind": "safe_pow03_second_order",
                    "es": 1e-200,
                    "tangent": 1e-100,
                    "grad_out": 1.0,
                },
                {
                    "id": "weighted-mean-const-subnormal",
                    "kind": "weighted_channel_mean_hvp",
                    "modulation": [[2.5, 2.5]],
                    "weights": [[1e-315, 1e-315]],
                    "v_modulation": [[1.0, 1.0]],
                    "v_weights": [[1.0, 1.0]],
                    "warmup_frames": 24,
                    "check_hessian": False,
                },
                {
                    "id": "adb-small-normal-orth",
                    "kind": "adb_b_derivatives",
                    "probability": [0.1, 0.9],
                    "steps": [1.0, 1e-200],
                    "grad_out": 1.0,
                    "tangent": [1.0, 0.0],
                    "include_batch": True,
                    "include_hessian": False,
                },
            ],
        }
        raw = json.dumps(recipe).encode("utf-8")
        obs = mod.observe_recipe(raw)
        encoded = json.dumps(obs, allow_nan=False)
        parsed = json.loads(encoded)

        self.assertEqual(parsed["schema"], "autograd-edges-observation-v1")
        self.assertEqual(len(parsed["recipe_sha256"]), 64)
        self.assertEqual(len(parsed["results"]), 4)
        self.assertIsNone(parsed["results"][0]["error"])
        self.assertEqual(parsed["results"][0]["pc"]["bits"], "0000000000000000")
        self.assertEqual(parsed["results"][1]["functional_hvp"]["kind"], "finite")
        self.assertEqual(parsed["results"][2]["hvp_w"][0][0]["bits"], "0000000000000000")
        self.assertEqual(parsed["results"][3]["functional_hvp"][1]["bits"], "0000000000000000")
        self.assertEqual(parsed["results"][3]["batch"]["functional_hvp"][1]["bits"], "0000000000000000")

        if sys.flags.isolated:
            fake_stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
            fake_stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["autograd_edges.py"]),
                patch.object(sys, "stdin", fake_stdin),
                patch.object(sys, "stdout", fake_stdout),
            ):
                mod.main()
            cli_obs = json.loads(fake_stdout.getvalue())
            self.assertEqual(cli_obs["recipe_sha256"], parsed["recipe_sha256"])

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_metric_state_observer_json_contract(self):
        mod = _load_observer("metric_state")
        recipe = {
            "schema": "metric-state-recipe-v1",
            "cases": [
                {
                    "id": "promote-float16-int32",
                    "persistent": True,
                    "assign": False,
                    "initial_silent_updates": 0,
                    "silent_samples": 4096,
                    "call_pre_load_compute": False,
                    "state_dict": {
                        "sum_score": {"dtype": "float16", "value": 65500.0},
                        "total": {"dtype": "int32", "value": 655},
                    },
                    "run_silent_update": True,
                    "run_merge_state": True,
                },
                {
                    "id": "reject-nan-sum-score",
                    "persistent": True,
                    "assign": False,
                    "initial_silent_updates": 1,
                    "silent_samples": 4096,
                    "call_pre_load_compute": True,
                    "state_dict": {
                        "sum_score": {"dtype": "float32", "value": "nan"},
                        "total": {"dtype": "int64", "value": 1},
                    },
                    "run_silent_update": False,
                    "run_merge_state": False,
                },
            ],
        }
        raw = json.dumps(recipe).encode("utf-8")
        obs = mod.observe_recipe(raw)
        encoded = json.dumps(obs, allow_nan=False)
        parsed = json.loads(encoded)

        self.assertEqual(parsed["schema"], "metric-state-observation-v1")
        self.assertEqual(len(parsed["recipe_sha256"]), 64)
        self.assertEqual(len(parsed["results"]), 2)

        ok_case, bad_case = parsed["results"]
        self.assertIsNone(ok_case["load_error"])
        self.assertEqual(ok_case["post_load"]["sum_score_dtype"], "torch.float64")
        self.assertEqual(ok_case["post_load"]["total_dtype"], "torch.int64")
        self.assertEqual(ok_case["post_update"]["sum_score"]["value"], 65604.0)
        self.assertEqual(ok_case["post_update"]["total"], 656)
        self.assertIsNone(ok_case["merge_state"]["error"])

        self.assertIsNotNone(bad_case["load_error"])
        self.assertEqual(bad_case["load_error"]["type"], "ValueError")
        self.assertEqual(bad_case["post_load"]["sum_score"]["value"], 100.0)
        self.assertEqual(bad_case["post_load"]["total"], 1)

        if sys.flags.isolated:
            fake_stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
            fake_stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["metric_state.py"]),
                patch.object(sys, "stdin", fake_stdin),
                patch.object(sys, "stdout", fake_stdout),
            ):
                mod.main()
            cli_obs = json.loads(fake_stdout.getvalue())
            self.assertEqual(cli_obs["recipe_sha256"], parsed["recipe_sha256"])


if __name__ == "__main__":
    unittest.main()

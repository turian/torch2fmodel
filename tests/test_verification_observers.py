"""Fast CLI/JSON contract tests for unpackaged paired-verification observers."""
from contextlib import nullcontext
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch.distributed as dist


ROOT = Path(__file__).resolve().parents[1]
OBSERVERS_DIR = ROOT / "experiments" / "verification"
HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
_ADB_CASE = {"id": "adb", "kind": "adb_b_derivatives", "probability": [0.1, 0.9, 0.9], "steps": [1.0, 2.0, 4.0],
             "grad_out": 1.0, "tangent": [1.0, 0.0, 1.0], "include_hessian": True}


def _load_observer(name: str):
    path = OBSERVERS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_observer_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load observer module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VerificationObserversContractTest(unittest.TestCase):
    def test_tie_gradient_observer_reads_the_rule_and_moves_the_power(self):
        mod = _load_observer("tie_gradients")
        # 12 full or padded frames. The last ones repeat the reference, up to rounding.
        recipe = {"schema": "tie-gradient-recipe-v1", "samples": 12288, "seeds": [1], "units": 2, "step": 1e-3,
                  "directions": 2, "cases": [{"name": f"{channels} channels", "partials": [[1000, 0.3]], "changed": 1024,
                                              "gain": 0.5, "channels": channels} for channels in (1, 2)]}
        raw = json.dumps(recipe).encode()
        observed = mod.observe_recipe(raw)
        self.assertEqual(observed["recipe_sha256"], hashlib.sha256(raw).hexdigest())
        for channels, case in enumerate(observed["results"], 1):
            # Each of the 12 frames compares two envelopes, two temporal maxima and one pattern pair.
            # The one tile compares the probabilities and the steps of two channels.
            self.assertEqual(case["comparisons"], 12 * 5 + 2 * (channels - 1))
            shift = struct.unpack(">d", bytes.fromhex(case["largest_shift"]))[0]
            self.assertTrue(0 < shift < 2.0**-40)
            self.assertEqual([len(run["gradient"]) for run in case["runs"]], [16 * 12288 * channels] * 2)
            self.assertEqual(len(case["slopes"]), 2)
            self.assertEqual(case["level_signs"], 12 * 109 * channels)
            self.assertEqual([run["level_signs_changed"] for run in case["runs"]], [0, 0])

    def test_window_observer_sees_every_wrapper_run_once(self):
        mod = _load_observer("observe_window")
        request = {"reference": [201] * 1024, "test": [1] * 1024}

        def check(result):
            # Stream, absolute frame, start sample, retained-relative frame, physical count.
            self.assertEqual(result["reads"],
                             [["reference", 0, 0, 0, 1024], ["test", 0, 0, 0, 1024]])
            # Reference then test, one transform of one mono 2048-sample frame each.
            self.assertEqual([len(call["weighted"]) for call in result["calls"]], [1, 1])
            for call in result["calls"]:
                self.assertEqual([len(channel) for channel in call["weighted"][0]], [2048])
            self.assertEqual([len(pair) for pair in result["features"]], [2])

        check(mod.observe(request))
        real_object = mod.patch.object
        for skipped in ("reads", "_frame_power", "rfft", "score_from_features"):
            def selective(target, name, *args, skipped=skipped):
                return nullcontext() if name == skipped else real_object(target, name, *args)

            with self.subTest(skipped=skipped):
                with real_object(mod.patch, "object", selective):
                    result = mod.observe(request)
                with self.assertRaises(AssertionError):
                    check(result)
        check(mod.observe(request))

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

        self.assertEqual(parsed["schema"], "autograd-edges-observation-v2")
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

    def test_weighted_derivative_observation_shapes(self):
        mod = _load_observer("autograd_edges")
        case = {
            "id": "weighted-derivatives",
            "kind": "weighted_channel_mean_derivatives",
            "modulation": [[1.0, 2.0]],
            "weights": [[1.0, 2.0]],
            "v_modulation": [[0.0, 0.0]],
            "v_weights": [[1.0, 0.0]],
            "warmup_frames": 24,
            "check_hessian": True,
        }
        obs = json.loads(json.dumps(mod.observe_case(case), allow_nan=False))
        self.assertEqual(obs["id"], case["id"])
        self.assertEqual(obs["kind"], case["kind"])
        for field in ("forward", "jvp"):
            self.assertEqual(len(obs[field]["bits"]), 16)
        for field in ("grad_m", "grad_w"):
            self.assertEqual([len(row) for row in obs[field]], [2])
        self.assertEqual([len(row) for row in obs["hessian"]], [4] * 4)
        self.assertIsNone(mod.observe_case(dict(case, check_hessian=False))["hessian"])

    def test_draft_export_gradient_observer_json_contract(self):
        mod = _load_observer("draft_export_gradient")
        raw = json.dumps({
            "schema": "draft-export-gradient-recipe-v1", "samples": 8192, "reference_seed": 0,
            "noise_seed": 1, "direction_seed": 2, "scales": {"example": 1.0}, "step": 1e-6,
        }).encode()
        observed = mod.observe_recipe(raw)
        self.assertEqual(observed["schema"], "draft-export-gradient-observation-v1")
        self.assertEqual(set(observed["results"]), {"example"})
        self.assertEqual([len(word) for word in observed["results"]["example"].values()], [16] * 11)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_metric_copies_observer(self):
        rows = [[kind, transform]
                for kind in ("slots", "new_dict") for transform in ("none", "grad", "functionalize")]
        raw = json.dumps({"schema": "metric-copies-recipe-v1", "sum": 1.5, "total": 2, "copies": rows}).encode()
        seen = _load_observer("metric_copies").observe_recipe(raw)["copies"]
        self.assertEqual([[row["kind"], row["transform"]] for row in seen], rows)
        for row in seen[:-1]:
            self.assertIsNone(row["error"], row)
            self.assertEqual(row["state"], {"sum": "3ff8000000000000", "total": 2, "wrapped": False}, row)
        self.assertIsNone(seen[-1]["state"])
        self.assertIn("torch2fmodel cannot copy this metric inside torch.func.functionalize", seen[-1]["error"])

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_metric_sync_reset_observer(self):
        mod = _load_observer("metric_sync_reset")
        observed = mod.observe({
            "schema": "metric-sync-reset-recipe-v1",
            "local": {"sum": 20.0, "total": 2},
            "other": {"sum": 70.0, "total": 1},
            "samples": 4800,
        })
        self.assertEqual(observed, {
            "automatic": [30.0, 30.0],
            "local_first": {"local": 10.0, "synced": 30.0},
            "synced_first": {"synced": [30.0, 30.0], "unsync_error": None, "local": 10.0},
            "interrupted_reset": {"interrupted": True, "sum": 20.0, "total": 2},
            "interrupted_unsync": {"interrupted": True, "sum": 90.0, "total": 3},
            "while_synced": {
                name: {"error": "TorchMetricsUserError", "sum": 20.0, "total": 2}
                for name in ("update", "merge_state", "load_state_dict")
            },
        })

    @unittest.skipUnless(HAS_TORCHMETRICS and sys.platform != "win32", "requires torch2fmodel[metrics] and POSIX")
    def test_scoring_context_observer(self):
        # A small recipe. verify2fmodel supplies the real one and judges the results.
        mod = _load_observer("scoring_context")
        seen = mod.observe({
            "seed": 0, "samples": 9216, "ends": [9216, 7000], "refused": ["sample rate", "shape"],
            "huge_rows": 64, "huge_samples": 1 << 20, "transforms": ["functionalize", "grad"],
            "functionalized": [["two_f_model", "noise"], ["two_f_model_details", "silent"]],
            "wrapped": [["two_f_model", "both"], ["two_f_model_details", "grad"]],
            "silent_samples": 2048, "state": [["functionalize", "update"], ["functionalize", "load_state_dict"]],
            "cotangents": ["1", "nan"], "recorded": [["jvp", True]], "small_samples": 48000,
            "decibels": [0.1], "step": 1e-7, "dtypes": ["bfloat16"], "updates": 3,
        })
        self.assertEqual([row["error"] for row in seen["refused"]], ["ValueError"] * 2)
        functionalize, grad = seen["transforms"]
        ordinary = functionalize["after"]
        self.assertEqual(functionalize["seen"], ordinary)
        self.assertIsNone(grad["message"])
        self.assertEqual(grad["seen"], ordinary)
        for row, fields in zip(seen["functionalized"], (1, 6)):
            self.assertEqual(row["seen"], row["ordinary"])
            self.assertEqual(len(row["seen"]["fields"]), fields)
        for row in (*seen["wrapped"], seen["backward"]):
            self.assertIsNone(row["seen"])
            self.assertIn("torch2fmodel cannot", row["message"])
        self.assertEqual([row["total"] for row in seen["state"]], [2, 2])
        ones, poisoned = seen["cotangents"][0]["lanes"], seen["cotangents"][2]["lanes"]
        self.assertNotEqual(poisoned[0], ones[0])
        self.assertEqual(poisoned[1], ones[1])
        self.assertIsNone(seen["recorded"][0]["error"])
        self.assertEqual(len(seen["recorded"][0]["peaks"]), 2)
        self.assertEqual(seen["shared"]["alone"], seen["shared"]["together"])
        self.assertEqual(seen["shared"]["before"], seen["shared"]["after"])
        self.assertEqual(seen["dtypes"][0]["sum_dtype"], "torch.float64")

    @unittest.skipUnless(
        HAS_TORCHMETRICS and dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "requires torch2fmodel[metrics] and POSIX gloo",
    )
    def test_metric_dist_sync_observer(self):
        mod = _load_observer("metric_dist_sync")
        observed = mod.observe(json.dumps({
            "schema": "metric-dist-sync-recipe-v1",
            "samples": 24000,
            "levels": [[0.002, 0.02], [0.08, 0.3]],
        }).encode())
        scores = observed["scores"]
        means = [(scores[0][k] + scores[1][k]) / 2 for k in range(2)] + [sum(map(sum, scores)) / 4]
        # The verifier needs these three to differ to see which batches a mean pairs.
        self.assertGreater(min(abs(a - b) for a, b in zip(means, means[1:] + means[:1])), 1e-3)
        for rank, seen in enumerate(observed["ranks"]):
            self.assertEqual(seen["rejected"], "ValueError" if rank else None)
            for outcome in seen["matched"]:
                self.assertAlmostEqual(outcome["value"], means[0], delta=1e-9)

    @unittest.skipIf(sys.version_info >= (3, 14), "torch.jit.trace is not supported on Python 3.14+")
    def test_traced_scoring_observer_json_contract(self):
        mod = _load_observer("traced_scoring")
        recipe = {"schema": "traced-scoring-recipe-v1", "samples": 5120, "reference_seed": 4, "noise_seed": 5,
                  "active": {"all": [0, 5120], "none": [0, 0]}, "examples": ["none"]}
        obs = json.loads(json.dumps(mod.observe_recipe(json.dumps(recipe).encode()), allow_nan=False))
        self.assertEqual(obs["schema"], "traced-scoring-observation-v1")
        self.assertEqual(list(obs["results"]), list(mod.ENTRIES))
        for result in obs["results"].values():
            self.assertEqual(list(result["eager"]), ["all", "none"])
            self.assertIn("does not support torch.jit.trace", result["traced"]["none"]["error"])

    def test_nested_forward_mode_observer_json_contract(self):
        mod = _load_observer("nested_forward_mode")
        recipe = {"schema": "nested-forward-recipe-v1", "modulation": [1, 3], "weights": [0, 1], "warmup_frames": 24}
        obs = json.loads(json.dumps(mod.observe_recipe(json.dumps(recipe).encode()), allow_nan=False))
        self.assertEqual(obs["schema"], "nested-forward-observation-v1")
        self.assertEqual(len(obs["hessians"]), 4)
        for order, hessian in obs["hessians"].items():
            with self.subTest(order=order):
                values = [[entry["value"] for entry in row] for row in hessian]
                self.assertEqual(values, [[0, 0, 1, 0], [0, 0, -1, 0], [1, -1, 4, 2], [0, 0, 2, 0]])

    def test_nonfinite_values_are_not_labelled_finite(self):
        for name in ("huge_modulation", "nested_forward_mode"):
            encode = _load_observer(name)._encode
            for value, kind in ((float("nan"), "nan"), (float("inf"), "+inf"), (float("-inf"), "-inf")):
                with self.subTest(observer=name, kind=kind):
                    entry = encode(value)
                    self.assertEqual((entry["kind"], entry["value"]), (kind, None))
                    json.dumps(entry, allow_nan=False)

    def test_shared_fields_and_numbers_keep_their_bytes(self):
        _load_observer("nested_forward_mode")  # It puts the observers' folder on the import path.
        installation = sys.modules["installation"]
        self.assertEqual(
            json.dumps([installation.encode_f64(x) for x in (-0.0, 1.5, float("nan"), float("-inf"))]),
            '[{"value": -0.0, "bits": "8000000000000000", "kind": "finite"}, '
            '{"value": 1.5, "bits": "3ff8000000000000", "kind": "finite"}, '
            '{"value": null, "bits": "7ff8000000000000", "kind": "nan"}, '
            '{"value": null, "bits": "fff0000000000000", "kind": "-inf"}]')
        self.assertEqual(list(installation.receipt("s", b"", torchmetrics="1")),
                         ["schema", "recipe_sha256", "python", "torch", "torchmetrics", "torch2fmodel_version"])

    def test_pooled_detection_observer_json_contract(self):
        mod = _load_observer("pooled_detection")
        recipe = {"schema": "pooled-detection-recipe-v2", "bands": [3, 7],
                  "probability": {"bands": [1.0, 1.0], "other": 0.01},
                  "excitation": {"bands": [1.0, 1.0], "reference": 1e6},
                  "tiny": [[1e-150, 1e20], [2.3e-308, 1e-20]]}
        obs = json.loads(json.dumps(mod.observe_recipe(json.dumps(recipe).encode()), allow_nan=False))
        self.assertEqual(obs["schema"], "pooled-detection-observation-v2")
        for case in (obs["pooled"], obs["detected"]):
            self.assertEqual(case["pc"]["value"], 1)
            self.assertEqual(list(case["hessians"]), list(mod.ORDERS))
        saturated, tiny = obs["tiny"]
        self.assertEqual(list(saturated), ["two_grad_calls", *mod.ORDERS])
        self.assertEqual([entry["value"] for matrix in saturated.values() for row in matrix for entry in row],
                         [0] * 20)
        self.assertAlmostEqual(tiny["forward_over_reverse"][0][1]["value"] / -1.1672776967758408e164, 1, delta=1e-10)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_exact_models_observer(self):
        mod = _load_observer("exact_models")
        observed = mod.observe_recipe(json.dumps({"schema": "exact-models-recipe-v1", "cases": [
            {"id": "ranks", "kind": "metric", "steps": [{"step": "sync", "totals": [[70, 1], [20, 2]]}]},
            {"id": "mean", "kind": "weighted", "x": [mod._hex(1.0), mod._hex(3.0)],
             "w": [mod._hex(1.0), mod._hex(1.0)], "dw": [mod._hex(1.0), mod._hex(0.0)]},
            {"id": "frames", "kind": "frames", "samples": 2048, "runs": [[[0, 2048, 400]], []]},
            {"id": "bin", "kind": "bin", "bin": 197, "band": 70},
        ]}).encode())["results"]
        self.assertEqual(observed, [
            {"id": "ranks", "kind": "metric", "rejected": [None], "sum": mod._hex(90.0), "total": 3,
             "mean": mod._hex(30.0)},
            {"id": "mean", "kind": "weighted", "mean": mod._hex(2.0),
             "gradient": [mod._hex(-0.5), mod._hex(0.5)], "tangent": mod._hex(-0.5)},
            {"id": "frames", "kind": "frames", "start": 0, "end": 2047, "retained": [0, 1]},
            {"id": "bin", "kind": "bin", "weight": mod._hex(1.0)},
        ])

    def test_later_derivatives_observer(self):
        # The score's own later derivatives take longer. The verifier runs them.
        mod = _load_observer("later_derivatives")
        observed = mod._observe(mod._weighted_mean(
            {"values": [1.0, 3.0], "weights": [1.0, 1.0], "target": 2.0, "v": [1.0, 0, 0, 0], "u": [1.0, 0, 0, 0]}))
        self.assertEqual(len(observed), 4)
        for name, count in (("weighted mean thirds, reverse", 16), ("loss at its minimum", 1)):
            with self.subTest(name=name):
                self.assertEqual([len(row) for row in observed[name]["rows"]], [4] * count)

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
        self.assertEqual(bad_case["load_error"]["type"], "RuntimeError")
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

    def test_waveform_gradient_observer_json_contract(self):
        from array import array
        import math
        import struct

        mod = _load_observer("waveform_gradient")

        def pack_f64le(values: list[float]) -> str:
            arr = array("d", values)
            if sys.byteorder != "little":
                arr.byteswap()
            return arr.tobytes().hex()

        def f64_bits(value: float) -> str:
            return f"{struct.unpack('>Q', struct.pack('>d', float(value)))[0]:016x}"

        # 26 frames (26,624 samples) clears the 24-frame modulation warmup and
        # crosses chunk_frames boundaries while remaining fast in CI.
        n = 26 * 1024
        ref = [
            0.40 * math.sin(2.0 * math.pi * 440.0 * i / 48_000.0)
            + 0.20 * math.sin(2.0 * math.pi * 1320.0 * i / 48_000.0)
            for i in range(n)
        ]
        est = [
            (0.28 - 0.08 * (i / n)) * math.sin(2.0 * math.pi * 440.0 * i / 48_000.0 + 0.1)
            + 0.12 * math.sin(2.0 * math.pi * 880.0 * i / 48_000.0)
            for i in range(n)
        ]
        direction = [1.0 if i == n // 2 else 0.0 for i in range(n)]
        ref_hex = pack_f64le(ref)
        est_hex = pack_f64le(est)
        dir_hex = pack_f64le(direction)

        # Short batch (B=2, C=2, T=26*1024) for isolation_vjp contract coverage.
        ref_batch_hex = pack_f64le(ref + est + est + ref)
        est_batch_hex = pack_f64le(est + ref + ref + est)

        recipe = {
            "schema": "waveform-gradient-recipe-v1",
            "cases": [
                {
                    "id": "mono-sweep",
                    "kind": "directional_sweep",
                    "channels": 1,
                    "samples": n,
                    "channel_dim": None,
                    "chunk_frames": 16,
                    "reference_f64le_hex": ref_hex,
                    "estimate_f64le_hex": est_hex,
                    "direction_f64le_hex": dir_hex,
                    "steps_f64_bits": [f64_bits(2.0 ** -20), f64_bits(2.0 ** -21)],
                    "include_feature_decomposition": True,
                    "descent_step_bits": f64_bits(2.0 ** -16),
                },
                {
                    "id": "chunk-parity",
                    "kind": "chunk_boundary_parity",
                    "channels": 1,
                    "samples": n,
                    "channel_dim": None,
                    "reference_f64le_hex": ref_hex,
                    "estimate_f64le_hex": est_hex,
                    "chunk_frames_list": [16, 7],
                },
                {
                    "id": "batch-isolation",
                    "kind": "isolation_vjp",
                    "shape": [2, 2, n],
                    "channel_dim": -2,
                    "chunk_frames": 8,
                    "reference_f64le_hex": ref_batch_hex,
                    "estimate_f64le_hex": est_batch_hex,
                    "seeds": [[0], [1]],
                },
            ],
        }
        raw = json.dumps(recipe).encode("utf-8")
        obs = mod.observe_recipe(raw)
        encoded = json.dumps(obs, allow_nan=False)
        parsed = json.loads(encoded)

        self.assertEqual(parsed["schema"], "waveform-gradient-observation-v1")
        self.assertEqual(len(parsed["recipe_sha256"]), 64)
        self.assertEqual(len(parsed["results"]), 3)

        sweep, parity, isolation = parsed["results"]
        self.assertEqual(sweep["protocol"], "directional-f64-v1")
        self.assertEqual(len(sweep["rows"]), 5)
        self.assertEqual(sweep["unhooked_score"]["bits"], sweep["rows"][0]["observation"]["score"]["bits"])
        self.assertEqual(sweep["rows"][0]["observation"]["branch"]["bands"], 109)
        self.assertIsNotNone(sweep["feature_decomposition"])
        self.assertEqual(len(sweep["descent"]["rows"]), 3)

        self.assertEqual(len(parity["entries"]), 2)
        self.assertEqual(
            parity["entries"][0]["observation"]["score"]["bits"],
            parity["entries"][1]["observation"]["score"]["bits"],
        )
        self.assertEqual(
            parity["entries"][0]["gradient_sha256"],
            parity["entries"][1]["gradient_sha256"],
        )

        self.assertEqual(isolation["output_shape"], [2])
        self.assertEqual(len(isolation["seeded_vjps"]), 2)

        if sys.flags.isolated:
            fake_stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
            fake_stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["waveform_gradient.py"]),
                patch.object(sys, "stdin", fake_stdin),
                patch.object(sys, "stdout", fake_stdout),
            ):
                mod.main()
            cli_obs = json.loads(fake_stdout.getvalue())
            self.assertEqual(cli_obs["recipe_sha256"], parsed["recipe_sha256"])


class ObserverFollowUpTest(unittest.TestCase):
    def test_missing_private_name_is_observed_for_its_case_only(self):
        from torch2fmodel import modulation

        with patch.dict(modulation.__dict__):
            del modulation.__dict__["_SafePow03"]  # An older build lacks the name.
            mod = _load_observer("autograd_edges")
            old = mod.observe_case({"id": "old", "kind": "safe_pow03_second_order",
                                    "es": 1.0, "tangent": 1.0, "grad_out": 1.0})
            other = mod.observe_case(_ADB_CASE)
        self.assertEqual((old["id"], old["error"]["type"]), ("old", "ImportError"))
        self.assertIn("_SafePow03", old["error"]["message"])
        self.assertEqual(other["forward"]["kind"], "finite")

    def test_vmap_hessian_differentiates_the_installed_reducer(self):
        from torch2fmodel import reducers

        plain = _load_observer("autograd_edges").observe_case(_ADB_CASE)
        real = reducers.adb_b
        with patch.object(reducers, "adb_b", lambda probability, steps: 2 * real(probability, steps)):
            doubled = _load_observer("autograd_edges").observe_case(_ADB_CASE)
        values = lambda obs: [[[e["value"] for e in row] for row in h] for h in obs["vmap_hessian"]]
        self.assertNotEqual(values(plain)[0][1][1], 0.0)
        self.assertEqual(values(doubled), [[[2 * v for v in row] for row in h] for h in values(plain)])
        self.assertEqual(values(plain), [[[e["value"] for e in row] for row in plain["hessian"]]] * 2)

    def test_gross_delta_has_no_default(self):
        mod = _load_observer("autograd_edges")
        with self.assertRaisesRegex(KeyError, "gross_delta"):
            mod.observe_case({"id": "gross", "kind": "detection_pow_perturbation", "ref_value": 100.0,
                              "delta_db": 0.0, "pow_mode": "grossly_negative"})

    def test_modulation_reports_values_not_a_finiteness_verdict(self):
        mod = _load_observer("autograd_edges")
        sweep = {"mode": "logspace_sweep", "log10_start": -5.0, "log10_stop": 0.0,
                 "tangent_scale": 1e-3, "fd_step": 1e-3, "sample_indices": [0, 217]}
        for case, names in (
            ({"mode": "identical_small", "es": 1e-3}, {"g1", "rev_over_rev", "functional_hvp",
                                                       "functional_vhp", "jvp_of_grad"}),
            (sweep, {"functional_hvp", "functional_vhp", "jvp_of_grad", "g_plus", "g_minus"}),
        ):
            with self.subTest(mode=case["mode"]):
                obs = mod.observe_case({"id": "m", "kind": "modulation_hvp", **case})
                self.assertNotIn("all_finite", obs)
                self.assertEqual(set(obs["raw"]), names)
                for name, row in obs["raw"].items():
                    self.assertEqual(len(row), 218, name)
                    self.assertEqual(len(row[0]["bits"]), 16, name)

    def test_the_original_driver_process_loads_neither_the_package_nor_torch(self):
        mod = _load_observer("odaq_original")
        path = OBSERVERS_DIR / "odaq_original.py"
        # Left -1, 1 and right 0, 32767 at the staged float32 scale, then interleaved.
        planar = struct.pack("<4f", -1 / 32768, 1 / 32768, -0.0, 32767 / 32768)
        self.assertEqual(mod.pcm16(planar), struct.pack("<4h", -1, 0, 1, 32767))
        for wrong in (0.5 / 32768, float("nan"), 1.0):
            with self.subTest(wrong=wrong), self.assertRaises((ValueError, OverflowError)):
                mod.pcm16(struct.pack("<2f", 0.0, wrong))
        code = ("import runpy, sys; runpy.run_path(sys.argv[1]); "
                "print('torch' in sys.modules, 'torch2fmodel' in sys.modules)")
        run = subprocess.run([sys.executable, "-I", "-S", "-c", code, path], capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stdout), (0, "False False\n"), run.stderr)
        with_packages = subprocess.run([sys.executable, "-I", path, ROOT], input="{}", capture_output=True, text=True)
        self.assertIn("-I -S", with_packages.stderr)

    def test_observations_name_the_build(self):
        wheel_bytes = b"not a real wheel"
        commit = "0123456789abcdef0123456789abcdef01234567"
        names = ["autograd_edges"] + (["metric_state"] if HAS_TORCHMETRICS else [])
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "build.whl"
            wheel.write_bytes(wheel_bytes)
            for name in names:
                mod = _load_observer(name)
                installation = sys.modules["installation"]  # The observer imported it.
                schema = {"autograd_edges": "autograd-edges", "metric_state": "metric-state"}[name]
                raw = json.dumps({"schema": schema + "-recipe-v1", "cases": []}).encode()
                out = io.StringIO()
                with (
                    self.subTest(name=name),
                    patch.object(installation, "check_installation", lambda wheel=None: None),
                    patch.object(sys, "path", list(sys.path)),
                    patch.object(sys, "argv", [name, "--wheel", str(wheel), "--commit", commit]),
                    patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")),
                    patch.object(sys, "stdout", out),
                    patch("torch.set_num_threads"),
                ):
                    mod.main()
                    observed = json.loads(out.getvalue())
                    self.assertEqual(observed["wheel_sha256"], hashlib.sha256(wheel_bytes).hexdigest())
                    self.assertEqual(observed["observer_sha256"],
                                     hashlib.sha256((OBSERVERS_DIR / f"{name}.py").read_bytes()).hexdigest())
                    self.assertEqual(observed["source_commit"], commit)


if __name__ == "__main__":
    unittest.main()

"""Deterministic CPU unit tests and planted-mistake negative controls for tools/cuda_audit.py.

Regression coverage for https://github.com/turian/torch2fmodel/issues/480.
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import urllib.error
import urllib.request

import torch


def _load_cuda_audit():
    tools_path = Path(__file__).resolve().parents[1] / "tools" / "cuda_audit.py"
    if not tools_path.is_file():
        raise unittest.SkipTest(f"tools/cuda_audit.py not present at {tools_path}")
    module_name = "torch2fmodel_cuda_audit_unit"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, tools_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class CudaAuditDecoupledScheduleTests(unittest.TestCase):
    """Verify the heterogeneous sweep decouples all dimensions and completes its coverage matrix."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_cuda_audit()

    def test_200_batch_schedule_completes_full_coverage_matrix(self):
        tracker = self.mod._planned_sweep_coverage(200)
        summary = self.mod._assert_sweep_coverage_complete(
            tracker, 200, require_full_cross_terms=True
        )
        # Balanced 50/50 split across all 4 (dtype, channels) cells.
        self.assertEqual(
            summary["dtype_x_channels"],
            {"float32_ch1": 50, "float32_ch2": 50, "float64_ch1": 50, "float64_ch2": 50},
        )
        # Every stereo (dtype, mod_eligible, silent_ch) cell has non-zero coverage,
        # explicitly exercising float32 stereo and silent right channel (silent1).
        stereo_cells = summary["stereo_dtype_x_mod_eligible_x_silent_ch"]
        self.assertEqual(len(stereo_cells), 8)
        for key, count in stereo_cells.items():
            self.assertGreaterEqual(count, 12, f"Under-covered stereo cell {key}: {count}")
        self.assertEqual(summary["unique_lengths_covered"], 8)
        self.assertEqual(summary["dtype_x_channels_x_chunk_frames_covered"], 20)
        self.assertEqual(summary["dtype_x_channels_x_length_covered"], 32)
        self.assertEqual(summary["chunk_frames_x_length_covered"], 40)
        self.assertEqual(summary["stereo_dtype_x_silent_ch_x_chunk_frames_covered"], 20)
        self.assertEqual(summary["stereo_silent_ch_x_length_covered"], 16)
        self.assertEqual(summary["lane_class_positions_covered"], 42)

    def test_observed_cpu_tensors_cover_float32_stereo_and_both_silent_channels(self):
        num_batches = self.mod.MIN_CORE_COVERAGE_BATCHES
        tracker = self.mod._empty_coverage_tracker()
        cpu = torch.device("cpu")
        saw_f32_stereo_left_silent = False
        saw_f32_stereo_right_silent = False
        saw_f64_stereo_left_silent = False
        saw_f64_stereo_right_silent = False

        for b_idx in range(num_batches):
            spec = self.mod._batch_schedule_spec(b_idx)
            preds, target, labels, chunk_frames = self.mod._make_heterogeneous_batch(b_idx, cpu)
            self.assertEqual(preds.shape, (self.mod.NUM_LANES, spec.channels, spec.length))
            self.assertEqual(target.shape, preds.shape)
            self.assertEqual(preds.dtype, getattr(torch, spec.dtype_name))
            self.assertEqual(target.dtype, preds.dtype)
            self.assertEqual(chunk_frames, spec.chunk_frames)

            if spec.channels == 2:
                observed_silent = self.mod._detect_observed_silent_channel(preds, target, labels)
                self.assertEqual(observed_silent, spec.silent_ch)
                if preds.dtype == torch.float32 and observed_silent == 0:
                    saw_f32_stereo_left_silent = True
                elif preds.dtype == torch.float32 and observed_silent == 1:
                    saw_f32_stereo_right_silent = True
                elif preds.dtype == torch.float64 and observed_silent == 0:
                    saw_f64_stereo_left_silent = True
                elif preds.dtype == torch.float64 and observed_silent == 1:
                    saw_f64_stereo_right_silent = True

            self.mod._record_observed_batch_coverage(tracker, preds, target, labels, chunk_frames)

        self.assertTrue(saw_f32_stereo_left_silent)
        self.assertTrue(saw_f32_stereo_right_silent)
        self.assertTrue(saw_f64_stereo_left_silent)
        self.assertTrue(saw_f64_stereo_right_silent)
        self.mod._assert_sweep_coverage_complete(tracker, num_batches, require_full_cross_terms=False)


class CudaAuditSuiteTests(unittest.TestCase):
    def test_a_suite_passes_only_if_every_test_runs(self):
        def skips():
            raise unittest.SkipTest("no torchmetrics")

        def fails():
            raise AssertionError("wrong")

        def breaks():
            raise RuntimeError("broken")

        def passes():
            pass

        run_suite = _load_cuda_audit()._run_suite
        for tests, expected in (([passes], True), ([passes, skips], False), ([skips], False),
                                ([passes, fails], False), ([passes, breaks], False), ([], False)):
            with self.subTest(tests=[test.__name__ for test in tests]):
                ok, detail = run_suite(unittest.TestSuite(map(unittest.FunctionTestCase, tests)))
                self.assertIs(ok, expected)
                self.assertEqual([detail["tests_run"], *(len(detail[key]) for key in ("skipped", "failures", "errors"))],
                                 [len(tests), *map(tests.count, (skips, fails, breaks))])
                self.assertEqual(["RuntimeError: broken" in error for error in detail["errors"]], [True] * tests.count(breaks))

    def test_each_section_records_what_its_suite_found(self):
        names = ("ConstantsParityTests", "TwoFModelDtypeHardeningTests", "TwoFModelCudaLifecycleTests",
                 "MultiGpuNonCurrentDeviceTests")
        for broken in (None, *names):
            with self.subTest(broken=broken):
                cases = {name: type(name, (unittest.TestCase,), {
                    "test_planted": lambda case, wrong=name == broken: case.assertFalse(wrong)}) for name in names}
                modules = {name: types.SimpleNamespace(**cases) for name in ("test_cuda_metric", "test_cuda_multigpu")}
                recorded = {}
                with mock.patch.dict(sys.modules, modules):
                    unmeasured = _load_cuda_audit()._suite_sections(
                        lambda name, ok, detail: recorded.update({name: (ok, detail["tests_run"])}), 2)
                self.assertEqual(unmeasured, [])
                self.assertEqual(recorded, {
                    "two_f_model_cuda_lifecycle": (broken not in names[:3], 3),
                    "noncurrent_device": (broken != names[3], 1)})

    def test_one_gpu_leaves_the_second_gpu_section_unmeasured(self):
        case = type("Passing", (unittest.TestCase,), {"test_planted": lambda case: None})
        names = "ConstantsParityTests", "TwoFModelDtypeHardeningTests", "TwoFModelCudaLifecycleTests"
        recorded, output = [], io.StringIO()
        with mock.patch.dict(sys.modules, {"test_cuda_metric": types.SimpleNamespace(**dict.fromkeys(names, case))}), \
                contextlib.redirect_stdout(output):
            unmeasured = _load_cuda_audit()._suite_sections(lambda name, *_: recorded.append(name), 1)
        self.assertEqual(unmeasured, ["noncurrent_device"])
        self.assertEqual(recorded, ["two_f_model_cuda_lifecycle"])
        self.assertIn('CUDA_AUDIT_UNMEASURED {"section": "noncurrent_device"', output.getvalue())

    def test_the_worker_runs_every_section_and_fails_if_one_fails(self):
        mod = _load_cuda_audit()
        for failed in (None, "gpu", "suites"):
            def gpu(args, record):
                record("gpu", failed != "gpu", {})

            def suites(record, device_count):
                record("suites", failed != "suites", {"device_count": device_count})
                return ["second"]

            output = io.StringIO()
            with self.subTest(failed=failed), mock.patch.object(mod, "_gpu_sections", gpu), \
                    mock.patch.object(mod, "_suite_sections", suites), mock.patch.object(sys, "path", sys.path[:]), \
                    mock.patch.object(torch.cuda, "device_count", return_value=3), contextlib.redirect_stdout(output):
                self.assertEqual(mod._worker_run(None), int(failed is not None))
                lines = output.getvalue().splitlines()
                self.assertIn('"device_count": 3', lines[1])
                summary = json.loads(lines[-1].removeprefix("CUDA_AUDIT_SUMMARY "))
                self.assertIs(summary["all_ok"], failed is None)
                self.assertEqual(summary["section_results"], {name: name != failed for name in ("gpu", "suites")})
                self.assertEqual(summary["unmeasured"], ["second"])


    def test_the_gpu_sections_need_a_gpu(self):
        mod = _load_cuda_audit()
        needed = types.SimpleNamespace(bitwise_diff=None, compare_device_constants=None)
        with mock.patch.dict(sys.modules, {"test_cuda_metric": needed}), \
                mock.patch.object(torch.cuda, "is_available", return_value=False), \
                self.assertRaisesRegex(SystemExit, "BLOCKED: CUDA device unavailable"):
            mod._gpu_sections(None, None)

    def test_no_gpu_section_has_disappeared(self):
        # These sections need a GPU, so here we only read which ones the source records.
        source = ast.parse(Path(_load_cuda_audit().__file__).read_text())
        sections, = (node for node in source.body if getattr(node, "name", None) == "_gpu_sections")
        # A definite call stands in the function itself, not under a condition.
        recorded = [ast.literal_eval(node.value.args[0]) for node in sections.body
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func) == "record"]
        self.assertEqual(recorded, [
            "constants_parity", "sanitizer_initcheck", "deterministic_nan_fill", "heterogeneous_200_batches"])
        self.assertFalse([node.lineno for node in ast.walk(sections) if isinstance(node, ast.Return)],
                         "an early return would skip the later sections")


class CudaAuditNonCurrentDeviceTests(unittest.TestCase):
    """The non-current-device section never passes without running its tests."""

    def test_one_gpu_is_unmeasured_and_two_gpus_report_the_suite(self):
        section = _load_cuda_audit()._noncurrent_device_section
        ok, detail = section(1)
        self.assertIsNone(ok)
        self.assertIn("found 1", detail["reason"])

        def passes(case):
            pass

        def fails(case):
            case.fail("planted")

        def skips(case):
            case.skipTest("planted")

        for method, expected in ((passes, True), (fails, False), (skips, False), (None, False)):
            with self.subTest(method=method and method.__name__):
                body = {"test_planted": method} if method else {}
                suite = type("MultiGpuNonCurrentDeviceTests", (unittest.TestCase,), body)
                fake = types.SimpleNamespace(MultiGpuNonCurrentDeviceTests=suite)
                with mock.patch.dict(sys.modules, {"test_cuda_multigpu": fake}):
                    ok, detail = section(2)
                self.assertIs(ok, expected)
                self.assertEqual(detail["tests_run"], 1 if method else 0)


class CudaAuditNegativeControlsTests(unittest.TestCase):
    """Planted-mistake negative controls for correlated sweeps, silent detection, and --batches."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_cuda_audit()

    def test_planted_old_correlated_schedule_is_rejected_with_missing_cells(self):
        # Reproduce the historical correlated formula from
        # https://github.com/turian/torch2fmodel/issues/480 over 200 batches.
        tracker = self.mod._empty_coverage_tracker()
        all_lengths = self.mod.ALL_LENGTHS
        chunks = self.mod.CHUNK_CHOICES
        for b_idx in range(200):
            stereo = (b_idx % 2) == 0
            channels = 2 if stereo else 1
            dtype_name = "float32" if (b_idx % 4 == 3) else "float64"
            silent_ch = (b_idx % 2) if stereo else None
            length = all_lengths[b_idx % len(all_lengths)]
            chunk_frames = chunks[b_idx % len(chunks)]
            labels = [
                "silent",
                "sub_boundary_-75dBFS",
                "short_lt_0.5s",
                "clipped_pm1",
                "single_silent_channel_stereo" if stereo else "normal_extra",
                "normal",
            ]
            self.mod._record_coverage_entry(
                tracker,
                dtype_name=dtype_name,
                channels=channels,
                length=length,
                chunk_frames=chunk_frames,
                silent_ch=silent_ch,
                labels=labels,
            )

        missing = self.mod._missing_coverage_cells(tracker, require_full_cross_terms=True)
        self.assertIn(("float32", 2), missing["dtype_x_channels"])
        self.assertIn(("float64", False, 1), missing["stereo_dtype_x_mod_eligible_x_silent_ch"])
        self.assertIn(("float32", True, 1), missing["stereo_dtype_x_mod_eligible_x_silent_ch"])
        with self.assertRaises(AssertionError):
            self.mod._assert_sweep_coverage_complete(tracker, 200, require_full_cross_terms=True)

    def test_detect_observed_silent_channel_rejects_both_silent_or_both_active(self):
        labels = [
            "silent",
            "sub_boundary_-75dBFS",
            "short_lt_0.5s",
            "clipped_pm1",
            "single_silent_channel_stereo",
            "normal",
        ]
        both_silent = torch.zeros((6, 2, 16), dtype=torch.float32)
        with self.assertRaises(AssertionError):
            self.mod._detect_observed_silent_channel(both_silent, both_silent, labels)

        both_active = torch.ones((6, 2, 16), dtype=torch.float32)
        with self.assertRaises(AssertionError):
            self.mod._detect_observed_silent_channel(both_active, both_active, labels)

    def test_batches_validation_and_cli_reject_nonpositive_and_incomplete_counts(self):
        for bad in (0, -1, -200, False, True, "10"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.mod._validate_batches_arg(bad)

        # CLI must exit non-zero for --batches <= 0 and under-sized sweeps in both host and worker modes.
        for argv in (
            ["--batches", "0"],
            ["--batches", "-5"],
            ["--batches", "4"],
            ["--worker", "--batches", "0"],
            ["--worker", "--batches", "-1"],
            ["--worker", "--batches", "8"],
        ):
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf):
                    with self.assertRaises(SystemExit) as cm:
                        self.mod.main(argv)
                self.assertNotEqual(cm.exception.code, 0)


class CudaAuditSpendGuardTests(unittest.TestCase):
    """The launcher refuses unbounded spend and unpublished commits."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_cuda_audit()

    def test_cli_rejects_other_gpus_and_long_timeouts(self):
        for argv in (["--gpu", "H100"], ["--timeout", "601"], ["--timeout", "0"]):
            with self.subTest(argv=argv), mock.patch.object(self.mod, "stage", side_effect=AssertionError):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                    self.mod.main(argv)
                self.assertEqual(cm.exception.code, 2)

    def test_unpublished_commit_stops_before_staging_or_allocating(self):
        missing = urllib.error.HTTPError("url", 404, "Not Found", None, None)
        with mock.patch.object(urllib.request, "urlopen", side_effect=missing), \
                mock.patch.object(self.mod, "_full_commit", return_value="0" * 40), \
                mock.patch.object(self.mod, "stage", side_effect=AssertionError), \
                mock.patch.object(self.mod, "modal_run", side_effect=AssertionError):
            with self.assertRaisesRegex(SystemExit, "not downloadable from public GitHub"):
                self.mod.main(["--run"])

    def test_audit_image_checks_both_cuda_downloads_before_installing(self):
        steps = [step.strip() for step in self.mod._SANITIZER_CMD.split("&&")]
        version = self.mod.SANITIZER_VERSION
        for digest, install in (
            (self.mod.CUDA_KEYRING_SHA256, "dpkg -i /tmp/cuda-keyring.deb"),
            (self.mod.SANITIZER_SHA256,
             f"apt-get install -y --no-install-recommends ./cuda-sanitizer-13-0_{version}"),
        ):
            self.assertEqual(len(digest), 64)
            check = next(i for i, s in enumerate(steps) if digest in s and s.endswith("sha256sum -c -"))
            self.assertLess(check, next(i for i, s in enumerate(steps) if s.startswith(install)))
        self.assertIn(f"apt-get download cuda-sanitizer-13-0={version}", steps)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for multi-architecture CUDA wheel harness parameterization without calling Modal or CUDA."""
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


modal_wheel = _load("modal_wheel_under_test", "experiments/cuda/modal_wheel.py")
check_wheel = _load("check_wheel_under_test", "experiments/cuda/check_wheel.py")
decisions = _load("decisions_under_test", "experiments/cuda/decisions.py")

CU126_IMAGE = "pytorch/pytorch@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4"
CU130_IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"


class ModalWheelHarnessTests(unittest.TestCase):
    def test_backwards_compatible_defaults_and_exported_image(self):
        self.assertEqual(modal_wheel.DEFAULT_GPU, "A100-40GB")
        self.assertEqual(modal_wheel.IMAGE, CU126_IMAGE)
        runtime = modal_wheel.resolve_runtime()
        self.assertEqual(
            runtime,
            {
                "gpu": "A100-40GB",
                "expected_cc": "8.0",
                "image_profile": "cu126",
                "image": CU126_IMAGE,
                "torch": "2.13.0+cu126",
                "cuda": "12.6",
            },
        )

    def test_sku_to_compute_capability_and_default_image_profiles(self):
        expected = {
            "T4": ("7.5", "cu126", CU126_IMAGE, "2.13.0+cu126", "12.6"),
            "A10": ("8.6", "cu126", CU126_IMAGE, "2.13.0+cu126", "12.6"),
            "A100-40GB": ("8.0", "cu126", CU126_IMAGE, "2.13.0+cu126", "12.6"),
            "L40S": ("8.9", "cu126", CU126_IMAGE, "2.13.0+cu126", "12.6"),
            "H200": ("9.0", "cu126", CU126_IMAGE, "2.13.0+cu126", "12.6"),
            "H100!": ("9.0", "cu126", CU126_IMAGE, "2.13.0+cu126", "12.6"),
            "B200": ("10.0", "cu130", CU130_IMAGE, "2.14.1+cu130", "13.0"),
            "B300": ("10.3", "cu130", CU130_IMAGE, "2.14.1+cu130", "13.0"),
            "RTX-PRO-6000": ("12.0", "cu130", CU130_IMAGE, "2.14.1+cu130", "13.0"),
        }
        self.assertEqual(set(modal_wheel.GPU_SPECS), set(expected))
        for gpu, (cc, profile, image, torch_version, cuda_version) in expected.items():
            with self.subTest(gpu=gpu):
                runtime = modal_wheel.resolve_runtime(gpu)
                self.assertEqual(runtime["gpu"], gpu)
                self.assertEqual(runtime["expected_cc"], cc)
                self.assertEqual(runtime["image_profile"], profile)
                self.assertEqual(runtime["image"], image)
                self.assertEqual((runtime["torch"], runtime["cuda"]), (torch_version, cuda_version))

    def test_explicit_image_profile_overrides_and_blackwell_guard(self):
        for gpu in ("T4", "A10", "A100-40GB", "L40S", "H200", "H100!"):
            with self.subTest(gpu=gpu):
                runtime = modal_wheel.resolve_runtime(gpu, image_profile="cu130")
                self.assertEqual(runtime["image_profile"], "cu130")
                self.assertEqual(runtime["image"], CU130_IMAGE)
        for gpu in ("B200", "B300", "RTX-PRO-6000"):
            with self.subTest(gpu=gpu):
                runtime = modal_wheel.resolve_runtime(gpu, image_profile="cu130")
                self.assertEqual(runtime["image_profile"], "cu130")
                with self.assertRaisesRegex(ValueError, "requires image profile 'cu130'"):
                    modal_wheel.resolve_runtime(gpu, image_profile="cu126")

    def test_unknown_gpu_or_image_profile_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported GPU"):
            modal_wheel.resolve_runtime("V100")
        with self.assertRaisesRegex(ValueError, "Unsupported image profile"):
            modal_wheel.resolve_runtime("A100-40GB", image_profile="cu128")

    def test_worker_args_and_cli_parsing(self):
        sha = "a" * 64
        commit = "b" * 40
        args = modal_wheel.parse_args([
            "--wheel", "/tmp/torch2fmodel-0.9.2-py3-none-any.whl",
            "--sha256", sha,
            "--commit", commit,
            "--gpu", "RTX-PRO-6000",
            "--diagnose-frozen",
        ])
        runtime = modal_wheel.resolve_runtime(args.gpu, args.image_profile)
        worker_args = modal_wheel.build_worker_args(args, runtime)
        self.assertEqual(
            worker_args,
            [
                "/inputs/torch2fmodel-0.9.2-py3-none-any.whl",
                sha,
                commit,
                "--expected-cc",
                "12.0",
                "--image-profile",
                "cu130",
                "--diagnose-frozen",
            ],
        )
        parsed = check_wheel.parse_args(worker_args)
        self.assertEqual(parsed.expected_cc, "12.0")
        self.assertEqual(parsed.image_profile, "cu130")
        self.assertTrue(parsed.diagnose_frozen)
        self.assertFalse(parsed.diagnose_decisions)

    def test_decision_diagnostic_is_opt_in(self):
        cli = ["--wheel", "example.whl", "--sha256", "a" * 64, "--commit", "b" * 40]
        for enabled in (False, True):
            args = modal_wheel.parse_args(cli + (["--diagnose-decisions"] if enabled else []))
            worker = modal_wheel.build_worker_args(args, modal_wheel.resolve_runtime())
            parsed = check_wheel.parse_args(worker)
            self.assertEqual(parsed.diagnose_decisions, enabled)
            self.assertFalse(parsed.diagnose_frozen)

    def test_forward_budgets_reject_incomplete_and_nonfinite_rows(self):
        decisions.controls()
        expected = [0.] * 4
        for bad in (expected[:3], expected + [0.], [0., 0., float("nan"), 0.]):
            with self.assertRaises(ValueError):
                decisions.compare(bad, expected)
        self.assertEqual(list(decisions.BUDGETS.values()), [1e-8, 1e-9, 4e-8, 4e-8])

    def test_launcher_and_worker_image_profiles_stay_in_sync(self):
        launcher_envs = {
            name: (cfg["torch"], cfg["cuda"])
            for name, cfg in modal_wheel.IMAGE_PROFILES.items()
        }
        self.assertEqual(launcher_envs, check_wheel.EXPECTED_ENVIRONMENTS)


class CheckWheelValidationTests(unittest.TestCase):
    def test_parse_cc_accepts_major_minor_and_rejects_malformed(self):
        for text, expected in (("7.5", (7, 5)), ("8.0", (8, 0)), ("10.0", (10, 0)),
                               ("10.3", (10, 3)), ("12.0", (12, 0))):
            self.assertEqual(check_wheel.parse_cc(text), expected)
        for bad in ("", "8", "8.0.0", "sm_80", "a.b", "8.0 "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_wheel.parse_cc(bad)

    def test_check_cuda_environment_enforces_profile_count_and_cc_without_vram_hardcode(self):
        # Accepts diverse VRAM sizes (16 GiB T4, 80 GiB A100, 192 GiB B200) when CC & profile match.
        check_wheel.check_cuda_environment(
            "2.13.0+cu126", "12.6", "cu126", 1, (7, 5), "7.5", "Tesla T4", 15 * 2**30
        )
        check_wheel.check_cuda_environment(
            "2.13.0+cu126", "12.6", "cu126", 1, (8, 0), "8.0", "NVIDIA A100-SXM4-80GB", 80 * 2**30
        )
        check_wheel.check_cuda_environment(
            "2.14.1+cu130", "13.0", "cu130", 1, (10, 0), "10.0", "NVIDIA B200", 192 * 2**30
        )
        # Rejects wrong torch/cuda pair, wrong device count, wrong CC, and unknown profile.
        with self.assertRaisesRegex(RuntimeError, "Expected pinned PyTorch"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu130", 1, (10, 0), "10.0", "NVIDIA B200", 192 * 2**30
            )
        with self.assertRaisesRegex(RuntimeError, "compute capability 8.0"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu126", 1, (9, 0), "8.0", "NVIDIA H200", 141 * 2**30
            )
        with self.assertRaisesRegex(RuntimeError, "compute capability 8.9"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu126", 2, (8, 9), "8.9", "NVIDIA L40S", 48 * 2**30
            )
        with self.assertRaisesRegex(ValueError, "Unsupported image profile"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu999", 1, (8, 0), "8.0", "NVIDIA A100", 40 * 2**30
            )

    def test_check_wheel_cli_defaults_stay_backwards_compatible(self):
        parsed = check_wheel.parse_args(["/inputs/w.whl", "a" * 64, "b" * 40])
        self.assertEqual(parsed.expected_cc, "8.0")
        self.assertEqual(parsed.image_profile, "cu126")
        self.assertFalse(parsed.diagnose_frozen)


if __name__ == "__main__":
    unittest.main()

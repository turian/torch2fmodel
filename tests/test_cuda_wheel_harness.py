"""Unit tests for multi-architecture CUDA wheel harness parameterization without calling Modal or CUDA."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch
import urllib.error


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


modal_wheel = _load("modal_wheel_under_test", "experiments/cuda/modal_wheel.py")
check_wheel = _load("check_wheel_under_test", "experiments/cuda/check_wheel.py")
isolation = _load("isolation_under_test", "experiments/cuda/modal_isolation.py")
pypi_check = _load("pypi_check_under_test", "experiments/cuda/pypi_check.py")
decisions = _load("decisions_under_test", "experiments/cuda/decisions.py")
with patch.dict(sys.modules, modal_wheel=modal_wheel):  # modal_stress imports it as a sibling script
    modal_stress = _load("modal_stress_under_test", "experiments/cuda/modal_stress.py")
stress_worker = _load("stress_worker_under_test", "experiments/cuda/stress_worker.py")

CU126_IMAGE = "pytorch/pytorch@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4"
CU130_IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"


class ModalStressLauncherTests(unittest.TestCase):
    def test_hugging_face_route_refuses_a_gpu_choice(self):
        for gpu in ("none", "A100-40GB"):
            with self.subTest(gpu=gpu), patch.object(modal_stress, "run_hf") as job, \
                    patch.object(modal_stress, "full_commit") as resolve, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                modal_stress.main(["--commit", "HEAD", "--platform", "hf", "--gpu", gpu, "--run"])
            job.assert_not_called()
            resolve.assert_not_called()

    def test_an_unknown_revision_names_the_fetch_that_helps(self):
        with self.assertRaisesRegex(ValueError, "fetch it first, e.g. git fetch origin pull/N/head:refs/remotes"):
            modal_stress.full_commit("no-such-revision")

    def test_hugging_face_route_refuses_unpushed_commits(self):
        errors = io.StringIO()
        with patch.object(modal_stress, "run_hf") as job, patch.object(modal_stress, "full_commit") as resolve, \
                contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
            modal_stress.main(["--commit", "HEAD", "--platform", "hf", "--allow-unpushed", "--run"])
        self.assertIn("push them first", errors.getvalue())
        job.assert_not_called()
        resolve.assert_not_called()

    def test_unpushed_commit_or_harness_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(modal_stress, "ROOT", Path(tmp)), \
                patch.object(modal_stress, "stage") as stage, contextlib.redirect_stdout(io.StringIO()):
            def git(*args):
                return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                                       "-c", "commit.gpgsign=false", *args],
                                      cwd=tmp, check=True, capture_output=True, text=True).stdout.strip()

            def commit():
                git("commit", "-q", "--allow-empty", "-m", "c")
                return git("rev-parse", "HEAD")

            git("init", "-q")
            pushed = commit()
            git("update-ref", "refs/remotes/origin/main", pushed)
            local = commit()
            self.assertEqual(modal_stress.main(["--commit", pushed, "--harness", pushed]), 0)
            stage.reset_mock()
            for scorer, harness in ((local, pushed), (pushed, local)):
                with self.subTest(scorer=scorer == local), self.assertRaisesRegex(ValueError, "No remote ref"):
                    modal_stress.main(["--commit", scorer, "--harness", harness])
            stage.assert_not_called()
            self.assertEqual(modal_stress.main(["--commit", local, "--harness", local, "--allow-unpushed"]), 0)


    def test_worker_is_told_which_gpu_was_rented(self):
        for flags, device in (([], "A100-40GB"), (["--gpu", "T4"], "T4"), (["--gpu", "none"], "cpu"),
                              (["--platform", "hf"], "T4")):
            told = []
            with self.subTest(flags=flags), patch.object(modal_stress, "full_commit", lambda _: "c" * 40), \
                    patch.object(modal_stress, "require_pushed"), patch.object(modal_stress, "stage"), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(modal_stress, "run_hf", lambda args: told.append(args)), \
                    patch.object(modal_stress, "run_modal", lambda args, _: told.append(args)):
                modal_stress.main(["--commit", "HEAD", "--run", *flags])
                self.assertEqual(modal_stress.worker_args(told[0])[2], device)

    def test_worker_refuses_another_gpu_and_a_run_that_only_skips(self):
        import torch
        import torch2fmodel

        def run(tests, device, *, name="Tesla T4", gib=15, count=1):
            output = io.StringIO()
            gpu = patch.multiple(torch.cuda, is_available=lambda: count > 0, device_count=lambda: count,
                                 get_device_name=lambda _: name,
                                 get_device_properties=lambda _: SimpleNamespace(total_memory=gib * 2**30))
            with tempfile.TemporaryDirectory() as tmp, patch.object(stress_worker, "HARNESS", Path(tmp)), \
                    patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules), patch.dict(os.environ), \
                    patch("subprocess.check_output", return_value="1"), patch("os.chdir"), gpu, \
                    contextlib.redirect_stdout(output):
                Path(tmp, "stress_probe.py").write_text(
                    "import unittest\nclass T(unittest.TestCase):\n"
                    "    def test_pass(self): pass\n    def test_skip(self): self.skipTest('no device')\n")
                code = stress_worker.main(Path(torch2fmodel.__file__).parents[1], "s", "h", device,
                                          *(f"stress_probe.T.{test}" for test in tests))
            return code, output.getvalue()

        self.assertEqual(run(["test_pass", "test_skip"], "T4")[0], 0)
        code, output = run(["test_skip"], "T4")
        self.assertEqual(code, 1)
        self.assertIn('"passed": 0', output)
        self.assertEqual(run(["test_pass"], "cpu", count=0)[0], 0)
        for case in (dict(name="NVIDIA L4", gib=22), dict(gib=8), dict(count=2), dict(count=0)):
            with self.subTest(case=case), self.assertRaisesRegex(RuntimeError, "Expected|unavailable"):
                run(["test_pass"], "T4", **case)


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
                "--gpu",
                "RTX-PRO-6000",
                "--expected-cc",
                "12.0",
                "--image-profile",
                "cu130",
                "--diagnose-frozen",
            ],
        )
        parsed = check_wheel.parse_args(worker_args)
        self.assertEqual(parsed.gpu, "RTX-PRO-6000")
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
    def test_worker_rejects_a_differently_named_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = "0" * 64
            for name, message in (
                ("torch2fmodel-0.0.0-py3-none-any.whl", "Worker wheel name differs"),
                # The reviewed name gets past the name check and fails on the digest.
                (f"torch2fmodel-{check_wheel.VERSION}-py3-none-any.whl", "Worker wheel digest differs"),
            ):
                wheel = Path(tmp) / name
                wheel.write_bytes(b"not a wheel")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                    check_wheel.check(wheel, other, "0" * 40, Path(tmp), sku="A100-40GB")

    def test_parse_cc_accepts_major_minor_and_rejects_malformed(self):
        for text, expected in (("7.5", (7, 5)), ("8.0", (8, 0)), ("10.0", (10, 0)),
                               ("10.3", (10, 3)), ("12.0", (12, 0))):
            self.assertEqual(check_wheel.parse_cc(text), expected)
        for bad in ("", "8", "8.0.0", "sm_80", "a.b", "8.0 "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_wheel.parse_cc(bad)

    def test_device_name_and_memory_for_every_sku(self):
        # Published 0.9.5 receipts plus a synthetic H100! example.
        observed = {
            "T4": ("Tesla T4", 15651373056),
            "A10": ("NVIDIA A10G", 23707451392),
            "A100-40GB": ("NVIDIA A100-SXM4-40GB", 42434232320),
            "L40S": ("NVIDIA L40S", 47719186432),
            "H100!": ("NVIDIA H100 80GB HBM3", 80 * 2**30),
            "H200": ("NVIDIA H200", 150123511808),
            "B200": ("NVIDIA B200", 191512838144),
            "B300": ("NVIDIA B300 SXM6 AC", 287438405632),
            "RTX-PRO-6000": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 102038896640),
        }
        self.assertEqual(set(observed), set(modal_wheel.GPU_SPECS))
        self.assertEqual(set(observed), set(check_wheel.DEVICES))
        for sku, (name, size) in observed.items():
            runtime = modal_wheel.resolve_runtime(sku)
            cc = runtime["expected_cc"]
            env = (runtime["torch"], runtime["cuda"], runtime["image_profile"], 1, check_wheel.parse_cc(cc), cc)
            with self.subTest(sku=sku):
                check_wheel.check_cuda_environment(*env, name, size, sku=sku)
                for bad in (("unrecognized", size), (name, size // 2), (name, size * 2)):
                    with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "Expected " + sku):
                        check_wheel.check_cuda_environment(*env, *bad, sku=sku)

    def test_b300_accepts_the_second_card_that_modal_gives(self):
        # Modal gave us this name with these bytes. Nothing has been measured on that card.
        check_wheel.check_device("B300", "NVIDIA B300 SXM6 PC", 287438405632)
        for name, size in (("NVIDIA B300 SXM6 PC", 144 * 2**30), ("NVIDIA B300 SXM6", 287438405632)):
            with self.subTest(name=name, size=size), self.assertRaisesRegex(RuntimeError, "Expected B300"):
                check_wheel.check_device("B300", name, size)

    def test_reject_type_substitutions_with_same_compute_capability(self):
        for sku, name, memory, cc in (
            ("A100-40GB", "NVIDIA A100-SXM4-80GB", 80, "8.0"),
            ("A100-40GB", "NVIDIA A30", 24, "8.0"),
            ("H100!", "NVIDIA H200", 141, "9.0"),
            ("H200", "NVIDIA H100 PCIe", 80, "9.0"),
        ):
            with self.subTest(sku=sku, name=name), self.assertRaisesRegex(RuntimeError, "Expected " + sku):
                check_wheel.check_cuda_environment(
                    "2.13.0+cu126", "12.6", "cu126", 1, check_wheel.parse_cc(cc), cc, name, memory * 2**30, sku=sku
                )

    def test_check_cuda_environment_enforces_profile_count_and_cc(self):
        # Rejects wrong torch/cuda pair, wrong device count, wrong CC, and unknown profile.
        with self.assertRaisesRegex(RuntimeError, "Expected pinned PyTorch"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu130", 1, (10, 0), "10.0", "NVIDIA B200", 192 * 2**30, sku="B200"
            )
        with self.assertRaisesRegex(RuntimeError, "compute capability 8.0"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu126", 1, (9, 0), "8.0", "NVIDIA H200", 141 * 2**30, sku="A100-40GB"
            )
        with self.assertRaisesRegex(RuntimeError, "compute capability 8.9"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu126", 2, (8, 9), "8.9", "NVIDIA L40S", 48 * 2**30, sku="L40S"
            )
        with self.assertRaisesRegex(ValueError, "Unsupported image profile"):
            check_wheel.check_cuda_environment(
                "2.13.0+cu126", "12.6", "cu999", 1, (8, 0), "8.0", "NVIDIA A100", 40 * 2**30, sku="A100-40GB"
            )

    def test_check_wheel_cli_defaults_stay_backwards_compatible(self):
        parsed = check_wheel.parse_args(["/inputs/w.whl", "a" * 64, "b" * 40])
        self.assertEqual(parsed.gpu, "A100-40GB")
        self.assertEqual(parsed.expected_cc, "8.0")
        self.assertEqual(parsed.image_profile, "cu126")
        self.assertFalse(parsed.diagnose_frozen)


class IsolationTests(unittest.TestCase):
    def test_compare_both_devices_and_cumulative_counts(self):
        empty = dict(allocations=5, bytes=0, reserved=4096, plans=0)
        active = dict(allocations=6, bytes=512, reserved=4096, plans=1)
        before = [empty, empty]
        isolation.isolation(before, [empty, active], 1)
        isolation.isolation(before, [active, empty], 0)
        for key in empty:
            peer = {**empty, key: empty[key] + 1}
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "Peer CUDA state changed"):
                isolation.isolation(before, [peer, active], 1)
        with self.assertRaisesRegex(RuntimeError, "No target allocation"):
            isolation.isolation(before, [empty, empty], 1)
        with self.assertRaisesRegex(RuntimeError, "No target cuFFT plan"):
            isolation.isolation(before, [empty, dict(active, plans=0)], 1)

    def test_nvrtc_library_paths_deduplicated(self):
        files = ["/lib/libnvrtc.so.13", "/lib/libnvrtc-builtins.so.13.0"]
        mapped = files + files + ["/lib/libnvrtc.so.debug", "/lib/libnvrtc_wrapper.so", "[heap]"]
        maps = "\n".join("1000-2000 r-xp 00000000 00:01 123 " + path for path in mapped)
        self.assertEqual(isolation.libraries(maps), sorted(files))


class DispatchTests(unittest.TestCase):
    def test_matrix_holds_the_shared_rows(self):
        self.assertEqual(modal_wheel.REQUIRED_GPUS,
                         ("T4", "A10", "A100-40GB", "L40S", "H200", "B200", "RTX-PRO-6000"))
        self.assertEqual(modal_wheel.ADVISORY_GPUS, ("B300",))
        cli = ["--wheel", "w.whl", "--sha256", "a" * 64, "--commit", "b" * 40, "--matrix"]
        self.assertTrue(modal_wheel.parse_args(cli).matrix)
        for extra in (["--gpu", "T4"], ["--image-profile", "cu130"], ["--diagnose-frozen"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                modal_wheel.parse_args(cli + extra)

    def test_every_row_runs_and_only_a_required_failure_fails(self):
        for broken, passes in ((None, True), ("T4", False), ("B300", True)):
            attempted = []

            def run(gpu):
                attempted.append(gpu)
                if gpu == broken:
                    raise RuntimeError("planted")

            output = io.StringIO()
            with self.subTest(broken=broken), contextlib.redirect_stdout(output):
                self.assertIs(modal_wheel.run_rows(("T4", "A10", "B300"), run, ("B300",)), passes)
                self.assertEqual(attempted, ["T4", "A10", "B300"])
                self.assertEqual(output.getvalue().count("result=FAIL"), int(broken is not None))


    def test_matrix_gives_each_row_its_own_gpu_and_log(self):
        args = modal_wheel.parse_args(["--wheel", "w.whl", "--sha256", "a" * 64, "--commit", "b" * 40,
                                       "--matrix", "--run"])

        def launch(command, stdout, stderr):
            gpu = command[command.index("--gpu") + 1]
            self.assertNotIn("--matrix", command)
            stdout.write(f"report from {gpu}\n".encode())
            return subprocess.CompletedProcess(command, int(gpu == "A10"))

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary, patch.object(modal_wheel.subprocess, "run", launch), \
                contextlib.redirect_stdout(output):
            logs = Path(temporary)
            self.assertFalse(modal_wheel.run_matrix(args, logs))
            for gpu in modal_wheel.REQUIRED_GPUS + modal_wheel.ADVISORY_GPUS:
                text = f"report from {gpu}\n".encode()
                self.assertEqual((logs / f"{gpu}.log").read_bytes(), text)
                self.assertIn(f"LOG gpu={gpu} exit={int(gpu == 'A10')} "
                              f"sha256={hashlib.sha256(text).hexdigest()}", output.getvalue())
            # A second run into the same directory keeps the first logs.
            self.assertFalse(modal_wheel.run_matrix(args, logs))
            self.assertEqual((logs / "T4.log").read_bytes(), b"report from T4\n")


class PyPICheckTests(unittest.TestCase):
    def test_profiles_name_their_gpus(self):
        self.assertEqual(pypi_check.PROFILES["post-publish"], ("T4", "L40S", "RTX-PRO-6000"))
        self.assertEqual(pypi_check.PROFILES["weekly"], ("T4", "L4", "RTX-PRO-6000"))
        for gpu in set(sum(pypi_check.PROFILES.values(), ())) - {"L4"}:
            self.assertEqual(pypi_check.CC[gpu], modal_wheel.GPU_SPECS[gpu]["cc"])

    def test_served_wheel_must_match_the_released_digest(self):
        data = b"released wheel"
        digest = hashlib.sha256(data).hexdigest()
        row = dict(filename="torch2fmodel-0.9.6-py3-none-any.whl", yanked=False,
                   digests=dict(sha256=digest), url="https://files.invalid/wheel")

        def serve(rows, payload):
            def urlopen(url, timeout):
                return io.BytesIO(payload if url == row["url"] else json.dumps(dict(urls=rows)).encode())
            return pypi_check.served_wheel("0.9.6", digest, urlopen)

        self.assertEqual(serve([row], data), (row["filename"], data))
        for reason, rows, payload in (
            ("exactly one", [], data),
            ("yanked", [dict(row, yanked=True)], data),
            ("lists a different", [dict(row, digests=dict(sha256="0" * 64))], data),
            ("Downloaded", [row], data + b"x"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                serve(rows, payload)

    def test_wait_for_a_new_version_only_on_404_and_only_so_long(self):
        def answers(*codes):
            replies = iter(codes)

            def urlopen(url, timeout):
                code = next(replies)
                if code != 200:
                    raise urllib.error.HTTPError(url, code, "planted", {}, None)
                return io.BytesIO(b'{"urls": ["file"]}')
            return urlopen

        limit = pypi_check.WAITS
        for codes, waits, error in (
            ([200], 0, None),
            ([404, 404, 200], 2, None),
            ([404] * limit + [200], limit, None),
            ([404] * (limit + 1), limit, 404),  # One request more would end the iterator.
            ([503, 200], 0, 503),
            ([404, 403, 200], 1, 403),
        ):
            with self.subTest(codes=codes), patch.object(pypi_check.time, "sleep") as sleep, \
                    contextlib.redirect_stdout(io.StringIO()):
                if error is None:
                    self.assertEqual(pypi_check.listed_files("0.9.9", answers(*codes)), ["file"])
                else:
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        pypi_check.listed_files("0.9.9", answers(*codes))
                    self.assertEqual(caught.exception.code, error)
                self.assertEqual(sleep.call_args_list, [call(pypi_check.WAIT_SECONDS)] * waits)

    def test_staging_archives_every_file_the_worker_reads(self):
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        args = pypi_check.parse_args(["weekly", "--version", version, "--sha256", "a" * 64,
                                      "--commit", commit, "--probe", commit])
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(pypi_check, "served_wheel", return_value=("w.whl", b"wheel")):
            directory = Path(temporary)
            self.assertEqual(pypi_check.stage(args, directory), "w.whl")
            for name, paths in (("release", pypi_check.RELEASE_FILES), ("probe", pypi_check.PROBE_FILES)):
                with tarfile.open(directory / f"{name}.tar.gz") as archive:
                    self.assertLessEqual(set(paths), set(archive.getnames()))
            args.version = "0.0.0"
            with self.assertRaisesRegex(RuntimeError, "another version"):
                pypi_check.stage(args, directory)

    def test_skipped_missing_or_failing_tests_do_not_pass(self):
        class Sample(unittest.TestCase):
            def test_pass(self):
                pass

            def test_skip(self):
                self.skipTest("no CUDA")

            def test_fail(self):
                self.fail("planted")

        def outcome(*names):
            suite = unittest.TestSuite(Sample(name) for name in names)
            return unittest.TextTestRunner(stream=io.StringIO()).run(suite)

        pypi_check.require_complete(outcome("test_pass"), 1)
        for names, expected in ((("test_pass", "test_skip"), 2), (("test_fail",), 1), (("test_pass",), 2), ((), 0)):
            with self.subTest(names=names), self.assertRaisesRegex(RuntimeError, "Incomplete CUDA tests"):
                pypi_check.require_complete(outcome(*names), expected)


if __name__ == "__main__":
    unittest.main()

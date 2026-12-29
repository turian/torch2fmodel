"""Deterministic CPU unit tests and planted-mistake negative controls for tools/multigpu_audit.py.

Regression coverage for https://github.com/turian/torch2fmodel/issues/480.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

from torch2fmodel import reducers
from torch2fmodel.batch import score_batch


def _load_multigpu_audit():
    tools_path = Path(__file__).resolve().parents[1] / "tools" / "multigpu_audit.py"
    if not tools_path.is_file():
        raise unittest.SkipTest(f"tools/multigpu_audit.py not present at {tools_path}")
    module_name = "torch2fmodel_multigpu_audit_unit"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, tools_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _advance_ulps(tensor: torch.Tensor, steps: int) -> torch.Tensor:
    """Advance positive finite IEEE/bfloat16 values by exact ULP steps via raw bit arithmetic."""
    int_dtype = {
        torch.float64: torch.int64,
        torch.float32: torch.int32,
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
    }[tensor.dtype]
    return (tensor.contiguous().view(int_dtype) + steps).view(tensor.dtype)


class MultiGpuAuditNonfiniteComparisonTests(unittest.TestCase):
    """Verify NaN and Inf are rejected before every numerical comparison."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_multigpu_audit()

    def _valid_distributed_fixture(self):
        refs = {
            "ref_all": 72.5,
            "ref_first2": 80.0,
            "ref_last2": 65.0,
            "ref_r0_1": 85.0,
            "ref_r1_3": 68.33333333333333,
            "ref_epoch2": 70.25,
        }
        r0 = {
            "no_set_device_compute": refs["ref_all"],
            "equal_compute": refs["ref_all"],
            "unequal_compute": refs["ref_all"],
            "empty_rank0_compute": refs["ref_last2"],
            "empty_rank1_compute": refs["ref_first2"],
            "epoch2_compute": refs["ref_epoch2"],
            "nosync_compute": refs["ref_r0_1"],
            "reset_state": [0.0, 0],
            "equal_dtypes_before": ["torch.float64", "torch.int64"],
            "equal_dtypes_after": ["torch.float64", "torch.int64"],
            "planted_cpu_state_nccl_failed": True,
        }
        r1 = dict(r0)
        r1["nosync_compute"] = refs["ref_r1_3"]
        return r0, r1, refs

    def test_finite_close_accepts_within_tol_and_rejects_nonfinite(self):
        self.mod._assert_finite_close(1.0 + 1e-12, 1.0, tol=1e-11, label="ok")

        # Planted negative controls: NaN, +Inf, -Inf, out-of-tol, bool.
        for bad_obs, bad_exp in (
            (float("nan"), 1.0),
            (1.0, float("nan")),
            (float("nan"), float("nan")),
            (float("inf"), 1.0),
            (float("-inf"), 1.0),
            (float("inf"), float("inf")),
            (1.0 + 1e-9, 1.0),
            (True, 1.0),
        ):
            with self.subTest(observed=bad_obs, expected=bad_exp):
                with self.assertRaises(AssertionError):
                    self.mod._assert_finite_close(bad_obs, bad_exp, tol=1e-11, label="planted")

    def test_distributed_rank_verification_rejects_nan_and_inf_in_every_field(self):
        r0, r1, refs = self._valid_distributed_fixture()
        self.mod._verify_distributed_rank_results(r0, r1, refs, tol=1e-11)

        score_fields = (
            "no_set_device_compute",
            "equal_compute",
            "unequal_compute",
            "empty_rank0_compute",
            "empty_rank1_compute",
            "epoch2_compute",
            "nosync_compute",
        )
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            for field in score_fields:
                for rank_idx in (0, 1):
                    with self.subTest(bad_val=bad_val, field=field, rank=rank_idx):
                        c0, c1, crefs = self._valid_distributed_fixture()
                        (c0 if rank_idx == 0 else c1)[field] = bad_val
                        with self.assertRaises(AssertionError):
                            self.mod._verify_distributed_rank_results(c0, c1, crefs, tol=1e-11)

            for ref_key in refs:
                with self.subTest(bad_val=bad_val, ref_key=ref_key):
                    c0, c1, crefs = self._valid_distributed_fixture()
                    crefs[ref_key] = bad_val
                    with self.assertRaises(AssertionError):
                        self.mod._verify_distributed_rank_results(c0, c1, crefs, tol=1e-11)

        # Planted NaN in reset_state must also fail.
        c0, c1, crefs = self._valid_distributed_fixture()
        c0["reset_state"] = [float("nan"), 0]
        with self.assertRaises(AssertionError):
            self.mod._verify_distributed_rank_results(c0, c1, crefs, tol=1e-11)

    def test_bitwise_equal_rejects_identical_nan_by_default(self):
        nan_a = torch.tensor([1.0, float("nan")], dtype=torch.float64)
        nan_b = nan_a.clone()
        with self.assertRaises(AssertionError):
            self.mod._assert_bitwise_equal(nan_a, nan_b, "identical_nan_control")
        # Explicit opt-out remains available for raw ATen replay.
        self.mod._assert_bitwise_equal(nan_a, nan_b, "raw_replay", require_finite=False)


class MultiGpuAuditMaxUlpDiffTests(unittest.TestCase):
    """Verify full-tensor ULP distances across dtypes without 4096-index truncation."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_multigpu_audit()

    def test_float64_discrepancy_beyond_4096_elements_is_not_truncated(self):
        n = 10_000
        lhs = torch.ones(n, dtype=torch.float64)
        # Every index differs by 1 ULP (so more than 4096 differing indices exist),
        # while a much larger 17-ULP discrepancy sits past index 4096.
        rhs = _advance_ulps(lhs, 1)
        rhs[5000] = _advance_ulps(lhs[5000 : 5001], 17)[0]
        rhs[9999] = _advance_ulps(lhs[9999 : 10000], 23)[0]
        self.assertEqual(self.mod._max_ulp_diff(lhs, rhs), 23)

    def test_exact_multi_ulp_distances_across_floating_dtypes(self):
        for dtype, steps in (
            (torch.float64, 11),
            (torch.float32, 7),
            (torch.float16, 5),
            (torch.bfloat16, 9),
        ):
            with self.subTest(dtype=dtype, steps=steps):
                n = 6000
                lhs = torch.ones(n, dtype=dtype)
                rhs = _advance_ulps(lhs, 1)
                rhs[5123] = _advance_ulps(lhs[5123 : 5124], steps)[0]
                self.assertEqual(self.mod._max_ulp_diff(lhs, rhs), steps)
                self.assertEqual(self.mod._max_ulp_diff(lhs, lhs.clone()), 0)

    def test_hvp_witness_separates_first_change_and_peak(self):
        a = torch.tensor([[0.0, 1.0], [-1e-20, 0.0]], dtype=torch.float64)
        b = a.clone()
        b[0, 0] = -0.0
        b.view(torch.int64)[1, 0] += 32768
        witness = self.mod._hvp_witness(a, b)
        self.assertEqual(witness["changed"], 2)
        self.assertEqual(witness["first_change"]["flat_index"], 0)
        self.assertEqual(witness["first_change"]["ulps"], 1)
        self.assertEqual(witness["peak"]["flat_index"], 2)
        self.assertEqual(witness["peak"]["ulps"], self.mod._max_ulp_diff(a, b))
        self.assertEqual(witness["peak"]["ulps"], 32768)
        self.assertEqual(float.fromhex(witness["peak"]["repeat"]), b[1, 0].item())
        self.assertEqual(self.mod._hvp_witness(a, a.clone()), {"changed": 0})

    def test_signed_zero_distance_is_one_ulp_across_floating_dtypes(self):
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                pos_zero = torch.tensor([0.0], dtype=dtype)
                neg_zero = torch.tensor([-0.0], dtype=dtype)
                self.assertEqual(self.mod._max_ulp_diff(pos_zero, neg_zero), 1)

    def test_opposite_sign_extremes_do_not_overflow(self):
        # float64: +max vs -max exceeds signed int64 range (~1.84e19).
        fmax = torch.finfo(torch.float64).max
        pos = torch.tensor([fmax], dtype=torch.float64)
        neg = torch.tensor([-fmax], dtype=torch.float64)
        pos_bits = struct.unpack(">Q", struct.pack(">d", fmax))[0]
        expected_f64_ulps = 2 * pos_bits + 1
        self.assertEqual(self.mod._max_ulp_diff(pos, neg), expected_f64_ulps)

        # int64: INT64_MAX - INT64_MIN == 2^64 - 1.
        i64_hi = torch.tensor([(1 << 63) - 1, -5], dtype=torch.int64)
        i64_lo = torch.tensor([-(1 << 63), 7], dtype=torch.int64)
        self.assertEqual(self.mod._max_ulp_diff(i64_hi, i64_lo), (1 << 64) - 1)

    def test_complex_integer_and_bool_dtypes(self):
        c64_a = torch.complex(torch.ones(5000, dtype=torch.float32), torch.ones(5000, dtype=torch.float32))
        c64_b = c64_a.clone()
        c64_b[4900] = torch.complex(
            _advance_ulps(torch.tensor([1.0], dtype=torch.float32), 2)[0],
            _advance_ulps(torch.tensor([1.0], dtype=torch.float32), 6)[0],
        )
        self.assertEqual(self.mod._max_ulp_diff(c64_a, c64_b), 6)

        c128_a = torch.complex(torch.ones(16, dtype=torch.float64), torch.ones(16, dtype=torch.float64))
        c128_b = c128_a.clone()
        c128_b[15] = torch.complex(
            _advance_ulps(torch.tensor([1.0], dtype=torch.float64), 4)[0],
            torch.tensor(1.0, dtype=torch.float64),
        )
        self.assertEqual(self.mod._max_ulp_diff(c128_a, c128_b), 4)

        for int_dtype in (torch.int32, torch.int16, torch.int8, torch.uint8):
            with self.subTest(dtype=int_dtype):
                a = torch.tensor([1, 2, 10], dtype=int_dtype)
                b = torch.tensor([1, 5, 2], dtype=int_dtype)
                self.assertEqual(self.mod._max_ulp_diff(a, b), 8)

        for unsigned_name, hi_val, lo_val in (
            ("uint16", (1 << 16) - 1, 0),
            ("uint32", (1 << 32) - 1, 0),
            ("uint64", (1 << 64) - 1, 0),
        ):
            u_dtype = getattr(torch, unsigned_name, None)
            if u_dtype is not None:
                with self.subTest(dtype=u_dtype):
                    a = torch.tensor([hi_val, 5], dtype=u_dtype)
                    b = torch.tensor([lo_val, 5], dtype=u_dtype)
                    self.assertEqual(self.mod._max_ulp_diff(a, b), hi_val - lo_val)

        self.assertEqual(
            self.mod._max_ulp_diff(torch.tensor([True, False]), torch.tensor([True, False])), 0
        )
        self.assertEqual(
            self.mod._max_ulp_diff(torch.tensor([True, False]), torch.tensor([True, True])), 1
        )
        self.assertEqual(
            self.mod._max_ulp_diff(torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.float32)), 0
        )

    def test_max_ulp_diff_rejects_nonfinite_floating_and_complex_values(self):
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            for bad in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(dtype=dtype, bad=bad):
                    a = torch.tensor([1.0, bad], dtype=dtype)
                    b = torch.tensor([1.0, bad], dtype=dtype)
                    with self.assertRaises(ValueError):
                        self.mod._max_ulp_diff(a, b)


class MultiGpuAuditMutantVerificationTests(unittest.TestCase):
    """Verify unsynchronized-cache mutant check requires exact race-detection signatures."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_multigpu_audit()

    def test_accepts_exact_bitwise_mismatch_and_numeric_corruption_signatures(self):
        msg_assert = "P0.5.side_stream.warm_pinned_cold_cuda: bitwise mismatch at flat index 0 (lhs=0x4059, rhs=0x0)"
        marker_assert = "P0_5_MUTANT_CAUGHT " + json.dumps(
            {
                "caught": True,
                "stage": "side_stream_cold_check",
                "mode": "warm_pinned_cold_cuda",
                "exc_type": "AssertionError",
                "message": msg_assert,
            },
            sort_keys=True,
        )
        res = self.mod._verify_unsync_cache_mutant_result(
            returncode=1,
            stdout=f"P0_5_COLD_SIDE_STREAM_ENTER\n{marker_assert}\n",
            stderr=f"Traceback...\nAssertionError: {msg_assert}\n",
        )
        self.assertTrue(res["caught"])
        self.assertEqual(res["detection_kind"], "python_check")
        self.assertEqual(res["exc_type"], "AssertionError")

        msg_val = "AvgModDiff1B must be finite"
        marker_val = "P0_5_MUTANT_CAUGHT " + json.dumps(
            {
                "caught": True,
                "stage": "side_stream_cold_check",
                "mode": "warm_pinned_cold_cuda",
                "exc_type": "ValueError",
                "message": msg_val,
            },
            sort_keys=True,
        )
        res_val = self.mod._verify_unsync_cache_mutant_result(
            returncode=1,
            stdout=f"P0_5_COLD_SIDE_STREAM_ENTER\n{marker_val}\n",
            stderr=f"Traceback...\nValueError: {msg_val}\n",
        )
        self.assertTrue(res_val["caught"])
        self.assertEqual(res_val["detection_kind"], "python_check")
        self.assertEqual(res_val["exc_type"], "ValueError")

    def test_accepts_cuda_fault_signature_only_strictly_inside_cold_side_stream_block(self):
        cuda_fault_cases = [
            (
                "sigabrt_device_side_assert",
                -6,
                "CUDA error: device-side assert triggered\nCUDA_ERROR_ASSERT\n",
            ),
            (
                "rc1_accelerator_error_illegal_access",
                1,
                "torch.AcceleratorError: CUDA error: an illegal memory access was encountered\n",
            ),
            (
                "rc134_cuda_error",
                134,
                "RuntimeError: CUDA error: misaligned address\n",
            ),
        ]
        for label, rc, err in cuda_fault_cases:
            with self.subTest(case=label, state="inside_block"):
                res = self.mod._verify_unsync_cache_mutant_result(
                    returncode=rc,
                    stdout="PREFLIGHT {}\nP0_5_COLD_SIDE_STREAM_ENTER\n",
                    stderr=err,
                )
                self.assertTrue(res["caught"])
                self.assertEqual(res["detection_kind"], "cuda_fault")
                self.assertEqual(res["returncode"], rc)

            with self.subTest(case=label, state="missing_entry_marker"):
                with self.assertRaises(AssertionError):
                    self.mod._verify_unsync_cache_mutant_result(
                        returncode=rc,
                        stdout="PREFLIGHT {}\n",
                        stderr=err,
                    )

            with self.subTest(case=label, state="after_exit_marker"):
                with self.assertRaises(AssertionError):
                    self.mod._verify_unsync_cache_mutant_result(
                        returncode=rc,
                        stdout="P0_5_COLD_SIDE_STREAM_ENTER\nP0_5_COLD_SIDE_STREAM_EXIT\n",
                        stderr=err,
                    )

    def test_rejects_arbitrary_crashes_and_unexpected_passes(self):
        # Planted negative controls: every non-race crash or exit 0 must fail verification,
        # even when occurring after P0_5_COLD_SIDE_STREAM_ENTER.
        enter = "P0_5_COLD_SIDE_STREAM_ENTER\n"
        bad_cases = [
            ("unexpected_pass_rc0", 0, enter + "P0_5_COLD_SIDE_STREAM_EXIT\n", ""),
            ("unlisted_rc", -11, enter, "CUDA error: device-side assert triggered\n"),
            ("kernel_log", -6, enter, "NVRM: Xid (PCI:0000:00:05): 43, pid=1234\n"),
            ("generic_error", 1, enter, "RuntimeError: CUDA error: invalid device ordinal\n"),
            ("generic_exception", 1, enter, "torch.AcceleratorError: invalid configuration\n"),
            ("import_error_before_enter", 1, "", "ModuleNotFoundError: No module named 'torch2fmodel'\n"),
            ("import_error_after_enter", 1, enter, "ImportError: cannot import name 'foo'\n"),
            ("cuda_oom_before_enter", 1, "", "torch.OutOfMemoryError: CUDA out of memory.\n"),
            ("cuda_oom_after_enter", 1, enter, "torch.OutOfMemoryError: CUDA out of memory.\n"),
            ("cuda_error_oom_after_enter", 1, enter, "RuntimeError: CUDA error: out of memory\n"),
            ("sigkill_oom_killer_after_enter", -9, enter, ""),
            ("preflight_failed", 1, "", "RuntimeError: PREFLIGHT FAILED: expected >= 2 CUDA devices\n"),
            ("unrelated_runtime_error_after_enter", 1, enter, "RuntimeError: unrelated failure\n"),
            ("sigabrt_empty_stderr_after_enter", -6, enter, ""),
            (
                "malformed_marker",
                1,
                enter + "P0_5_MUTANT_CAUGHT {not-valid-json\n",
                "AssertionError: P0.5.side_stream.warm_pinned_cold_cuda: bitwise mismatch\n",
            ),
            (
                "wrong_assertion_message",
                1,
                enter
                + "P0_5_MUTANT_CAUGHT "
                + json.dumps(
                    {
                        "caught": True,
                        "stage": "side_stream_cold_check",
                        "mode": "warm_pinned_cold_cuda",
                        "exc_type": "AssertionError",
                        "message": "P0.5 side-stream setup failed",
                    }
                )
                + "\n",
                "AssertionError: P0.5 side-stream setup failed\n",
            ),
            (
                "uncorroborated_marker_with_import_error_stderr",
                1,
                enter
                + "P0_5_MUTANT_CAUGHT "
                + json.dumps(
                    {
                        "caught": True,
                        "stage": "side_stream_cold_check",
                        "mode": "warm_pinned_cold_cuda",
                        "exc_type": "AssertionError",
                        "message": "P0.5.side_stream.warm_pinned_cold_cuda: bitwise mismatch at flat index 0",
                    }
                )
                + "\n",
                "ImportError: synthetic crash\n",
            ),
        ]
        for label, rc, out, err in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(AssertionError):
                    self.mod._verify_unsync_cache_mutant_result(rc, out, err)


class MultiGpuAuditCensusAndReplayTests(unittest.TestCase):
    """CPU checks of the operator census and replay operands (the replay needs two GPUs)."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_multigpu_audit()

    def _census(self, workload):
        """Run ``workload`` under the dispatch census and then under the profiler."""
        mod = self.mod
        recorded: set[str] = set()
        samples: dict = {}

        class _Census(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                recorded.add(str(func))
                signature = mod._signature(str(func), args, kwargs)
                if str(func) in mod._BACKWARD_IN_PLACE and signature not in samples:
                    samples[signature] = (func, *mod._clone_call(args, kwargs))
                return func(*args, **kwargs)

        with _Census():
            workload()
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            workload()
        return prof.events(), recorded, samples

    def test_replay_signature_separates_layouts_aliases_and_scalars(self):
        def key(*args, op="aten.add.Tensor"):
            return self.mod._signature(op, args, {})

        base = torch.arange(64, dtype=torch.float32)
        grid = base.reshape(8, 8)
        calls = [
            key(grid, grid.clone()),
            key(grid, grid),  # shared storage
            key(grid.t(), grid.clone()),  # strides
            key(base[:4], base[:4].clone()),  # shape
            key(base[1:5], base[:4].clone()),  # storage offset alignment
            key(grid, 1.0),
            key(grid, 2.0),  # scalar value
            key(grid, [1, 2, 3, 4, 5]),
            key(grid, [1, 2, 3, 4, 6]),
        ]
        self.assertEqual(len(set(calls)), len(calls))

        select = "aten.select.int"
        self.assertEqual(key(grid, 0, 3, op=select), key(grid, 0, 5, op=select))
        self.assertNotEqual(key(grid, 0, 3, op=select), key(grid, 1, 3, op=select))

    def test_saved_calls_name_memory_formats_and_restore_them(self):
        key = ("aten.clone.default",)
        kwargs = {"memory_format": torch.contiguous_format}
        entries = self.mod._replay_entries({key: (None, (torch.ones(2), torch.preserve_format), kwargs)})
        # The CUDA image could not pickle a memory format, so none may reach torch.save.
        self.assertIsInstance(entries[0]["args"][1], str)
        self.assertIsInstance(entries[0]["kwargs"]["memory_format"], str)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ops.pt"
            torch.save(entries, path)
            entry = self.mod._load_entries(path, "cpu")[0]
        self.assertIs(entry["args"][1], torch.preserve_format)
        self.assertIs(entry["kwargs"]["memory_format"], torch.contiguous_format)

    def test_loading_moves_a_saved_cuda_storage_by_device_index(self):
        seen = []

        def fake_load(path, map_location, **_):
            map_location(SimpleNamespace(cuda=seen.append), "cuda:0")
            return []

        original = torch.load
        torch.load = fake_load
        self.addCleanup(setattr, torch, "load", original)
        self.mod._load_entries(Path("unused"), "cuda:1")
        self.assertEqual([(type(i), i) for i in seen], [(int, 1)])

    def test_replay_keys_separate_a_bare_device_and_undefined_gradients(self):
        def key(device):
            return self.mod._signature("aten.zeros.default", ([2],), {"device": device})

        # A bare "cuda" means the current device, so an indexed call must not stand in for it.
        self.assertNotEqual(key(torch.device("cuda")), key(torch.device("cuda", 1)))
        self.assertNotEqual(key(torch.device("cuda", 0)), key(torch.device("cuda", 1)))

        def on(index):
            # We need no GPU, because the key reads only the device that a tensor names.
            named = type("Named", (torch.Tensor,), {"device": torch.device("cuda", index)})
            return self.mod._signature("aten.neg.default", (torch.ones(2).as_subclass(named),), {})

        self.assertEqual(on(0), on(0))
        self.assertNotEqual(on(0), on(1))
        bare = {"device": torch.device("cuda")}
        self.assertEqual(self.mod._retarget_devices(bare, torch.device("cuda", 1)), bare)

        # Double backward passes a tensor without storage for an undefined gradient.
        zero = torch._efficientzerotensor((2, 3), dtype=torch.float64)
        ones = torch.ones(2, 3, dtype=torch.float64)
        self.assertNotEqual(self.mod._signature("aten.neg.default", (zero,), {}),
                            self.mod._signature("aten.neg.default", (ones,), {}))
        wide = torch._efficientzerotensor((3, 2), dtype=torch.float64)
        self.assertNotEqual(self.mod._signature("aten.neg.default", (zero,), {}),
                            self.mod._signature("aten.neg.default", (wide,), {}))
        (copy,), _ = self.mod._clone_call((zero,), {})
        self.assertTrue(torch.equal(copy, torch.zeros_like(ones)) and not copy._is_zerotensor())
        self.assertEqual(copy.dtype, torch.float64)

    def test_profiler_ops_accept_helpers_but_only_the_engine_may_write_in_place(self):
        engine = SimpleNamespace(name="autograd::engine::evaluate_function: SomeBackward0", cpu_parent=None)
        node = SimpleNamespace(name="SomeBackward0", cpu_parent=engine)
        caller = SimpleNamespace(name="caller", cpu_parent=None)

        def missed(name, parent):
            event = SimpleNamespace(name=name, cpu_parent=parent)
            return self.mod._unrecorded_profiler_ops([event], set(self.mod._BACKWARD_IN_PLACE))

        for name in ("as_strided", "empty", "to", "detach_", "reshape", "_reshape_alias", "resolve_conj"):
            self.assertEqual(missed(f"aten::{name}", None), [], name)
        self.assertEqual(missed("aten::gather", None), ["aten::gather"])
        for name, _ in self.mod._BACKWARD_IN_PLACE.values():
            self.assertEqual(missed(f"aten::{name}", node), [], name)
            for parent in (None, caller):
                self.assertEqual(missed(f"aten::{name}", parent), [f"aten::{name}"], name)
        # The engine accumulates gradients itself, so an add_ inside a backward node is ordinary.
        self.assertEqual(missed("aten::add_", engine), [])
        for parent in (None, caller, node):
            self.assertEqual(missed("aten::add_", parent), ["aten::add_"])

    def test_replay_that_dies_later_reports_the_earlier_failures(self):
        ops = ["aten.add.Tensor", "aten.mul.Tensor", "aten.sub.Tensor"]

        def fake_run(command, **_):
            cell = command[command.index("_cell") + 1]
            out, code = "", 0
            if cell == "P0.2_census":
                Path(command[-1]).write_text(json.dumps({"replay_ops": ops}))
            elif cell.startswith("P0.2_ctrl_"):
                out = "CTRL_RESULT " + json.dumps({"caught": True, "passed": True})
            elif command[-1] == "0":
                rows = ({"op": ops[0], "status": "OK"},
                        {"op": ops[1], "status": "FAILED_EXCEPTION", "error": "device lost"})
                out = "".join(f"TRY_IDX {i} {row['op']}\nREPLAY_ROW {json.dumps(row)}\n" for i, row in enumerate(rows))
                code = 2
            else:
                code = 1
            return subprocess.CompletedProcess(command, code, out, "RuntimeError: cannot load")

        original = self.mod.subprocess
        self.mod.subprocess = SimpleNamespace(run=fake_run)
        self.addCleanup(setattr, self.mod, "subprocess", original)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(
                RuntimeError, "(?s)cannot load.*Earlier failures.*device lost") as raised:
            self.mod.run_p0_2_orchestrated(Path(tmp))
        self.assertNotIn(ops[0], str(raised.exception))

    def test_replay_that_dies_before_its_first_call_stops_the_cell(self):
        replays = []

        def fake_run(command, **_):
            cell = command[command.index("_cell") + 1]
            out, code = "", 0
            if cell == "P0.2_census":
                Path(command[-1]).write_text(json.dumps({"replay_ops": ["aten.add.Tensor"] * 3}))
            elif cell.startswith("P0.2_ctrl_"):
                out = "CTRL_RESULT " + json.dumps({"caught": True, "passed": True})
            else:
                replays.append(cell)
                code = 1
            return subprocess.CompletedProcess(command, code, out, "TypeError: load failed")

        original = self.mod.subprocess
        self.mod.subprocess = SimpleNamespace(run=fake_run)
        self.addCleanup(setattr, self.mod, "subprocess", original)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "before its first call"):
            self.mod.run_p0_2_orchestrated(Path(tmp))
        self.assertEqual(replays, ["P0.2_replay_batch"])

    def test_replay_that_exits_cleanly_without_a_row_for_every_op_fails_the_cell(self):
        ops = ["aten.add.Tensor", "aten.mul.Tensor", "aten.sub.Tensor"]
        saved = list(ops)

        def fake_run(command, **_):
            cell = command[command.index("_cell") + 1]
            if cell == "P0.2_census":
                census = dict.fromkeys(
                    ["l1_count", "l2_signature_count", "profiler_aten_count", "regimes_seen",
                     "planted_backward_canary"], 0)
                census.update(replay_ops=ops, l2_unique_ops=ops, unrecorded_profiler_ops=[])
                Path(command[-1]).write_text(json.dumps(census))
                out = ""
            elif cell.startswith("P0.2_ctrl_"):
                out = "CTRL_RESULT " + json.dumps({"caught": True, "passed": True})
            else:
                out = "".join(
                    f"TRY_IDX {i} {op}\nREPLAY_ROW " + json.dumps({"op": op, "status": "OK"}) + "\n"
                    for i, op in enumerate(saved[int(command[-1]):])
                )
            return subprocess.CompletedProcess(command, 0, out, "")

        original = self.mod.subprocess
        self.mod.subprocess = SimpleNamespace(run=fake_run)
        self.addCleanup(setattr, self.mod, "subprocess", original)

        def run():
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                return self.mod.run_p0_2_orchestrated(Path(tmp))

        self.assertEqual(run()["replay_non_ldexp"]["passed"], 3)
        del saved[1]  # the child never sees one op, yet exits 0
        with self.assertRaisesRegex(AssertionError, "2 replay rows for 3 recorded ops"):
            run()

    def test_saved_operands_keep_values_layout_and_shared_storage(self):
        base = torch.arange(32, dtype=torch.int64)
        view = base[3:19].reshape(4, 4).t()
        args, kwargs = self.mod._clone_call((view, base), {"device": torch.device("cpu")})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ops.pt"
            torch.save([{"op": "aten.add.Tensor", "args": args, "kwargs": kwargs}], path)
            (entry,) = self.mod._load_entries(path, "cpu")
        (a, b), _ = self.mod._clone_call(entry["args"], entry["kwargs"])
        self.assertTrue(torch.equal(a, view) and torch.equal(b, base))
        self.assertEqual((a.stride(), a.storage_offset()), (view.stride(), view.storage_offset()))
        self.assertEqual(a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr())
        self.assertEqual(entry["kwargs"], {"device": torch.device("cpu")})
        cuda0, cuda1 = torch.device("cuda", 0), torch.device("cuda", 1)
        self.assertEqual(self.mod._retarget_devices({"device": cuda0}, cuda1), {"device": cuda1})

    def test_census_diff_reports_unrecorded_profiler_ops(self):
        reference, test = self.mod._make_non_saturated_pcm_batch(length=12_288)
        reference, test = reference[:1], test[:1]
        generator = torch.Generator().manual_seed(7)
        tangent = torch.rand(test.shape, dtype=torch.float64, generator=generator)

        def workload():
            leaf = test.clone().requires_grad_(True)
            score = score_batch(reference, leaf, chunk_frames=3)
            (gradient,) = torch.autograd.grad(score.raw.sum(), leaf, create_graph=True)
            torch.autograd.grad((gradient * tangent).sum(), leaf)

        events, recorded, samples = self._census(workload)
        self.assertEqual(self.mod._unrecorded_profiler_ops(events, recorded), [])

        # A CUDA kernel can call ops inside an in-place write that the CPU profile lacks.
        writes = {f"aten::{name}" for name, _ in self.mod._BACKWARD_IN_PLACE.values()}
        writes.add("aten::add_")
        inside = [
            SimpleNamespace(name="aten::kernel_inner", cpu_parent=e)
            for e in events
            if e.name in writes
        ]
        self.assertGreaterEqual(
            {e.cpu_parent.name for e in inside}, {"aten::scatter_add_", "aten::add_"}
        )
        self.assertEqual(self.mod._unrecorded_profiler_ops([*events, *inside], recorded), [])

        # gather, clamp, le and where each call an idle op such as aten::to inside.
        # unfold_backward calls as_strided directly and then runs its own kernel.
        for op in ("gather", "clamp", "le", "where", "unfold_backward"):
            kept = {r for r in recorded if not r.startswith(f"aten.{op}.")}
            self.assertNotEqual(kept, recorded, op)
            self.assertIn(f"aten::{op}", self.mod._unrecorded_profiler_ops(events, kept))

        # Recording what unfold_backward calls must not cover its own kernel.
        inner = {
            e.name
            for e in events
            if e.cpu_parent is not None and e.cpu_parent.name == "aten::unfold_backward"
        }
        self.assertIn("aten::as_strided", inner)
        self.assertTrue(inner - self.mod._IDLE_PROFILER_OPS, inner)
        kept = {r for r in recorded if not r.startswith("aten.unfold_backward.")}
        kept |= {f"aten.{name.removeprefix('aten::')}.default" for name in inner}
        self.assertIn("aten::unfold_backward", self.mod._unrecorded_profiler_ops(events, kept), inner)

        # CUDA gather and scatter kernels call as_strided, which the workload records.
        self.assertIn("aten.as_strided.default", recorded)
        for op in ("gather", "scatter_add"):
            names = {f"aten::{op}", f"aten::{op}_"}
            viewed = [
                SimpleNamespace(name="aten::as_strided", cpu_parent=e)
                for e in events
                if e.name in names
            ]
            self.assertTrue(viewed, op)
            kept = {r for r in recorded if r.split(".")[1] not in (op, f"{op}_")}
            missed = self.mod._unrecorded_profiler_ops([*events, *viewed], kept)
            self.assertLessEqual({e.cpu_parent.name for e in viewed}, set(missed), op)

        # The census replays autograd's in-place backward writes on their twins' operands.
        replayed = set()
        for op_name, func, args, kwargs in self.mod._backward_in_place_replays(samples):
            _, name, _ = op_name.split(".")
            # Torch 2.13 also records some in-place forms directly, so drop both.
            kept = {r for r in recorded if r.split(".")[1] not in (name, name[:-1])}
            self.assertIn(f"aten::{name}", self.mod._unrecorded_profiler_ops(events, kept))
            func(*self.mod._clone_call(args, kwargs)[0], **kwargs)
            replayed.add(op_name)
        self.assertIn("aten.scatter_add_.default", replayed)

        entries = {entry["op"] for entry in self.mod._replay_entries(samples)}
        self.assertLessEqual(replayed | {"aten.add_.Tensor"}, entries)

    def test_census_verdict_fails_on_unrecorded_ops_and_replay_failures(self):
        self.mod._check_p0_2_verdict([], [])
        with self.assertRaisesRegex(AssertionError, "did not record"):
            self.mod._check_p0_2_verdict(["aten::gather"], [])
        with self.assertRaisesRegex(AssertionError, "device-shift replay"):
            self.mod._check_p0_2_verdict([], [{"op": "aten.add.Tensor"}])


class MultiGpuAuditCliAndCellSelectionTests(unittest.TestCase):
    """Verify empty or invalid --cells / --versions can never exit 0 vacuously."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_multigpu_audit()

    def test_parse_cells_arg_accepts_valid_and_rejects_empty_or_invalid(self):
        self.assertEqual(self.mod._parse_cells_arg("all"), list(self.mod.ALL_CELLS))
        self.assertEqual(self.mod._parse_cells_arg("P0.1, P0.5"), ["P0.1", "P0.5"])

        for bad in ("", "   ", ",", "P0.1,,P0.2", "P0.99", "all,P0.1", "P0.1,P0.1", "bogus"):
            with self.subTest(raw=bad):
                with self.assertRaises(ValueError):
                    self.mod._parse_cells_arg(bad)

    def test_run_cells_local_rejects_empty_and_unknown_cells(self):
        with self.assertRaises(ValueError):
            self.mod.run_cells_local([])
        with self.assertRaises(ValueError):
            self.mod.run_cells_local(["INVALID"])

    def test_staging_excludes_uncommitted_edits_and_resolves_requested_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()

            def git(*args):
                return subprocess.run(
                    ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                     "-c", "commit.gpgsign=false", *args],
                    check=True, cwd=root, capture_output=True, text=True,
                ).stdout.strip()

            git("init", "-q")
            for name in ("torch2fmodel", "tests", "tools", "scripts", "examples"):
                (root / name).mkdir()
                (root / name / "probe").write_text("original")
            for name in ("pyproject.toml", "PACKAGE.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "uv.lock", ".python-version"):
                (root / name).touch()
            git("add", ".")
            git("commit", "-qm", "first")
            first = git("rev-parse", "HEAD")
            archive = Path(tmp) / "source.tar.gz"
            self.assertEqual(self.mod._stage_repo(root, archive, "HEAD"), (first, False))
            (root / "tools/probe").write_text("second")
            git("commit", "-qam", "second")
            (root / "tools/probe").write_text("dirty")
            (root / "tools/untracked").touch()
            self.assertEqual(self.mod._stage_repo(root, archive, "HEAD~1"), (first, True))
            with tarfile.open(archive) as payload:
                self.assertEqual(payload.extractfile("tools/probe").read(), b"original")
                self.assertNotIn("tools/untracked", payload.getnames())
                self.assertIn("examples/probe", payload.getnames())
            with self.assertRaises(subprocess.CalledProcessError):
                self.mod._stage_repo(root, archive, "unknown-revision")

    def test_main_cli_exits_nonzero_on_empty_or_invalid_cells_and_versions(self):
        bad_invocations = [
            ["run", "--cells", ""],
            ["run", "--cells", " , "],
            ["run", "--cells", "P0.99"],
            ["modal", "--cells", ""],
            ["modal", "--cells", "P0.1,P0.1"],
            ["modal", "--dry-run", "--timeout", "901"],
            ["modal", "--dry-run", "--timeout", "0"],
            ["ldexp-repro", "--versions", ""],
            ["ldexp-repro", "--versions", " , "],
        ]
        for argv in bad_invocations:
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf):
                    with self.assertRaises(SystemExit) as cm:
                        self.mod.main(argv)
                self.assertNotEqual(cm.exception.code, 0)


class MultiGpuAuditGraphCaptureCacheStateTests(unittest.TestCase):
    """Verify graph-capture cache-state labeling distinguishes process-cold vs warm-pinned."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_multigpu_audit()

    def test_cache_state_classification_distinguishes_all_states_on_real_caches(self):
        caches = tuple(
            (f"table_{i}", reducers._CudaTableCache(lambda idx=i: torch.tensor([float(idx)], dtype=torch.float64)))
            for i in range(3)
        )

        # 1. Freshly constructed caches: genuine process-cold (both _cache and _pinned empty).
        snap_cold = self.mod._cuda_cache_state_snapshot(caches)
        self.assertEqual(self.mod._classify_cuda_cache_state(snap_cold), "process-cold")

        # Planted control: transfer_capturing() on genuinely process-cold cache must raise warmup RuntimeError.
        with self.assertRaisesRegex(
            RuntimeError, "cannot be staged for the first time during CUDA graph capture"
        ):
            caches[0][1].transfer_capturing(torch.device("cpu"))

        # 2. Populate both _cache and _pinned: fully warm.
        dev_key = torch.device("cuda", 1)
        for _, cache in caches:
            with cache._lock:
                cache._pinned[()] = torch.tensor([1.0], dtype=torch.float64)
                cache._cache[(dev_key,)] = torch.tensor([1.0], dtype=torch.float64)
        snap_warm = self.mod._cuda_cache_state_snapshot(caches)
        self.assertEqual(self.mod._classify_cuda_cache_state(snap_warm), "fully warm")

        # 3. After cache_clear(): GPU _cache is cleared while _pinned is retained -> warm-pinned / cold-CUDA.
        for _, cache in caches:
            cache.cache_clear()
        snap_warm_pinned = self.mod._cuda_cache_state_snapshot(caches)
        self.assertEqual(self.mod._classify_cuda_cache_state(snap_warm_pinned), "warm-pinned / cold-CUDA")
        self.assertNotEqual(self.mod._classify_cuda_cache_state(snap_warm_pinned), "process-cold")

        # 4. Planted mixed-state control: one cache populated while others remain cleared.
        with caches[0][1]._lock:
            caches[0][1]._cache[(dev_key,)] = torch.tensor([1.0], dtype=torch.float64)
        snap_mixed = self.mod._cuda_cache_state_snapshot(caches)
        self.assertEqual(self.mod._classify_cuda_cache_state(snap_mixed), "mixed")


if __name__ == "__main__":
    unittest.main()

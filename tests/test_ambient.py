"""Ambient process state: settings that must not change a score, and state a call must not change."""
import ast
import gc
import itertools
import math
import subprocess
import sys
import unittest
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch

import torch2fmodel as twof
from torch2fmodel.power import _calibrated_window_cpu

# The fixture is source so that a fresh interpreter can rebuild the same inputs.
FIXTURE = """
import torch
def fixture():
    g = torch.Generator().manual_seed(322)
    pcm = torch.randint(-9000, 9001, (3, 2, 6 * 1024 + 300), generator=g)
    pcm[0, :, :700] = 0
    pcm[1, 1, :2500] = 0
    pcm[2, :, 4000:] = 0
    target = pcm.double() / 32768
    noise = 0.03 * torch.randn(target.shape, generator=g, dtype=torch.float64)
    preds = (target + noise).clamp(-1, 1)
    preds[0, 0, 900:1000] = 2.0 ** -1070  # float64 subnormals survive scaling by 32768
    return preds, target
"""
namespace = {}
exec(FIXTURE, namespace)
fixture = namespace["fixture"]


POOL = FIXTURE + """
import sys
from concurrent.futures import ThreadPoolExecutor
import torch2fmodel
preds, target = fixture()
jobs = [(preds[i % 3], target[i % 3]) for i in range(12)]
with ThreadPoolExecutor(max_workers=4) as pool:
    scores = pool.map(lambda job: torch2fmodel.two_f_model(*job, channel_dim=-2).item(), jobs)
    print(*(x.hex() for x in scores))
"""


def in_fresh_interpreter(code):
    run = subprocess.run([sys.executable, "-I", "-X", "faulthandler", "-W", "ignore", "-c", code],
                         capture_output=True, text=True, timeout=120)
    return run.returncode, run.stdout.split(), run.stderr[-1500:]


def snapshot():
    return (torch.get_rng_state(), torch.get_num_threads(), torch.get_num_interop_threads(),
            torch.get_default_dtype(), list(warnings.filters), torch.is_grad_enabled(),
            torch.are_deterministic_algorithms_enabled(), torch.is_inference_mode_enabled())


def score(preds, target):
    return twof.two_f_model(preds, target, channel_dim=-2)


class AmbientState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preds, cls.target = fixture()
        cls.expected = score(cls.preds, cls.target)
        # The fixture must reach interior scores on every row.
        if not ((cls.expected > 0) & (cls.expected < 100)).all():
            raise AssertionError(f"Expected interior scores, got {cls.expected}")

    def setUp(self):
        self.saved = snapshot()

    def tearDown(self):
        rng, threads, _, dtype, filters, grad, deterministic, _ = self.saved
        torch.set_rng_state(rng)
        torch.set_num_threads(threads)
        torch.set_default_dtype(dtype)
        warnings.filters[:] = filters
        torch.set_grad_enabled(grad)
        torch.use_deterministic_algorithms(deterministic)
        torch.set_flush_denormal(False)

    def assertBitwise(self, scores):
        self.assertEqual(scores.dtype, torch.float64)
        self.assertEqual(scores.tolist(), self.expected.tolist())

    def test_global_settings_leave_scores_bitwise_unchanged(self):
        # Default dtype, flush-denormal, intra-op thread count and deterministic mode on CPU.
        torch.set_default_dtype(torch.float64)
        self.assertBitwise(score(self.preds, self.target))
        torch.set_default_dtype(torch.float32)
        self.assertTrue(torch.set_flush_denormal(True))
        self.assertBitwise(score(self.preds, self.target))
        torch.set_flush_denormal(False)
        # OBSERVED bitwise equality across intra-op thread counts: the
        # reducers use cumsum, and this relies on the float64 GEMM in
        # _apply_grouping and the FFT not splitting their reduction axes by
        # thread count; a kernel change could break bitwise equality without
        # indicating a scorer defect.
        for threads in (1, 2, 3, 8):
            torch.set_num_threads(threads)
            self.assertBitwise(score(self.preds, self.target))
        torch.set_num_threads(self.saved[1])
        torch.use_deterministic_algorithms(True)
        self.assertBitwise(score(self.preds, self.target))

    def test_autocast_and_autograd_modes(self):
        # CPU bfloat16 autocast and autograd / inference context managers.
        single = score(self.preds.float(), self.target.float())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertBitwise(score(self.preds, self.target))
            self.assertEqual(score(self.preds.float(), self.target.float()).tolist(), single.tolist())
        with torch.no_grad():
            self.assertBitwise(score(self.preds, self.target))
        with torch.inference_mode():
            self.assertBitwise(score(self.preds, self.target))
            frozen = self.preds.clone(), self.target.clone()
        self.assertTrue(torch.is_inference(frozen[0]))
        self.assertBitwise(score(*frozen))
        leaf = self.preds.clone().requires_grad_()
        with torch.no_grad(), torch.enable_grad():
            result = score(leaf, self.target)
        self.assertIsNotNone(result.grad_fn)
        self.assertBitwise(result.detach())
        with torch.inference_mode(), torch.enable_grad():
            self.assertBitwise(score(leaf, self.target))

    def test_scoring_leaves_process_state_unchanged(self):
        # Process-state isolation in this process, including a backward pass and a rejected input.
        leaf = self.preds.clone().requires_grad_()
        score(leaf, self.target).sum().backward()
        with self.assertRaises(ValueError):
            score(self.preds + 2, self.target)
        after = snapshot()
        self.assertTrue(torch.equal(after[0], self.saved[0]))
        self.assertEqual(after[1:], self.saved[1:])

    def test_interrupted_table_build_leaves_modes_with_the_callers_block(self):
        # A guard that the traceback keeps alive would switch the thread back into
        # other modes when it is released after the caller's block.
        # https://github.com/turian/torchzimtohrli/issues/257
        def run(stop):
            seen = 0

            def trace(frame, event, arg):
                nonlocal seen
                if event in ("call", "line", "return"):
                    seen += 1
                    if seen == stop:
                        sys.settrace(None)
                        raise KeyboardInterrupt
                return trace

            sys.settrace(trace)
            try:
                _calibrated_window_cpu.__wrapped__()  # Builds the table on every call.
            except KeyboardInterrupt as error:
                return seen, error
            finally:
                sys.settrace(None)
            return seen, None

        def modes():
            return torch.is_inference_mode_enabled(), torch.is_grad_enabled()

        for context in (nullcontext, torch.no_grad, torch.inference_mode):
            run(0)  # Warm up one-time imports and caches.
            # Each collection below then scans only what the sweep creates, not all of PyTorch.
            gc.freeze()
            self.addCleanup(gc.unfreeze)
            # One-time work can change the event count, so stop when a run ends first.
            for stop in itertools.count(1):
                with context():
                    entry = modes()
                    # A no_grad that the traceback keeps alive shows only when released in here.
                    _, kept = run(stop)
                    kept = None
                    gc.collect(0)
                    released = modes()
                    seen, kept = run(stop)
                    inside = modes()
                if seen < stop:
                    break
                with self.subTest(context=context.__name__, stop=stop):
                    self.assertIsNotNone(kept)
                    self.assertEqual((released, inside), (entry, entry))
                    self.assertEqual(modes(), (False, True))
                    kept = None
                    gc.collect()
                    self.assertEqual(modes(), (False, True))
            self.assertGreater(stop, 50)  # The sweep reached inside the table build.

    def test_every_table_builder_leaves_inference_mode_first(self):
        # A builder that forgets would cache inference tensors, which no later backward pass can save.
        builders = 0
        for path in Path(twof.__file__).parent.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.With):
                    entered = [ast.unparse(item.context_expr) for item in node.items]
                    if "_building_table()" in entered:
                        builders += 1
                        self.assertEqual(entered[:2], ["_exit_inference()", "_building_table()"], path.name)
        self.assertGreater(builders, 4)

    def test_fresh_interpreter_import_and_single_threads(self):
        # Inter-op thread count (which can only be set before parallel work) and process-state
        # isolation at import.
        code = FIXTURE + """
import warnings
before = (torch.get_rng_state(), torch.get_num_threads(), torch.get_default_dtype(), list(warnings.filters))
import torch2fmodel
after = (torch.get_rng_state(), torch.get_num_threads(), torch.get_default_dtype(), list(warnings.filters))
if not (torch.equal(before[0], after[0]) and before[1:] == after[1:]):
    raise AssertionError("import changed global state")
torch.set_num_interop_threads(1)
torch.set_num_threads(1)
print(*(x.hex() for x in torch2fmodel.two_f_model(*fixture(), channel_dim=-2).tolist()))
"""
        returncode, scores, stderr = in_fresh_interpreter(code)
        self.assertEqual(returncode, 0, stderr)
        self.assertEqual(scores, [x.hex() for x in self.expected.tolist()])

    def test_thread_pool_matches_serial(self):
        # Concurrent functional calls on distinct and shared inputs, in a
        # fresh interpreter so that a crash is reported rather than fatal.
        # On some hosted multi-core x86-64 runners, one call in the initial
        # cold 4-worker wave can differ from serial by ~1e-11 (~1e-13 relative,
        # far below the 4e-8 score budget) while subsequent repeats match
        # bit-for-bit; assert the preregistered 4e-8 score budget and report
        # any last-bit drift explicitly (https://github.com/turian/torch2fmodel/issues/360).
        returncode, scores, stderr = in_fresh_interpreter(POOL)
        print("thread pool exit status", returncode)
        self.assertEqual(returncode, 0, stderr)
        expected_vals = self.expected.tolist() * 4
        self.assertEqual(len(scores), len(expected_vals), stderr)
        diffs = []
        for idx, (got_hex, exp_val) in enumerate(zip(scores, expected_vals, strict=True)):
            got_val = float.fromhex(got_hex)
            self.assertTrue(math.isfinite(got_val), f"non-finite worker score at index {idx}: {got_hex}")
            delta = abs(got_val - exp_val)
            self.assertLessEqual(
                delta,
                4e-8,
                f"worker score at index {idx} drifted by {delta:.3e} "
                f"(got {got_hex}, expected {exp_val.hex()})",
            )
            if got_hex != exp_val.hex():
                diffs.append((idx, got_hex, exp_val.hex(), delta))
        if diffs:
            print("thread pool bitwise drift within 4e-8 budget:", diffs)

    def test_torch_alone_in_a_worker_thread(self):
        # Control for the crash above: one Torch view operation on one worker thread.
        code = """
import threading, torch
x = torch.arange(6.0).reshape(2, 3)
worker = threading.Thread(target=lambda: print(x.movedim(0, 1).sum().item()))
worker.start()
worker.join()
"""
        returncode, output, stderr = in_fresh_interpreter(code)
        print("Torch worker-thread control exit status", returncode)
        self.assertEqual((returncode, output), (0, ["15.0"]), stderr)

"""Ambient process state: settings that must not change a score, and state a call must not change."""
import subprocess
import sys
import unittest
import warnings

import torch

import torch2fmodel as twof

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
mode = sys.argv[1]
preds, target = fixture()
jobs = [(preds[i % 3], target[i % 3]) for i in range(12)]
score = lambda job: torch2fmodel.two_f_model(*job, channel_dim=-2).item()
if mode == "after-8-threads":
    threads = torch.get_num_threads()
    torch.set_num_threads(8)
    score(jobs[0])
    torch.set_num_threads(threads)
if mode == "main-thread":
    scores = [score(job) for job in jobs]
else:
    with ThreadPoolExecutor(max_workers=1 if mode == "one-worker" else 4) as pool:
        scores = list(pool.map(score, jobs))
print(*(x.hex() for x in scores))
"""


def snapshot():
    return (torch.get_rng_state(), torch.get_num_threads(), torch.get_num_interop_threads(),
            torch.get_default_dtype(), list(warnings.filters), torch.is_grad_enabled(),
            torch.are_deterministic_algorithms_enabled(), torch.is_inference_mode_enabled())


def score(preds, target):
    return twof.two_f_model(preds, target, channel_dim=-2)


class AmbientState(unittest.TestCase):
    def setUp(self):
        self.saved = snapshot()
        self.preds, self.target = fixture()
        self.expected = score(self.preds, self.target)
        # The fixture must reach interior scores on every row.
        self.assertTrue(((self.expected > 0) & (self.expected < 100)).all())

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
        # A1, A2, A3 (intra-op), A4 (CPU).
        torch.set_default_dtype(torch.float64)
        self.assertBitwise(score(self.preds, self.target))
        torch.set_default_dtype(torch.float32)
        self.assertTrue(torch.set_flush_denormal(True))
        self.assertBitwise(score(self.preds, self.target))
        torch.set_flush_denormal(False)
        for threads in (1, 2, 3, 8):
            torch.set_num_threads(threads)
            self.assertBitwise(score(self.preds, self.target))
        torch.set_num_threads(self.saved[1])
        torch.use_deterministic_algorithms(True)
        self.assertBitwise(score(self.preds, self.target))

    def test_autocast_and_autograd_modes(self):
        # A5 (CPU bfloat16) and A6.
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
        # A9 in this process, including a backward pass and a rejected input.
        leaf = self.preds.clone().requires_grad_()
        score(leaf, self.target).sum().backward()
        with self.assertRaises(ValueError):
            score(self.preds + 2, self.target)
        after = snapshot()
        self.assertTrue(torch.equal(after[0], self.saved[0]))
        self.assertEqual(after[1:], self.saved[1:])

    def test_fresh_interpreter_import_and_single_threads(self):
        # A3 (inter-op threads can only be set before parallel work) and A9 at import.
        code = FIXTURE + """
import warnings
before = (torch.get_rng_state(), torch.get_num_threads(), torch.get_default_dtype(), list(warnings.filters))
import torch2fmodel
after = (torch.get_rng_state(), torch.get_num_threads(), torch.get_default_dtype(), list(warnings.filters))
assert torch.equal(before[0], after[0]) and before[1:] == after[1:], "import changed global state"
torch.set_num_interop_threads(1)
torch.set_num_threads(1)
print(*(x.hex() for x in torch2fmodel.two_f_model(*fixture(), channel_dim=-2).tolist()))
"""
        run = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", code],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.split(), [x.hex() for x in self.expected.tolist()])

    def test_thread_pool_matches_serial(self):
        # F5: concurrent functional calls on distinct and shared inputs. Each
        # mode runs in a fresh interpreter so that a crash is reported, not fatal.
        serial = [x.hex() for x in self.expected.tolist() * 4]
        outcomes = {}
        for mode in ("four-workers", "one-worker", "after-8-threads", "main-thread"):
            run = subprocess.run(
                [sys.executable, "-I", "-X", "faulthandler", "-W", "ignore", "-c", POOL, mode],
                capture_output=True, text=True, timeout=120)
            outcomes[mode] = (run.returncode, run.stdout.split() == serial, run.stderr[-2500:])
        print("thread pool", sys.version, torch.__version__,
              {mode: outcome[:2] for mode, outcome in outcomes.items()})
        self.assertEqual({mode: outcome[:2] for mode, outcome in outcomes.items()},
                         dict.fromkeys(outcomes, (0, True)), outcomes)

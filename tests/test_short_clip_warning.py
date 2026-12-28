"""Check when we warn that a clip is short, where the warning points, and what it leaves alone."""
import importlib.util
import inspect
import marshal
import pickle
import subprocess
import sys
import unittest
import warnings

import torch
import torch2fmodel as twof
from torch.utils.checkpoint import checkpoint
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.reducers import MODULATION_DELAY_FRAMES

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
LIMIT = 96_000


def pair(samples=2048):
    wave = ((torch.arange(samples) // 24) % 2 * 2 - 1).double() * 0.25
    return 0.5 * wave, wave


def caught(call, action="default"):
    """Return our warnings from one call, under a fresh copy of Python's own filter."""
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter(action)
        call()
    return [w for w in found if issubclass(w.category, twof.ShortClipWarning)]


def entry_points():
    calls = {
        "two_f_model": lambda p, t: twof.two_f_model(p, t),
        "two_f_model_details": lambda p, t: twof.two_f_model_details(reference=t, degraded=p),
        "straight_through": lambda p, t: two_f_model_details_straight_through(reference=t, degraded=p),
        "torch.func.grad": lambda p, t: torch.func.grad(twof.two_f_model)(p, t),
        "torch.func.jvp": lambda p, t: torch.func.jvp(lambda x: twof.two_f_model(x, t), (p,), (t,)),
        "torch.func.functionalize": lambda p, t: torch.func.functionalize(lambda: twof.two_f_model(p, t) * 1)(),
        "no_grad": lambda p, t: torch.no_grad()(twof.two_f_model)(p, t),
        "checkpoint": lambda p, t: checkpoint(twof.two_f_model, p, t, use_reentrant=False),
    }
    if HAS_TORCHMETRICS:
        from torchmetrics import MetricCollection

        calls |= {
            "TwoFModel.forward": lambda p, t: twof.TwoFModel()(p, t),
            "TwoFModel.update": lambda p, t: twof.TwoFModel().update(p, t),
            "MetricCollection": lambda p, t: MetricCollection([twof.TwoFModel()]).update(p, t),
        }
    return calls


class ShortClipWarnings(unittest.TestCase):
    def test_warns_below_two_seconds_whatever_the_batch_and_channels(self):
        for samples in (25_599, 25_600, LIMIT - 1, LIMIT):
            p, t = pair(samples)
            for shape, channel_dim in (((), None), ((3,), None), ((2,), -2), ((3, 2), -2), ((3, 2), -1)):
                with self.subTest(samples=samples, shape=shape, channel_dim=channel_dim):
                    x, y = (a.expand(*shape, samples) for a in (p, t))
                    if channel_dim == -1:
                        x, y = x.movedim(-1, -2), y.movedim(-1, -2)
                    found = caught(lambda: twof.two_f_model(x, y, channel_dim=channel_dim))
                    self.assertEqual(len(found), samples < LIMIT)

    def test_the_text_states_what_the_scorer_does(self):
        warning, = caught(lambda: twof.two_f_model(*pair()))
        text = str(warning.message)
        for part in ("Short clip, below 2 seconds", "AvgModDiff1B", "0.512 s (24,576 samples)", "Below 25,600 samples",
                     "still matches McGill", "https://github.com/turian/torch2fmodel#the-good"):
            self.assertIn(part, text)
        self.assertEqual(MODULATION_DELAY_FRAMES * 1024, 24_576)
        for samples, frames in ((25_599, 0), (25_600, 1)):
            p, t = pair(samples)
            _, coverage = twof.two_f_model_details(reference=t, degraded=p, return_coverage=True)
            self.assertEqual(coverage.modulation_eligible_frames.item(), frames)

    def test_the_warning_can_be_sent_to_another_process(self):
        # pytest-xdist sends str(warning) and accepts only a plain str, as marshal does.
        message = caught(lambda: twof.two_f_model(*pair()))[0].message
        text = str(message)
        self.assertIs(type(text), str)
        self.assertEqual(marshal.loads(marshal.dumps(text)), text)
        self.assertIn(text, {"" + text[:1] + text[1:]})
        again = pickle.loads(pickle.dumps(message))
        self.assertIs(type(again), twof.ShortClipWarning)
        self.assertEqual((again.args, str(again)), (message.args, text))

    def test_it_names_a_package_whose_name_starts_like_ours(self):
        p, t = pair()
        for name in ("torch_tools.scores", "torch2fmodel_extras", "torchmetrics_plus"):
            scope = {"__name__": name, "score": twof.two_f_model, "p": p, "t": t}
            code = compile("def run():\n    return score(p, t)\n", name, "exec")
            exec(code, scope)
            warning, = caught(scope["run"])
            self.assertEqual((warning.filename, warning.lineno), (name, 2))

    def test_each_entry_point_names_the_line_of_its_caller(self):
        p, t = pair()
        for name, call in entry_points().items():
            with self.subTest(name):
                warning, = caught(lambda: call(p, t))
                self.assertEqual(warning.filename, __file__)
                lines, first = inspect.getsourcelines(call)
                self.assertIn(warning.lineno, range(first, first + len(lines)))

    def test_one_line_warns_once_and_a_filter_still_sees_each_call(self):
        def loop():
            for samples in (2048, 4096, 30_000):
                twof.two_f_model(*pair(samples))

        def two_lines():
            twof.two_f_model(*pair())
            twof.two_f_model(*pair())

        self.assertEqual(len(caught(loop)), 1)
        self.assertEqual(len(caught(two_lines)), 2)
        self.assertEqual(len(caught(loop, "always")), 3)

    def test_a_script_prints_one_message_and_a_filter_silences_it(self):
        code = ("import warnings, torch, torch2fmodel as twof\n{}\n"
                "for n in (2048, 4096):\n    twof.two_f_model(torch.zeros(n), torch.zeros(n))\n")
        silence = "warnings.filterwarnings('ignore', category=twof.ShortClipWarning)"
        for line, expected in (("", 1), (silence, 0)):
            result = subprocess.run([sys.executable, "-I", "-c", code.format(line)], capture_output=True, text=True,
                                    timeout=120, check=True)
            self.assertEqual(result.stderr.count("ShortClipWarning"), expected, result.stderr)
            self.assertEqual(result.stdout, "")

    def test_an_invalid_input_raises_its_own_error_without_a_warning(self):
        p, t = pair()

        def call():
            for bad in (p[:-1], p.long(), p * torch.nan):
                with self.assertRaises((TypeError, ValueError)):
                    twof.two_f_model(bad, t)

        self.assertEqual(caught(call), [])

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_a_warning_raised_as_an_error_leaves_the_metric_unchanged(self):
        def state(metric):
            return {name: value.clone() if isinstance(value, torch.Tensor) else value
                    for name, value in vars(metric).items()
                    if name in ("sum_score", "total", "_update_count", "_computed", "_forward_cache", "_to_sync",
                                "_should_unsync", "_is_synced", "_enable_grad", "_forward_calls", "_inside_forward")}

        long, short = pair(LIMIT), pair()
        metric = twof.TwoFModel()
        metric(*long)
        expected = metric.compute()
        before = state(metric)
        for call in (metric.update, metric.forward, metric):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with self.assertRaises(twof.ShortClipWarning):
                    call(*short)
            self.assertEqual(state(metric), before)
        metric.update(*long)
        self.assertEqual(metric.total.item(), 2)
        torch.testing.assert_close(metric.compute(), expected, rtol=0, atol=0)

    def test_a_symbolic_length_is_not_compared(self):
        from torch2fmodel.functional import _warn_short_clip

        class Symbol:
            def __lt__(self, other):
                raise AssertionError("a comparison would fix the exported length")

            __ge__ = __gt__ = __le__ = __lt__

        self.assertEqual(caught(lambda: _warn_short_clip(Symbol())), [])

    @unittest.skipIf(sys.version_info >= (3, 15), "torch.compile is not supported on Python 3.15+")
    def test_compiled_callers_warn_without_extra_graphs(self):
        # A fresh process, because compiling changes global state that other tests check.
        result = subprocess.run([sys.executable, "-c", _COMPILED], capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])


_COMPILED = r"""
import warnings
import torch
import torch2fmodel as twof

graphs = []

def backend(module, inputs):
    graphs.append(module)
    return module

def caller(x, t):
    x = x * 0.5
    score = twof.two_f_model(x, t)
    return score * 2

def run(samples, calls):
    # Return the graphs after each call, and our warnings.
    torch._dynamo.reset()
    graphs.clear()
    counts = []
    t = torch.sin(torch.arange(samples).double() / 10) / 2
    compiled = torch.compile(caller, backend=backend)
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        for _ in range(calls):
            assert torch.equal(compiled(t, t), caller(t, t))
            counts.append(len(graphs))
    return counts, [w for w in found if w.category is twof.ShortClipWarning]

import torch._dynamo
short, warned = run(2048, 3)
long, quiet = run(96_000, 3)
assert short == long and short[0] == short[-1] > 0, (short, long)
assert quiet == [] and len(warned) == 6, warned  # Each of the three calls also ran the eager control.
assert len({(w.filename, w.lineno) for w in warned}) == 1, [(w.filename, w.lineno) for w in warned]
assert warned[0].filename == "<string>" and warned[0].lineno == caller.__code__.co_firstlineno + 2, warned[0]

if hasattr(torch.export, "draft_export"):
    class Score(torch.nn.Module):
        def forward(self, x):
            return twof.two_f_model_details(reference=t, degraded=x).raw

    t = torch.sin(torch.arange(4096).double() / 10) / 2
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        program = torch.export.draft_export(Score(), (t / 2,)).module()
        ours = [w for w in found if w.category is twof.ShortClipWarning]
        assert ours and {w.filename for w in ours} == {"<string>"}, ours
        found.clear()
        assert torch.equal(program(t / 3), Score()(t / 3))
        assert len([w for w in found if w.category is twof.ShortClipWarning]) == 1  # Score() only.
"""


if __name__ == "__main__":
    unittest.main()

"""A seeded random walk over TwoFModel state, compared with a functional accumulator."""
import copy
import gc
import importlib.util
import pickle
import random
import unittest
import warnings
import weakref
from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import batch, functional
from torch2fmodel.functional import two_f_model

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    import torchmetrics
    from torch2fmodel import metric as metric_module

T = 4096
CHANNEL_DIM = -2
MODES = ("grad", "no_grad", "inference")


def mode_context(mode):
    return {"grad": nullcontext, "no_grad": torch.no_grad, "inference": torch.inference_mode}[mode]()


def pool():
    """Seeded pairs in several leading layouts, with interior and perfect scores."""
    g = torch.Generator().manual_seed(2026)
    pairs = []
    for shape, error, dtype in (((2, T), 0.05, torch.float64), ((3, 2, T), 0.1, torch.float32),
                                ((2, 1, T), 0.2, torch.float64), ((1, 2, 2, T), 0.03, torch.float32),
                                ((2, T), 0.0, torch.float64)):
        target = 0.4 * (torch.rand(shape, generator=g, dtype=torch.float64) - 0.5)
        preds = (target + error * torch.randn(shape, generator=g, dtype=torch.float64)).clamp(-1, 1)
        preds, target = preds.to(dtype), target.to(dtype)
        # The independent expectation comes from the functional API, once per pair.
        pairs.append((preds, target, two_f_model(preds, target, channel_dim=CHANNEL_DIM)))
    scores = torch.cat([s.reshape(-1) for *_, s in pairs])
    assert ((scores > 0) & (scores < 100)).sum() >= 6 and (scores == 100).any(), scores
    return pairs


def rejected(preds, target):
    """Inputs that the documented contract rejects, built from a valid pair."""
    bad = preds.clone()
    bad.view(-1)[-1] = float("nan")
    loud = preds.clone()
    loud.view(-1)[0] = 1.5
    three = torch.zeros((1, 3, T), dtype=preds.dtype)
    return (
        (preds.half(), target.half()), (preds.to(torch.int16), target), (preds.bfloat16(), target),
        (bad, target), (preds, loud), (loud, target), (preds[..., :-1], target),
        (three, three), (preds.reshape(-1, T)[0], target.reshape(-1, T)[0]),
        (preds.to("meta"), target.to("meta")), (preds, target.tolist()),
    )


class Walk:
    def __init__(self, cls, seed, steps):
        self.cls, self.rng, self.steps = cls, random.Random(seed), steps
        self.pairs = pool()
        self.metric = cls(channel_dim=CHANNEL_DIM)
        self.total = torch.zeros((), dtype=torch.float64)
        self.count = 0
        self.updates = 0
        self.saved = None  # A persistent checkpoint and the totals it must restore.
        self.log = []

    def fail(self, message):
        raise AssertionError(f"{message}\nsteps: {' ; '.join(self.log)}")

    def check(self):
        m = self.metric
        if m.sum_score.dtype != torch.float64 or m.total.dtype != torch.int64:
            self.fail(f"narrowed buffers {m.sum_score.dtype} {m.total.dtype}")
        if m.dtype != torch.float64:
            self.fail(f"narrowed metric dtype {m.dtype}")
        if m.update_count != self.updates:
            self.fail(f"update_count {m.update_count} != {self.updates}")
        if m.total.item() != self.count or not torch.equal(m.sum_score, self.total):
            self.fail(f"state {m.sum_score.item()!r}/{m.total.item()} != {self.total.item()!r}/{self.count}")
        if self.count:
            expected = self.total / self.count
            if not torch.equal(m.compute(), expected):
                self.fail(f"compute {m.compute().item()!r} != {expected.item()!r}")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                empty = m.compute()
            if empty.dtype != torch.float64 or not torch.isnan(empty).item():
                self.fail(f"empty compute {empty!r} is not float64 NaN")

    def expect(self, errors, call, *args):
        try:
            call(*args)
        except errors:
            return
        self.fail(f"{getattr(call, '__name__', call)} did not raise {errors}")

    def write(self, op, mode):
        m = self.metric
        before = m.sum_score.clone(), m.total.clone(), m.update_count
        preds, target, scores = self.rng.choice(self.pairs)
        args = () if op == "reset" else (preds, target)
        call = {"reset": m.reset, "update": m.update, "call": m}.get(op)
        if op == "reject":
            args = self.rng.choice(rejected(preds, target))
            call = self.rng.choice((m.update, m))
            self.log[-1] += f" {getattr(args[0], 'shape', '?')} {getattr(args[0], 'dtype', '?')}"
            with mode_context(mode):
                self.expect((TypeError, ValueError, RuntimeError), call, *args)
            if not (torch.equal(m.sum_score, before[0]) and torch.equal(m.total, before[1])
                    and m.update_count == before[2]):
                self.fail("a rejected call changed the totals")
            return
        with mode_context(mode):
            if op == "reset":
                m.reset()
                self.total, self.count, self.updates = torch.zeros((), dtype=torch.float64), 0, 0
                return
            self.log[-1] += f" {tuple(preds.shape)}"
            if op == "update":
                if m.update(preds, target) is not None:
                    self.fail("update returned a value")
            else:
                grad = mode == "grad" and self.rng.random() < 0.5
                value = m(preds.detach().clone().requires_grad_(grad), target)
                self.log[-1] += f" grad={grad}"
                if not torch.equal(value.detach(), scores.mean()) or value.requires_grad != grad:
                    self.fail(f"call returned {value!r}, expected {scores.mean()!r}")
                if m.sum_score.requires_grad or m._forward_cache.requires_grad:
                    self.fail("the running state joined the graph")
        self.total = self.total + scores.sum()
        self.count += scores.numel()
        self.updates += 1

    def merge(self, mode):
        """Merge another metric, or its state, that saw one or two batches."""
        m = self.metric
        other = self.cls(channel_dim=CHANNEL_DIM)
        total, count = torch.zeros((), dtype=torch.float64), 0
        for preds, target, scores in self.rng.choices(self.pairs, k=self.rng.randint(1, 2)):
            other.update(preds, target)
            total, count = total + scores.sum(), count + scores.numel()
        source = self.rng.choice(("metric", "dict"))
        self.log[-1] += f" {source} of {count}"
        with mode_context(mode):
            m.merge_state(other if source == "metric" else dict(other.metric_state))
        self.total, self.count = self.total + total, self.count + count
        self.updates = m.update_count  # TorchMetrics decides how a merge counts calls.

    def checkpoint(self, op, mode):
        """Save persistent totals now, or restore an earlier save over the current totals."""
        m = self.metric
        with mode_context(mode):
            if op == "save" or self.saved is None:
                m.persistent(True)
                self.saved = copy.deepcopy(m.state_dict()), self.total, self.count
                m.persistent(False)
            else:
                state, total, count = self.saved
                m.load_state_dict(copy.deepcopy(state))
                self.total, self.count = total, count

    def transform(self, op, mode):
        m = self.metric
        with mode_context(mode):
            if op in ("deepcopy", "pickle", "clone"):
                if op == "deepcopy":
                    new = copy.deepcopy(m)
                elif op == "clone":
                    new = m.clone()
                else:
                    new = pickle.loads(pickle.dumps(m))
                m.reset()  # The copy must not share storage with the original.
                self.metric = new
            elif op == "state_dict":
                state = m.state_dict()
                if list(state):
                    self.fail(f"checkpoint holds {list(state)}")
                m.load_state_dict(state)  # Nonpersistent totals survive a self-load.
                fresh = self.cls(channel_dim=CHANNEL_DIM)
                fresh.load_state_dict(state)
                if fresh.total.item() != 0:
                    self.fail("a fresh metric loaded running totals")
            else:
                casts = {"half": lambda x: x.half(), "float": lambda x: x.float(),
                         "double": lambda x: x.double(), "bfloat16": lambda x: x.bfloat16(),
                         "to_float32": lambda x: x.to(torch.float32),
                         "to_dtype_half": lambda x: x.to(dtype=torch.float16),
                         "to_cpu0_half": lambda x: x.to(device="cpu:0", dtype=torch.float16),
                         "type_half": lambda x: x.type(torch.float16),
                         "cpu": lambda x: x.cpu(), "to_cpu0": lambda x: x.to("cpu:0")}
                name = self.rng.choice(sorted(casts))
                holder = self.rng.choice(("self", "sequential", "moduledict"))
                self.log[-1] += f" {name} on {holder}"
                parent = {"self": m, "sequential": torch.nn.Sequential(m),
                          "moduledict": torch.nn.ModuleDict({"metric": m})}[holder]
                result = casts[name](parent)
                if result is not parent:
                    self.fail("casts return the module itself")

    def run(self):
        ops = (("call", 3), ("update", 3), ("compute", 3), ("reset", 1), ("reject", 3),
               ("deepcopy", 1), ("clone", 1), ("pickle", 1), ("state_dict", 1), ("cast", 4),
               ("merge", 3), ("save", 2), ("load", 2))
        names = [name for name, weight in ops for _ in range(weight)]
        for _ in range(self.steps):
            op, mode = self.rng.choice(names), self.rng.choice(MODES)
            self.log.append(f"{op}[{mode}]")
            if op == "compute":
                with mode_context(mode), warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    value = self.metric.compute()
                if not self.count and not torch.isnan(value).item():
                    self.fail(f"expected NaN on empty compute, got {value!r}")
            elif op in ("call", "update", "reset", "reject"):
                self.write(op, mode)
            elif op == "merge":
                self.merge(mode)
            elif op in ("save", "load"):
                self.checkpoint(op, mode)
            else:
                self.transform(op, mode)
            self.check()
        return self


if HAS_TORCHMETRICS:
    class NarrowingMetric(twof.TwoFModel):
        """A plausible regression: stock Metric._apply narrows float state under .to(dtype=...)."""

        _apply = torchmetrics.Metric._apply

    class StaleMergeMetric(twof.TwoFModel):
        """A plausible regression: merge_state keeps the mean that compute() cached before it."""

        def merge_state(self, incoming_state):
            cached = self._computed
            super().merge_state(incoming_state)
            self._computed = cached

    class AddingLoadMetric(twof.TwoFModel):
        """A plausible regression: loading a checkpoint adds to the running totals."""

        def load_state_dict(self, state_dict, strict=True, assign=False):
            total, count = self.sum_score.clone(), self.total.clone()
            result = super().load_state_dict(state_dict, strict=strict, assign=assign)
            if state_dict:
                self.sum_score, self.total = self.sum_score + total, self.total + count
            return result


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class MetricStateWalk(unittest.TestCase):
    def test_random_walk_matches_functional_accumulator(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                walk = Walk(twof.TwoFModel, seed, 250).run()
                visited = {entry.split()[0] for entry in walk.log}
                self.assertGreaterEqual(len(visited), 25, visited)

    def test_walk_detects_a_narrowing_cast(self):
        # Negative control. The shortest witness is update, then half, then compute.
        with self.assertRaisesRegex(AssertionError, "narrowed buffers"):
            Walk(NarrowingMetric, 0, 250).run()

    def test_walk_detects_wrong_merge_and_load_transitions(self):
        for cls, message in ((StaleMergeMetric, "compute "), (AddingLoadMetric, "state ")):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(AssertionError, message):
                Walk(cls, 0, 250).run()

    def test_failure_inside_scoring_leaves_totals_unchanged(self):
        preds, target, scores = pool()[1]

        class Injected(Exception):
            pass

        stages = [(metric_module, "two_f_model"), (functional, "score_batch"),
                  (batch, "mcgill_read_plan"), (batch, "_frame_power"), (batch, "_excitation"),
                  (batch, "_temporal_spread"), (batch, "_modulation"), (batch, "_detection"),
                  (batch, "score_from_features")]
        for module, name in stages:
            for fail_on in (1, 3):
                with self.subTest(stage=name, call=fail_on):
                    m = twof.TwoFModel(channel_dim=CHANNEL_DIM)
                    m.update(preds, target)
                    before = m.sum_score.clone(), m.total.clone(), m.update_count
                    original, calls = getattr(module, name), []

                    def injected(*args, **kwargs):
                        calls.append(None)
                        if len(calls) == fail_on:
                            raise Injected(name)
                        return original(*args, **kwargs)

                    added = [scores.sum()]
                    with patch.object(module, name, injected):
                        for call in (m.update, m.forward):
                            calls.clear()
                            try:
                                call(preds, target)
                            except Injected:
                                self.assertTrue(torch.equal(m.sum_score, before[0]))
                                self.assertTrue(torch.equal(m.total, before[1]))
                                self.assertEqual(m.update_count, before[2])
                            else:
                                # The stage ran too few times to reach the injected call.
                                self.assertGreater(fail_on, 1)
                                self.assertLess(len(calls), fail_on)
                                added.append(scores.sum())
                                before = m.sum_score.clone(), m.total.clone(), m.update_count
                    m.update(preds, target)
                    added.append(scores.sum())
                    total = torch.zeros((), dtype=torch.float64)
                    for value in added:
                        total = total + value
                    self.assertTrue(torch.equal(m.compute(), total / (len(added) * scores.numel())))


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class GraphRetention(unittest.TestCase):
    @staticmethod
    def saved_markers(module, preds, target):
        """Return weak references to one marker per tensor saved for backward by one call.

        The graph owns each marker. A marker holds no tensor, because a saved output
        that refers back to its own node would form a cycle Python cannot collect.
        """
        class Marker:
            pass

        markers = []

        def pack(tensor):
            marker = Marker()
            markers.append(weakref.ref(marker))
            return marker

        def unpack(marker):
            raise AssertionError("This probe does not support backward")

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            value = module(preds, target)
        return value, markers

    def test_dropping_the_result_frees_the_graph(self):
        preds, target, _ = pool()[0]
        preds = preds.clone().requires_grad_()

        class Retaining(twof.TwoFModel):
            def forward(self, preds, target):
                self.last = super().forward(preds, target)
                return self.last

        for cls, freed in ((twof.TwoFModel, True), (Retaining, False)):
            with self.subTest(cls=cls.__name__):
                m = cls(channel_dim=CHANNEL_DIM)
                value, markers = self.saved_markers(m, preds, target)
                self.assertTrue(value.requires_grad)
                self.assertGreater(len(markers), 10)
                self.assertFalse(m.sum_score.requires_grad or m.total.requires_grad)
                del value
                gc.collect()
                alive = sum(ref() is not None for ref in markers)
                # The retaining subclass is the control that shows the probe can fail.
                self.assertEqual(alive == 0, freed, alive)


if __name__ == "__main__":
    unittest.main()

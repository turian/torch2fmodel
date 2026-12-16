"""A seeded random walk over TwoFModel state, compared with a functional accumulator."""
import copy
import gc
import pickle
import random
import unittest
import weakref
from contextlib import nullcontext
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import batch, functional, metric as metric_module
from torch2fmodel.functional import two_f_model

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
        self.inference_buffers = False
        self.log = []

    def fail(self, message):
        raise AssertionError(f"{message}\nsteps: {' ; '.join(self.log)}")

    def check(self):
        m = self.metric
        if m._total.dtype != torch.float64 or m._count.dtype != torch.int64:
            self.fail(f"narrowed buffers {m._total.dtype} {m._count.dtype}")
        if torch.is_inference(m._total) != self.inference_buffers:
            self.fail("inference-buffer state differs from the documented rule")
        if m._count.item() != self.count or not torch.equal(m._total, self.total):
            self.fail(f"state {m._total.item()!r}/{m._count.item()} != {self.total.item()!r}/{self.count}")
        if self.count:
            expected = self.total / self.count
            if not torch.equal(m.compute(), expected):
                self.fail(f"compute {m.compute().item()!r} != {expected.item()!r}")

    def blocked(self, mode):
        return self.inference_buffers and mode != "inference"

    def write(self, op, mode):
        m = self.metric
        before = m._total.clone(), m._count.clone()
        preds, target, scores = self.rng.choice(self.pairs)
        if op == "reject":
            pair = self.rng.choice(rejected(preds, target))
            call = self.rng.choice((m.update, m.forward))
            self.log[-1] += f" {call.__name__} {getattr(pair[0], 'shape', '?')} {getattr(pair[0], 'dtype', '?')}"
            with mode_context(mode):
                try:
                    call(*pair)
                except (TypeError, ValueError, RuntimeError):
                    pass
                else:
                    self.fail("rejected input accepted")
            if not (torch.equal(m._total, before[0]) and torch.equal(m._count, before[1])):
                self.fail("rejected input changed the totals")
            return
        if self.blocked(mode):
            with mode_context(mode), self.assertRaises(RuntimeError):
                {"reset": lambda: m.reset(), "update": lambda: m.update(preds, target),
                 "call": lambda: m(preds, target)}[op]()
            if not (torch.equal(m._total, before[0]) and torch.equal(m._count, before[1])):
                self.fail("a blocked write changed the totals")
            return
        with mode_context(mode):
            if op == "reset":
                m.reset()
                self.total, self.count = torch.zeros((), dtype=torch.float64), 0
                return
            if op == "update":
                self.log[-1] += f" {tuple(preds.shape)}"
                self.assertIsNone(m.update(preds, target))
            else:
                grad = mode == "grad" and self.rng.random() < 0.5
                x = preds.detach().clone().requires_grad_(grad)
                value = m(x, target)
                self.log[-1] += f" {tuple(preds.shape)} grad={grad}"
                if not torch.equal(value.detach(), scores.mean()) or value.requires_grad != grad:
                    self.fail(f"call returned {value!r}, expected {scores.mean()!r}")
                if m._total.requires_grad:
                    self.fail("the running total joined the graph")
        self.total = self.total + scores.sum()
        self.count += scores.numel()

    def assertRaises(self, error):
        walk = self

        class Expect:
            def __enter__(self):
                return self

            def __exit__(self, kind, value, tb):
                if kind is None:
                    walk.fail(f"expected {error.__name__}")
                return issubclass(kind, error)

        return Expect()

    def assertIsNone(self, value):
        if value is not None:
            self.fail(f"update returned {value!r}")

    def transform(self, op, mode):
        m = self.metric
        with mode_context(mode):
            if op in ("deepcopy", "pickle"):
                new = copy.deepcopy(m) if op == "deepcopy" else pickle.loads(pickle.dumps(m))
                # A copy allocates new buffers, so its kind follows the current mode.
                self.inference_buffers = mode == "inference"
                with torch.inference_mode():
                    m.reset()  # The copy must not share storage with the original.
                self.metric = new
            elif op == "state_dict":
                state = m.state_dict()
                if list(state):
                    self.fail(f"checkpoint holds {list(state)}")
                m.load_state_dict(state)  # Nonpersistent totals survive a self-load.
                fresh = self.cls(channel_dim=CHANNEL_DIM)
                fresh.load_state_dict(state)
                if fresh._count.item() != 0:
                    self.fail("a fresh metric loaded running totals")
            else:
                casts = {"half": lambda x: x.half(), "float": lambda x: x.float(),
                         "double": lambda x: x.double(), "bfloat16": lambda x: x.bfloat16(),
                         "to_float32": lambda x: x.to(torch.float32),
                         "to_dtype_half": lambda x: x.to(dtype=torch.float16),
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
                if name == "to_cpu0":  # The indexed device copies the buffers on CPU.
                    self.inference_buffers = mode == "inference"

    def run(self):
        ops = (("call", 3), ("update", 3), ("compute", 3), ("reset", 1), ("reject", 3),
               ("deepcopy", 1), ("pickle", 1), ("state_dict", 1), ("cast", 4))
        names = [name for name, weight in ops for _ in range(weight)]
        for _ in range(self.steps):
            op, mode = self.rng.choice(names), self.rng.choice(MODES)
            self.log.append(f"{op}[{mode}]")
            if op == "compute":
                with mode_context(mode):
                    if not self.count:
                        with self.assertRaises(RuntimeError):
                            self.metric.compute()
            elif op in ("call", "update", "reset", "reject"):
                self.write(op, mode)
            else:
                self.transform(op, mode)
            self.check()
        return self


class NarrowingMetric(twof.TwoFModel):
    """A plausible regression: the stock module cast that narrows every float buffer."""

    _apply = torch.nn.Module._apply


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
                    before = m._total.clone(), m._count.clone()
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
                                self.assertTrue(torch.equal(m._total, before[0]))
                                self.assertTrue(torch.equal(m._count, before[1]))
                            else:
                                # The stage ran too few times to reach the injected call.
                                self.assertGreater(fail_on, 1)
                                self.assertLess(len(calls), fail_on)
                                added.append(scores.sum())
                                before = m._total.clone(), m._count.clone()
                    m.update(preds, target)
                    added.append(scores.sum())
                    total = torch.zeros((), dtype=torch.float64)
                    for value in added:
                        total = total + value
                    self.assertTrue(torch.equal(m.compute(), total / (len(added) * scores.numel())))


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
                self.assertFalse(m._total.requires_grad or m._count.requires_grad)
                del value
                gc.collect()
                alive = sum(ref() is not None for ref in markers)
                # The retaining subclass is the control that shows the probe can fail.
                self.assertEqual(alive == 0, freed, alive)


if __name__ == "__main__":
    unittest.main()

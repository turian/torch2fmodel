"""Normalized prediction-first calls against the PCM scorer installed from the wheel."""
from collections import OrderedDict
import copy
import copyreg
from functools import partial
import importlib.util
import inspect
import itertools
import os
import pickle
import platform
import re
import shutil
import threading
import unittest
from unittest.mock import patch
import warnings

import torch
from torch.utils.checkpoint import (CheckpointPolicy, checkpoint,
                                    create_selective_checkpoint_contexts)
import torch2fmodel as twof
from torch2fmodel.batch import score_batch
from torch2fmodel.functional import two_f_model

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    import torchmetrics
    from torch2fmodel import metric as metric_module


class AudioMetric(unittest.TestCase):
    @staticmethod
    def signals():
        time = torch.arange(65536)
        ref = torch.stack([a * (2 * ((time // p) % 2) - 1)
                           for a, p in ((6000, 37), (4500, 53))]).short()
        ref[:, :1504] = 0
        test = ref.clone()
        test[0, :1024] = 22000 * (2 * ((time[:1024] // 7) % 2) - 1)
        return test.float() / 32768, ref.float() / 32768

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_state_written_inside_func_transforms_holds_no_wrappers(self):
        ref, test = self.signals()
        ref, test = ref.double() / 32768, test.double() / 32768
        score = two_f_model(test, ref).mean().item()

        def filled(pairs=1):
            metric = twof.TwoFModel()
            metric.persistent(True)
            for _ in range(pairs):
                metric.update(test, ref)
            return metric

        source = filled()
        checkpoint = filled(2).state_dict()
        nested = {f"metric.{key}": value for key, value in checkpoint.items()}

        def sync_unsync(metric):
            # One process stands in for two ranks that hold the same totals.
            metric.sync(dist_sync_fn=lambda value, group=None: [value, value.clone()],
                        distributed_available=lambda: True)
            self.assertTrue(metric._is_synced)
            metric.unsync()

        def refused_unsync(metric):
            with self.assertRaises(torchmetrics.utilities.exceptions.TorchMetricsUserError):
                metric.unsync()  # Nothing was synced.

        # Each operation is the only state write inside its transform, so that a
        # later write cannot replace a leaked wrapper. The number is the updates' worth of clips held after.
        operations = {
            "construct": (lambda _: twof.TwoFModel(), 0),
            "update": (lambda m: m.update(test, ref), 2),
            "forward": (lambda m: m(test, ref), 2),
            "compute": (lambda m: m.compute(), 1),
            "reset": (lambda m: m.reset(), 0),
            "merge": (lambda m: m.merge_state(source), 2),
            "to": (lambda m: m.to("cpu"), 1),
            "load": (lambda m: m.load_state_dict(checkpoint), 2),
            # A parent module reaches only the metric's loading hook.
            "nested load": (
                lambda m: torch.nn.ModuleDict({"metric": m}).load_state_dict(nested), 2),
            "sync": (sync_unsync, 1),
            "refused unsync": (refused_unsync, 1),
        }
        zero = torch.tensor(0.0, dtype=torch.float64)
        transforms = {
            "grad": lambda f: torch.func.grad(f)(zero),
            "jvp": lambda f: torch.func.jvp(f, (zero,), (zero,)),
        }
        is_wrapped = torch._C._functorch.is_functorch_wrapped_tensor
        for transform_name, transform in transforms.items():
            for name, (operation, pairs) in operations.items():
                with self.subTest(transform=transform_name, operation=name):
                    metric = filled()
                    made = []

                    def body(value):
                        made.append(operation(metric))
                        return value * 2

                    transform(body)
                    if name == "construct":
                        metric = made[0]
                    states = [metric.sum_score, metric.total, *metric._defaults.values(),
                              metric._computed, metric._forward_cache]
                    for state in states:
                        if isinstance(state, torch.Tensor):
                            self.assertFalse(is_wrapped(state))
                    copy.deepcopy(metric)
                    pickle.dumps(metric)
                    self.assertEqual(metric.total.item(), pairs * source.total.item())
                    if not pairs:
                        metric.update(test, ref)
                    self.assertAlmostEqual(metric.compute().numpy().item(), score)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_copies_made_inside_a_transform_hold_the_totals(self):
        def filled():
            metric = twof.TwoFModel()
            metric.persistent(True)
            metric.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})
            return metric

        def same(copied):
            return copied

        def loaded(state):
            parent = torch.nn.ModuleDict({"metric": twof.TwoFModel()})
            parent.load_state_dict(state)
            return parent["metric"]

        def parent(metric):
            return torch.nn.ModuleDict({"metric": metric})

        # What runs inside the transform, and what then makes its result a metric.
        copies = {
            "deepcopy": (copy.deepcopy, same),
            "clone": (lambda m: m.clone(), same),
            "state_dict": (lambda m: m.state_dict(prefix="metric."), loaded),
            "parent deepcopy": (lambda m: copy.deepcopy(parent(m))["metric"], same),
            "parent state_dict": (lambda m: parent(m).state_dict(), loaded),
            "collection clone": (lambda m: torchmetrics.MetricCollection({"metric": m}).clone()["metric"], same),
        }
        one = torch.ones((), dtype=torch.float64)
        transforms = {
            "functionalize": lambda f: torch.func.functionalize(f)(one),
            "grad": lambda f: torch.func.grad(f)(one),
            "jvp": lambda f: torch.func.jvp(f, (one,), (one,)),
            "vmap": lambda f: torch.func.vmap(f)(one[None]),
        }
        for transform_name, transform in transforms.items():
            for name, (make, finish) in copies.items():
                with self.subTest(transform=transform_name, copy=name):
                    metric, made = filled(), []

                    def body(value):
                        made.append(make(metric))
                        return value * 2

                    transform(body)
                    copied = finish(made[0])
                    for state in (copied.sum_score, copied.total, *copied._defaults.values()):
                        self.assertFalse(torch._C._functorch.is_functorch_wrapped_tensor(state))
                    self.assertEqual((copied.sum_score.item(), copied.total.item()), (150.0, 2))
                    self.assertEqual([default.item() for default in copied._defaults.values()], [0, 0])
                    # The copy owns its totals, and works as a metric.
                    copied.merge_state(metric)
                    self.assertEqual((metric.total.item(), copied.total.item()), (2, 4))
                    self.assertEqual(copied.compute().item(), 75.0)
        first, second = copy.deepcopy([metric, metric])
        self.assertIs(first, second)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_a_subclass_decides_how_it_is_copied(self):
        class Locked(twof.TwoFModel):
            def __init__(self):
                super().__init__()
                self.lock = threading.Lock()

            def __reduce__(self):
                return Locked, ()

        class Tagged(twof.TwoFModel):
            def __new__(cls, tag):
                return super().__new__(cls)

            def __init__(self, tag):
                super().__init__()

            def __getnewargs__(self):
                return ("tag",)

        class Rebuilt(twof.TwoFModel):
            def __getstate__(self):
                return {key: value for key, value in super().__getstate__().items() if key != "lock"}

            def __setstate__(self, state):
                super().__setstate__({**state, "lock": threading.Lock()})

        class Edited(twof.TwoFModel):
            def __init__(self):
                super().__init__()
                self.lock = threading.Lock()

            def __reduce_ex__(self, protocol):
                reduced = super().__reduce_ex__(protocol)
                del reduced[2]["lock"]
                reduced[2]["mark"] = 1
                return reduced

        for metric in (Locked(), Tagged("tag"), Rebuilt(), Edited()):
            metric.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})
            total = 0 if type(metric) is Locked else 2
            made = [copy.deepcopy(metric)]
            torch.func.functionalize(lambda value: made.append(copy.deepcopy(metric)) or value)(torch.ones(()))
            for where, copied in zip(("outside", "inside functionalize"), made):
                with self.subTest(type(metric).__name__, where=where):
                    self.assertEqual((type(copied), copied.total.item()), (type(metric), total))
                    self.assertEqual(hasattr(copied, "lock"), type(metric) not in (Tagged, Edited))
                    self.assertEqual(hasattr(copied, "mark"), type(metric) is Edited)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_a_state_of_another_type_is_copied_the_same_inside_a_transform(self):
        class KeepsOne(dict):
            """A state that shares the value of ``kept`` with its copies."""

            def __deepcopy__(self, memo):
                return KeepsOne({key: value if key == "kept" else copy.deepcopy(value, memo)
                                 for key, value in self.items()})

        class Linked(dict):
            """A state whose attribute points back at it."""

            def __init__(self, *args):
                super().__init__(*args)
                self.me = self

        class Counted(dict):
            """A state that counts the calls of ``__copy__`` and ``clear``."""

            calls = 0

            def __copy__(self):
                type(self).calls += 1
                return Counted(self)

            def clear(self):
                type(self).calls += 1
                super().clear()

        class OwnState(twof.TwoFModel):
            """A metric that chooses the type of its state, and records the state it gets back."""

            kind = dict

            def __getstate__(self):
                return self.kind(super().__getstate__())

            def __setstate__(self, state):
                super().__setstate__(state)
                self.__dict__["got"] = state

        transforms = (None, torch.func.functionalize, torch.func.vmap, torch.func.grad)
        kinds = (dict, OrderedDict, KeepsOne, Linked, Counted)
        for kind, transform in itertools.product(kinds, transforms):
            with self.subTest(kind=kind.__name__, transform=getattr(transform, "__name__", None)):
                metric = OwnState()
                metric.kind, metric.kept = kind, [1]
                metric.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})
                made = []

                def body(value):
                    made.append(copy.deepcopy(metric))
                    return value.sum()

                Counted.calls = 0
                (transform(body) if transform else body)(torch.ones(1))
                copied, state = made[0], made[0].got
                self.assertIs(type(state), kind)
                self.assertEqual(Counted.calls, 0)
                self.assertTrue(kind is not Linked or state.me is state)
                self.assertEqual(copied.kept is metric.kept, kind is KeepsOne)
                self.assertIsNot(copied.total, metric.total)
                self.assertEqual((copied.sum_score.item(), copied.total.item()), (150.0, 2))
                copy.deepcopy(copied)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_a_metric_unpickled_inside_a_transform_is_free_of_it(self):
        metric = twof.TwoFModel()
        metric.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})
        metric.compute()
        saved = pickle.dumps(metric)
        one = torch.ones(())
        for name, run in {
            "grad": lambda body: torch.func.grad(body)(one),
            "jvp": lambda body: torch.func.jvp(body, (one,), (one,)),
            "vmap": lambda body: torch.func.vmap(body)(one[None]),
            "functionalize": lambda body: torch.func.functionalize(body)(one),
            "grad of functionalize": lambda body: torch.func.grad(torch.func.functionalize(body))(one),
        }.items():
            with self.subTest(transform=name):
                made = []
                run(lambda value: made.append(pickle.loads(saved)) or value * 2)
                copied = made[0]
                for state in (copied.sum_score, copied.total, copied._computed, *copied._defaults.values()):
                    self.assertFalse(torch._C._functorch.is_functorch_wrapped_tensor(state))
                self.assertEqual(
                    (copied.sum_score.item(), copied.total.item(), copied.compute().item()), (150.0, 2, 75.0))
                copy.deepcopy(copied)
        # A synchronized metric also carries its own totals, which unsync() puts back.
        metric.sync(dist_sync_fn=lambda value, group=None: [value, value], distributed_available=lambda: True)
        self.assertEqual(metric.total.item(), 4)
        saved, made = pickle.dumps(metric), []
        torch.func.grad(lambda value: made.append(pickle.loads(saved)) or value * 2)(one)
        made[0].unsync()
        for state in (made[0].sum_score, made[0].total):
            self.assertFalse(torch._C._functorch.is_functorch_wrapped_tensor(state))
        self.assertEqual((made[0].sum_score.item(), made[0].total.item()), (150.0, 2))

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_a_subclass_with_another_state_gets_the_totals_or_an_error(self):
        class Slotted(twof.TwoFModel):
            """Keep one tensor in a slot, so the state is a pair of dicts."""

            __slots__ = ("extra",)

            def __getstate__(self):
                return super().__getstate__(), {"extra": self.extra}

            def __setstate__(self, state):
                super().__setstate__(state[0])
                self.extra = state[1]["extra"]

        class NewDict(twof.TwoFModel):
            def __reduce_ex__(self, protocol):
                make, args, state, *rest = super().__reduce_ex__(protocol)
                return make, args, dict(state), *rest

        class OwnReduce(twof.TwoFModel):
            def __reduce_ex__(self, protocol):
                return copyreg.__newobj__, (type(self),), self.__getstate__()

        one = torch.ones(())
        f = torch.func
        around = {
            "outside": lambda body: body(one),
            "vmap": lambda body: f.vmap(body)(one[None]),
            "grad": lambda body: f.grad(body)(one),
            "jvp": lambda body: f.jvp(body, (one,), (one,)),
            "functionalize": lambda body: f.functionalize(body)(one),
            "grad of functionalize": lambda body: f.grad(f.functionalize(body))(one),
            "functionalize of vmap": lambda body: f.functionalize(f.vmap(body))(one[None]),
        }
        copies = {
            "deepcopy": copy.deepcopy,
            "clone": lambda metric: metric.clone(),
            "parent": lambda metric: copy.deepcopy(torch.nn.ModuleDict({"metric": metric}))["metric"],
        }
        for kind, (where, run), (how, make) in itertools.product(
                (Slotted, NewDict, OwnReduce), around.items(), copies.items()):
            with self.subTest(kind=kind.__name__, where=where, copy=how):
                metric = kind()
                if kind is Slotted:
                    metric.extra = torch.tensor(7)
                metric.merge_state({"sum_score": torch.tensor(150.0, dtype=torch.float64), "total": torch.tensor(2)})
                metric.compute()  # The cached mean is a tensor of the state too.
                made = []

                def body(value):
                    made.append(make(metric))
                    return value * 2

                if "functionalize" in where and kind is not Slotted:
                    with self.assertRaisesRegex(
                            RuntimeError, "cannot copy this metric inside torch.func.functionalize"):
                        run(body)
                    self.assertEqual(made, [])
                    continue
                run(body)
                copied = made[0]
                for state in (copied.sum_score, copied.total, copied._computed, *copied._defaults.values()):
                    self.assertFalse(torch._C._functorch.is_functorch_wrapped_tensor(state))
                self.assertEqual(
                    (copied.sum_score.item(), copied.total.item(), copied.compute().item()), (150.0, 2, 75.0))
                if kind is Slotted:
                    self.assertEqual(copied.extra.item(), 7)
                    self.assertIsNot(copied.extra, metric.extra)
                copy.deepcopy(copied)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_an_edit_of_the_state_survives_inside_a_transform(self):
        def reorder(state):
            state["first"] = state.pop("first")

        def replace(state):
            state["first"] = "new"

        def append(state):
            state["appended"] = 1

        def drop_last(state):
            state.popitem()

        for edit in (reorder, replace, append, drop_last):
            class Edited(twof.TwoFModel):
                def __reduce_ex__(self, protocol):
                    reduced = super().__reduce_ex__(protocol)
                    edit(reduced[2])
                    return reduced

            with self.subTest(edit.__name__):
                metric = Edited()
                metric.first = "old"
                metric.last = None
                metric.dropped = None
                made = [copy.deepcopy(metric)]
                torch.func.functionalize(lambda value: made.append(copy.deepcopy(metric)) or value)(torch.ones(()))
                outside, inside = made
                self.assertEqual((outside.first, inside.first), ("new" if edit is replace else "old",) * 2)
                order = list(inside.__dict__)
                self.assertEqual(order, list(outside.__dict__))
                self.assertEqual(order.index("first") > order.index("last"), edit is reorder)
                self.assertEqual("appended" in order, edit is append)
                self.assertEqual("dropped" in order, edit is not drop_last)
                self.assertEqual(metric.first, "old")

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_other_ways_to_choose_a_shallow_copy_still_work(self):
        class Copies:
            def __copy__(self):
                return "from the mixin"

        class Mixed(twof.TwoFModel, Copies):
            pass

        class Registered(twof.TwoFModel):
            pass

        def body(value):
            made.extend([copy.copy(Mixed()), copy.copy(Registered())])
            return value

        with patch.dict(copyreg.dispatch_table, {Registered: lambda metric: (str, ("registered",))}):
            for run in (body, torch.func.functionalize(body)):
                made = []
                run(torch.ones(()))
                # == on a metric makes a metric.
                self.assertEqual([str(copied) for copied in made], ["from the mixin", "registered"])

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_copying_a_live_state_leaves_the_metric_alone(self):
        class Live(twof.TwoFModel):
            def __getstate__(self):
                return self.__dict__

        metric = Live()
        metric.own_state = metric.__dict__
        total = torch.tensor(9)

        def body(value):
            state = metric.__reduce_ex__(4)[2]
            metric.total = total
            metric.added = True
            copied = copy.deepcopy(state)
            self.assertIs(copied["own_state"], copied)
            return value

        torch.func.functionalize(body)(torch.ones(()))
        self.assertEqual((metric.total.item(), hasattr(metric, "added")), (9, True))

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_joint_channels_argument_order_and_backward(self):
        preds, target = self.signals()
        preds.requires_grad_()
        target.requires_grad_()
        metric = twof.TwoFModel(channel_dim=-2, chunk_frames=7)
        result = metric(preds=preds, target=target)
        self.assertEqual(result.shape, ())
        self.assertAlmostEqual(result.item(), 57.233, places=3)
        self.assertIsInstance(metric, torch.nn.Module)
        self.assertIsInstance(metric, torchmetrics.Metric)
        self.assertEqual(list(metric.parameters()), [])
        # A checkpoint contains neither learned weights nor previous scores.
        checkpoint = metric.state_dict()
        self.assertEqual(list(checkpoint), [])
        restored = twof.TwoFModel(channel_dim=-2, chunk_frames=7)
        restored.load_state_dict(checkpoint)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            empty = restored.compute()
        self.assertEqual(empty.dtype, torch.float64)
        self.assertTrue(torch.isnan(empty).item())
        self.assertFalse(metric.compute().requires_grad)
        result.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(preds.grad).all())
        self.assertGreater(preds.grad[0, :1024].abs().max().item(), 0)
        torch.testing.assert_close(metric.compute(), result.detach())

        # This fixture is strictly inside both the PCM and score clamp ranges.
        # Compare with the public PCM path in count units, then apply the chain rule.
        counts = (preds.detach().double() * 32768).requires_grad_()
        reference = (target.detach() * 32768).short()
        reported = score_batch(reference[None], counts[None], chunk_frames=7).clipped
        count_gradient, = torch.autograd.grad(reported.sum(), counts)
        torch.testing.assert_close(preds.grad, (32768 * count_gradient).to(preds.dtype),
                                   rtol=0, atol=0)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_leading_dimensions_and_weighted_mean(self):
        preds, target = self.signals()
        metric = twof.TwoFModel(channel_dim=-2)
        batch = torch.stack((preds, target))
        refs = target.expand_as(batch)
        expected = score_batch((refs * 32768).short(), batch.double() * 32768).clipped
        values = two_f_model(batch.movedim(1, 0), refs.movedim(1, 0), channel_dim=0)
        torch.testing.assert_close(values, expected)
        torch.testing.assert_close(metric(batch, refs), expected.mean())
        metric.update(target, target)
        torch.testing.assert_close(metric.compute(), (expected.sum() + 100) / 3)
        metric.reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.assertTrue(torch.isnan(metric.compute()).item())
        mono = two_f_model(preds, target)
        self.assertEqual(mono.shape, (2,))
        torch.testing.assert_close(two_f_model(preds[0], target[0]), mono[0])
        self.assertEqual(twof.two_f_model(batch, refs).shape, (2, 2))

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_inference_mode_state_supports_subsequent_writes(self):
        x = torch.full((1, 8193), 201 / 32768, dtype=torch.float64)
        preds, target = self.signals()
        retry = two_f_model(preds, target, channel_dim=-2).item()
        self.assertLess(retry, 100)

        for origin in ("construct", "move"):
            for operation in ("update", "forward", "reset"):
                with self.subTest(origin=origin, operation=operation):
                    with torch.inference_mode(mode=origin == "construct"):
                        metric = twof.TwoFModel(channel_dim=-2)
                    with torch.inference_mode():
                        metric.update(x, x)
                        if origin == "move":
                            metric.to("cpu:0")  # Copy state tensors on CPU inside inference mode.
                        self.assertEqual(metric.compute().item(), 100)

                    # Out-of-place state updates allow writing outside inference mode.
                    if operation == "reset":
                        metric.reset()
                        metric.update(preds, target)
                        self.assertAlmostEqual(metric.compute().item(), retry, places=10)
                    elif operation == "update":
                        metric.update(preds, target)
                        self.assertAlmostEqual(metric.compute().item(), (100 + retry) / 2, places=10)
                    else:
                        batch_mean = metric(preds, target)
                        self.assertAlmostEqual(batch_mean.item(), retry, places=10)
                        self.assertAlmostEqual(metric.compute().item(), (100 + retry) / 2, places=10)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_parent_cast_preserves_running_precision(self):
        preds, target = self.signals()
        metric = twof.TwoFModel(channel_dim=-2)
        parent = torch.nn.ModuleList([metric])
        metric.update(preds, target)
        original = metric.compute()
        parent.half()
        torch.testing.assert_close(metric.compute(), original, rtol=0, atol=0)

        # Empty analyses clip to 100. Their sum of 70,000 overflows float16.
        perfect = torch.zeros(700, 1, 1)
        metric.update(perfect, perfect)
        expected = (original + 70_000) / 701
        torch.testing.assert_close(metric.compute(), expected, rtol=0, atol=0)
        parent.to(dtype=torch.float32)
        torch.testing.assert_close(metric.compute(), expected, rtol=0, atol=0)

    def test_quantization_endpoints_and_fractional_counts(self):
        preds, target = (x.double() for x in self.signals())
        preds[0, :3] = torch.tensor([-1., 1., 0.5 / 32768])
        target[0, 4096:4100] = torch.tensor([-1., 1., 6000.5 / 32768, 6001.5 / 32768])
        ref = (target * 32768).short()
        ref[0, 4096:4100] = torch.tensor([-32768, 32767, 6000, 6002])
        test = preds * 32768
        test[0, 1] = 32767
        expected = score_batch(ref[None], test[None]).clipped[0]
        torch.testing.assert_close(two_f_model(preds, target, channel_dim=0), expected, rtol=0, atol=0)
        self.assertEqual(preds[0, 1].item(), 1)

    def test_invalid_inputs(self):
        x = torch.zeros(3, 16)
        for value in (float("nan"), float("inf"), -1.001, 1.001):
            invalid = x.clone()
            invalid[-1, -1] = value
            for pair in ((x, invalid), (invalid, x)):
                with self.assertRaises(ValueError):
                    two_f_model(*pair)
        with self.assertRaises(TypeError):
            two_f_model(x.short(), x)
        with self.assertRaises(ValueError):
            two_f_model(x, x, fs=44100)
        for dim in (-1, 1, 0, 2, -3, True):
            with self.assertRaises(ValueError):
                two_f_model(x, x, channel_dim=dim)
        for a, b in ((x, x[0]), (x[:0], x[:0]), (x[:, :0], x[:, :0]), (x[0, 0], x[0, 0])):
            with self.assertRaises(ValueError):
                two_f_model(a, b)


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class SyncingEnds(unittest.TestCase):
    def test_a_global_mean_does_not_answer_after_syncing_ends(self):
        syncing = True
        # The other rank holds the same count and three times the sum, so the global mean is twice ours.
        metric = twof.TwoFModel(
            distributed_available_fn=lambda: syncing,
            dist_sync_fn=lambda value, group=None: [value, 3 * value if value.is_floating_point() else value],
        )
        metric.merge_state({"sum_score": torch.tensor(40.0, dtype=torch.float64),
                            "total": torch.tensor(1, dtype=torch.int64)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # We merged a state and never called update().
            self.assertEqual(metric.compute().item(), 80)
            syncing = False
            self.assertEqual([metric.compute().item(), metric.compute().item()], [40, 40])


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class MetricCheckpointRecomputation(unittest.TestCase):
    @staticmethod
    def _pairs() -> tuple[torch.Tensor, torch.Tensor]:
        """Return three active nonidentity mono pairs with distinct interior scores."""
        i = torch.arange(4096, dtype=torch.float64)
        preds_rows = []
        target_rows = []
        for ref_period, ref_amp, dist_period, dist_amp in (
            (23, 8200, 9, 9500),
            (37, 6000, 7, 22000),
            (19, 7500, 5, 28000),
        ):
            ref = ref_amp * (2 * ((i // ref_period) % 2) - 1) / 32768.0
            pred = ref.clone()
            pred[:1536] = dist_amp * (2 * ((i[:1536] // dist_period) % 2) - 1) / 32768.0
            preds_rows.append(pred.float())
            target_rows.append(ref.float())
        return torch.stack(preds_rows), torch.stack(target_rows)

    def test_checkpoint_recomputation_counts_examples_once_and_matches_gradients(self):
        preds, target = self._pairs()
        per_example = two_f_model(preds, target)
        self.assertTrue(((per_example > 0) & (per_example < 100)).all().item())
        self.assertEqual(len({round(v, 2) for v in per_example.tolist()}), 3)

        cases = [
            ("reentrant-square", True, {}, True),
            ("reentrant-direct", True, {}, False),
            ("nonreentrant-square", False, {}, True),
            # Control: with early_stop=True and no downstream op saving the metric output,
            # PyTorch can stop recomputation before TorchMetrics reduces batch state.
            ("nonreentrant-direct-control", False, {}, False),
            ("nonreentrant-direct-no-early-stop", False, {"early_stop": False}, False),
        ]
        # early_stop was added to torch.utils.checkpoint.checkpoint in PyTorch 2.9.
        match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
        self.assertIsNotNone(match, f"cannot parse PyTorch version {torch.__version__!r}")
        torch_version = (int(match.group(1)), int(match.group(2)))
        has_early_stop = "early_stop" in inspect.signature(torch.utils.checkpoint.checkpoint).parameters
        self.assertEqual(
            has_early_stop,
            torch_version >= (2, 9),
            f"torch {torch.__version__}: unexpected checkpoint early_stop support ({has_early_stop})",
        )
        for label, use_reentrant, ckpt_kwargs, post_square in cases:
            with self.subTest(case=label):
                if "early_stop" in ckpt_kwargs and not has_early_stop:
                    self.skipTest(f"torch {torch.__version__} does not support checkpoint early_stop")
                def apply(metric, x, post_square=post_square):
                    value = metric(x, target)
                    return value.square() if post_square else value

                ref_metric = twof.TwoFModel()
                y_ref = preds.clone().requires_grad_()
                ref_loss = apply(ref_metric, y_ref)
                ref_loss.backward()
                expected_total = ref_metric.total.clone()
                expected_sum = ref_metric.sum_score.clone()
                expected_compute = ref_metric.compute().clone()
                expected_grad = y_ref.grad.clone()
                self.assertEqual(expected_total.item(), 3)
                self.assertEqual(ref_metric.update_count, 1)
                self.assertTrue(torch.isfinite(expected_grad).all().item())
                self.assertGreater(expected_grad.abs().max().item(), 0.0)

                metric = twof.TwoFModel()
                y = preds.clone().requires_grad_()
                loss = torch.utils.checkpoint.checkpoint(
                    lambda x: apply(metric, x),
                    y,
                    use_reentrant=use_reentrant,
                    **ckpt_kwargs,
                )
                self.assertTrue(torch.equal(loss.detach(), ref_loss.detach()))
                self.assertTrue(torch.equal(metric.total, expected_total))
                self.assertEqual(metric.update_count, 1)
                self.assertTrue(torch.equal(metric.sum_score, expected_sum))

                loss.backward()
                self.assertTrue(torch.equal(metric.total, expected_total))
                self.assertEqual(metric.update_count, 1)
                self.assertTrue(torch.equal(metric.sum_score, expected_sum))
                self.assertTrue(torch.equal(metric.compute(), expected_compute))
                self.assertTrue(torch.equal(y.grad, expected_grad))
                self.assertFalse(metric.sum_score.requires_grad)
                self.assertFalse(metric.total.requires_grad)
                self.assertIsNotNone(metric._forward_cache)
                self.assertFalse(metric._forward_cache.requires_grad)

                # Ordinary accumulation outside backward still counts a second batch normally.
                metric(preds.detach(), target)
                self.assertEqual(metric.total.item(), 6)
                self.assertEqual(metric.update_count, 2)
                self.assertTrue(torch.equal(metric.sum_score, expected_sum + expected_sum))

                if not use_reentrant and not ckpt_kwargs:
                    grad_metric = twof.TwoFModel()
                    y_ag = preds.clone().requires_grad_()
                    ag_loss = torch.utils.checkpoint.checkpoint(
                        lambda x: apply(grad_metric, x), y_ag, use_reentrant=False
                    )
                    (ag_grad,) = torch.autograd.grad(ag_loss, y_ag)
                    self.assertTrue(torch.equal(ag_grad, expected_grad))
                    self.assertTrue(torch.equal(grad_metric.total, expected_total))
                    self.assertEqual(grad_metric.update_count, 1)
                    self.assertTrue(torch.equal(grad_metric.sum_score, expected_sum))

    def test_checkpoint_negative_control_double_counts_without_guard(self):
        preds, target = self._pairs()
        ref_metric = twof.TwoFModel()
        y_ref = preds.clone().requires_grad_()
        ref_metric(y_ref, target).square().backward()
        expected_total = ref_metric.total.clone()
        expected_sum = ref_metric.sum_score.clone()

        # Fail-closed control: without the backward-task guard, checkpoint
        # recomputation through TwoFModel.forward must double-count both modes.
        for use_reentrant in (True, False):
            with self.subTest(use_reentrant=use_reentrant):
                with patch.object(metric_module, "_in_autograd_backward", lambda: False):
                    metric = twof.TwoFModel()
                    y = preds.clone().requires_grad_()
                    loss = torch.utils.checkpoint.checkpoint(
                        lambda x: metric(x, target).square(), y, use_reentrant=use_reentrant
                    )
                    self.assertTrue(torch.equal(metric.total, expected_total))
                    self.assertEqual(metric.update_count, 1)
                    loss.backward()
                    self.assertEqual(metric.total.item(), expected_total.item() * 2)
                    self.assertEqual(metric.update_count, 2)
                    self.assertTrue(torch.equal(metric.sum_score, expected_sum + expected_sum))

    def test_checkpoint_preserves_prior_state_reset_cache_retain_graph_and_nested(self):
        preds, target = self._pairs()
        ref_metric = twof.TwoFModel()
        ref_metric.update(preds[:1], target[:1])
        y_ref = preds[1:].clone().requires_grad_()
        ref_metric(y_ref, target[1:]).square().backward()

        ref_nested = twof.TwoFModel()
        y_nested_ref = preds[1:].clone().requires_grad_()
        ref_nested.forward(y_nested_ref, target[1:]).square().backward()

        for use_reentrant in (True, False):
            with self.subTest(use_reentrant=use_reentrant):
                # 1. Pre-existing update + checkpointed batch + retain_graph=True second backward.
                metric = twof.TwoFModel()
                metric.update(preds[:1], target[:1])
                y = preds[1:].clone().requires_grad_()
                loss = torch.utils.checkpoint.checkpoint(
                    lambda x: metric(x, target[1:]).square(), y, use_reentrant=use_reentrant
                )
                cached = metric.compute()
                loss.backward(retain_graph=True)
                self.assertTrue(torch.equal(y.grad, y_ref.grad))
                self.assertEqual(metric.total.item(), 3)
                self.assertEqual(metric.update_count, 2)
                self.assertTrue(torch.equal(metric.sum_score, ref_metric.sum_score))
                self.assertIs(metric._computed, cached)

                y.grad.zero_()
                loss.backward()
                self.assertTrue(torch.equal(y.grad, y_ref.grad))
                self.assertEqual(metric.total.item(), 3)
                self.assertEqual(metric.update_count, 2)
                self.assertTrue(torch.equal(metric.sum_score, ref_metric.sum_score))
                self.assertIs(metric._computed, cached)

                # 2. reset() between checkpoint forward and backward stays reset after recomputation.
                reset_metric = twof.TwoFModel()
                y_reset = preds[1:].clone().requires_grad_()
                reset_loss = torch.utils.checkpoint.checkpoint(
                    lambda x: reset_metric(x, target[1:]).square(), y_reset, use_reentrant=use_reentrant
                )
                self.assertEqual(reset_metric.total.item(), 2)
                self.assertEqual(reset_metric.update_count, 1)
                reset_metric.reset()
                self.assertEqual(reset_metric.total.item(), 0)
                self.assertEqual(reset_metric.update_count, 0)
                reset_loss.backward()
                self.assertEqual(reset_metric.total.item(), 0)
                self.assertEqual(reset_metric.update_count, 0)
                self.assertEqual(reset_metric.sum_score.item(), 0.0)
                self.assertTrue(torch.equal(y_reset.grad, y_ref.grad))

                # 3. Direct .forward() inside nested checkpoints counts once and matches gradients.
                # Both same-mode cases and both mixed orders.
                for inner_reentrant in (True, False):
                    nested = twof.TwoFModel()
                    y_nested = preds[1:].clone().requires_grad_()
                    nested_loss = torch.utils.checkpoint.checkpoint(
                        lambda a: torch.utils.checkpoint.checkpoint(
                            lambda b: nested.forward(b, target[1:]).square(),
                            a,
                            use_reentrant=inner_reentrant,
                        ),
                        y_nested,
                        use_reentrant=use_reentrant,
                    )
                    nested_loss.backward()
                    order = f"outer reentrant={use_reentrant}, inner reentrant={inner_reentrant}"
                    self.assertEqual(nested.total.item(), 2, order)
                    self.assertEqual(nested.update_count, 1)
                    self.assertTrue(torch.equal(nested.sum_score, ref_nested.sum_score))
                    self.assertTrue(torch.equal(y_nested.grad, y_nested_ref.grad))

    def test_checkpoint_direct_update_and_dist_sync_on_step_count_once(self):
        preds, target = self._pairs()

        def block(metric, x):
            metric.update(x, target)
            return (x - target).square().mean()

        ref_metric = twof.TwoFModel()
        y_ref = preds.clone().requires_grad_()
        block(ref_metric, y_ref).backward()

        synced_ref = twof.TwoFModel(
            dist_sync_on_step=True,
            distributed_available_fn=lambda: True,
            dist_sync_fn=lambda value, group=None: [value],
        )
        y_sref = preds.clone().requires_grad_()
        synced_ref(y_sref, target).square().backward()

        for use_reentrant in (True, False):
            with self.subTest(use_reentrant=use_reentrant):
                # 1. Direct metric.update inside a checkpointed region counts once.
                metric = twof.TwoFModel()
                y = preds.clone().requires_grad_()
                loss = torch.utils.checkpoint.checkpoint(
                    lambda x: block(metric, x), y, use_reentrant=use_reentrant
                )
                loss.backward()
                self.assertTrue(torch.equal(metric.total, ref_metric.total))
                self.assertEqual(metric.update_count, 1)
                self.assertTrue(torch.equal(metric.sum_score, ref_metric.sum_score))
                self.assertTrue(torch.equal(y.grad, y_ref.grad))

                # Fail-closed negative control for direct update inside checkpoint.
                with patch.object(metric_module, "_in_autograd_backward", lambda: False):
                    unguarded = twof.TwoFModel()
                    y_neg = preds.clone().requires_grad_()
                    torch.utils.checkpoint.checkpoint(
                        lambda x: block(unguarded, x), y_neg, use_reentrant=use_reentrant
                    ).backward()
                    self.assertEqual(unguarded.total.item(), 6)
                    self.assertEqual(unguarded.update_count, 2)
                    self.assertTrue(
                        torch.equal(unguarded.sum_score, ref_metric.sum_score + ref_metric.sum_score)
                    )

                # 2. dist_sync_on_step=True counts once and preserves gradients.
                synced = twof.TwoFModel(
                    dist_sync_on_step=True,
                    distributed_available_fn=lambda: True,
                    dist_sync_fn=lambda value, group=None: [value],
                )
                y_s = preds.clone().requires_grad_()
                torch.utils.checkpoint.checkpoint(
                    lambda x: synced(x, target).square(),
                    y_s,
                    use_reentrant=use_reentrant,
                ).backward()
                self.assertTrue(torch.equal(synced.total, synced_ref.total))
                self.assertEqual(synced.update_count, 1)
                self.assertTrue(torch.equal(synced.sum_score, synced_ref.sum_score))
                self.assertTrue(torch.equal(y_s.grad, y_sref.grad))

    # On x86-64 Linux, debug=True records C++ frames and Torch runs addr2line to name them.
    # GitHub's runners have it, so there a missing program is a failure and not a skip.
    @unittest.skipIf(
        platform.system() == "Linux" and platform.machine() == "x86_64"
        and shutil.which("addr2line") is None and "GITHUB_ACTIONS" not in os.environ,
        "checkpoint debug=True needs addr2line from binutils to symbolize tracebacks (issue 392)",
    )
    def test_checkpoint_nonreentrant_debug_mode_matches_saved_tensors(self):
        # Verify use_reentrant=False with debug=True (saved-tensor parity check)
        # for both default forward and dist_sync_on_step=True.
        preds, target = self._pairs()
        for sync_on_step in (False, True):
            kwargs = (
                {
                    "dist_sync_on_step": True,
                    "distributed_available_fn": lambda: True,
                    "dist_sync_fn": lambda value, group=None: [value],
                }
                if sync_on_step
                else {}
            )
            ref_metric = twof.TwoFModel(**kwargs)
            y_ref = preds.clone().requires_grad_()
            ref_metric(y_ref, target).square().backward()

            metric = twof.TwoFModel(**kwargs)
            y = preds.clone().requires_grad_()
            torch.utils.checkpoint.checkpoint(
                lambda x: metric(x, target).square(),
                y,
                use_reentrant=False,
                debug=True,
            ).backward()
            self.assertTrue(torch.equal(metric.total, ref_metric.total))
            self.assertEqual(metric.update_count, 1)
            self.assertTrue(torch.equal(metric.sum_score, ref_metric.sum_score))
            self.assertTrue(torch.equal(y.grad, y_ref.grad))

    def test_selective_checkpoint_around_the_metric_keeps_gradient_and_totals(self):
        # Selective checkpointing hands saved results to operations by their order. A
        # recomputation that runs fewer operations than the forward pass gives later
        # ones another operation's result, and a saved clone of the running totals
        # would roll them back to before the batch.
        preds, target = self._pairs()

        def save_all(context, op, *args, **kwargs):
            return CheckpointPolicy.MUST_SAVE

        def save_divisions(context, op, *args, **kwargs):
            if str(op) == "aten.div.Tensor":
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def later(x):
            y = x * x
            y = (y.clone() * x + x).detach() * x + y
            count = (x.double().sum() + 1).item()
            return (y / (x.abs().sum() + 1)).sum() + count * x.square().mean()

        def update(metric, x):
            metric.update(x, target)
            return later(x)

        def forward(metric, x):
            return metric(x, target) * later(x)

        def compute(metric, x):
            return metric.compute().to(x.dtype) * later(x)

        def compute_then_divide(metric, x):
            mean = metric.compute()
            quotient = x.double().square().sum() / x.numel()
            return quotient.square() * mean

        # forward() then calls update twice, and only the second carries the derivative.
        synced = {
            "dist_sync_on_step": True,
            "distributed_available_fn": lambda: True,
            "dist_sync_fn": lambda value, group=None: [value],
        }
        for region, policy, kwargs in (
                (update, save_all, {}), (forward, save_all, {}), (compute, save_all, {}),
                (compute_then_divide, save_divisions, {}), (forward, save_all, synced),
                (forward, save_divisions, synced)):
            with self.subTest(region=region.__name__, policy=policy.__name__, synced=bool(kwargs)):
                results = []
                for checkpointed in (False, True):
                    metric = twof.TwoFModel(**kwargs)
                    metric.update(preds[:1], target[:1])
                    x = preds.clone().requires_grad_()
                    if checkpointed:
                        out = checkpoint(
                            lambda a: region(metric, a), x, use_reentrant=False,
                            context_fn=partial(create_selective_checkpoint_contexts, policy))
                    else:
                        out = region(metric, x)
                    out.backward()
                    results.append({
                        "score": out.detach(), "gradient": x.grad,
                        "sum_score": metric.sum_score, "total": metric.total,
                        "update_count": torch.tensor(metric.update_count),
                        "compute": metric.compute(),
                    })
                plain, got = results
                self.assertEqual(
                    [name for name in plain if not torch.equal(plain[name], got[name])], [])

    @unittest.skipIf(
        tuple(map(int, torch.__version__.split(".")[:2])) < (2, 13),
        "draft_export of an update fails on PyTorch 2.8.0 without selective checkpoint handling "
        "too; 2.9 to 2.12 are unchecked",
    )
    def test_draft_export_of_an_update_still_returns(self):
        # Leaving every dispatch mode, not only selective checkpointing, broke this.
        preds, target = self._pairs()

        class Update(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.metric = twof.TwoFModel()

            def forward(self, x):
                self.metric.update(x, target)
                return x * 2

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.export.draft_export(Update(), (preds,))

    def test_checkpoint_merge_state_after_backward(self):
        preds, target = self._pairs()
        ref_a = twof.TwoFModel()
        y_ref = preds[:2].clone().requires_grad_()
        ref_a(y_ref, target[:2]).square().backward()
        ref_b = twof.TwoFModel()
        ref_b.update(preds[2:], target[2:])
        ref_a.merge_state(ref_b)
        expected_mean = two_f_model(preds, target).mean()

        for use_reentrant in (True, False):
            with self.subTest(use_reentrant=use_reentrant):
                metric_a = twof.TwoFModel()
                y = preds[:2].clone().requires_grad_()
                torch.utils.checkpoint.checkpoint(
                    lambda x: metric_a(x, target[:2]).square(), y, use_reentrant=use_reentrant
                ).backward()
                self.assertTrue(torch.equal(y.grad, y_ref.grad))
                self.assertEqual(metric_a.total.item(), 2)
                self.assertEqual(metric_a.update_count, 1)

                metric_b = twof.TwoFModel()
                metric_b.update(preds[2:], target[2:])
                metric_a.merge_state(metric_b)
                self.assertEqual(metric_a.total.item(), 3)
                self.assertTrue(torch.equal(metric_a.sum_score, ref_a.sum_score))
                self.assertTrue(torch.equal(metric_a.compute(), ref_a.compute()))
                torch.testing.assert_close(metric_a.compute(), expected_mean, rtol=0, atol=1e-12)

                # Merging the checkpointed metric into a fresh receiver also matches exactly.
                receiver = twof.TwoFModel()
                receiver.merge_state(metric_a)
                self.assertEqual(receiver.total.item(), 3)
                self.assertTrue(torch.equal(receiver.sum_score, ref_a.sum_score))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self.assertTrue(torch.equal(receiver.compute(), ref_a.compute()))

    def test_backward_hook_and_custom_function_backward_documented_tradeoff(self):
        # Documented trade-off of torch._C._current_graph_task_id() != -1:
        # calls inside a tensor backward hook or custom Function.backward still
        # return the batch mean from forward, while skipping persistent state updates.
        preds, target = self._pairs()
        expected = two_f_model(preds[:1], target[:1]).mean()

        metric = twof.TwoFModel()
        observed = []
        probe = torch.ones(1, requires_grad=True)

        def hook(grad):
            observed.append(metric(preds[:1], target[:1]))
            metric.update(preds[1:], target[1:])
            return grad

        probe.register_hook(hook)
        probe.square().sum().backward()

        self.assertEqual(len(observed), 1)
        self.assertTrue(torch.equal(observed[0], expected))
        self.assertEqual(metric.total.item(), 0)
        self.assertEqual(metric.update_count, 0)
        self.assertEqual(metric.sum_score.item(), 0.0)
        self.assertIsNone(metric._forward_cache)

        fn_metric = twof.TwoFModel()
        fn_observed = []

        class _ProbeFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad_output):
                fn_observed.append(fn_metric(preds[:1], target[:1]))
                fn_metric.update(preds[1:], target[1:])
                return grad_output

        probe_fn = torch.ones(1, requires_grad=True)
        _ProbeFunction.apply(probe_fn).sum().backward()

        self.assertEqual(len(fn_observed), 1)
        self.assertTrue(torch.equal(fn_observed[0], expected))
        self.assertEqual(fn_metric.total.item(), 0)
        self.assertEqual(fn_metric.update_count, 0)
        self.assertEqual(fn_metric.sum_score.item(), 0.0)
        self.assertIsNone(fn_metric._forward_cache)


if HAS_TORCHMETRICS:
    class _UncheckedStateDictMetric(twof.TwoFModel):
        """Planted-mistake control: pre-fix _load_from_state_dict delegates directly to Metric."""

        def _load_from_state_dict(self, *args, **kwargs) -> None:
            self._computed = None
            torchmetrics.Metric._load_from_state_dict(self, *args, **kwargs)


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class MetricStateDictDtypeHardening(unittest.TestCase):
    def test_load_state_dict_promotes_float16_and_int32_witness_and_merges(self):
        # Exact witness: float16(65500.0) overflows to +Inf when adding 100.0 in float16,
        # and int32(655) crashes TwoFModel().merge_state(m) with TypeError if not promoted.
        silent = torch.zeros(4096, dtype=torch.float64)
        for assign in (False, True):
            for wrap in (False, True):
                with self.subTest(assign=assign, parent=wrap):
                    metric = twof.TwoFModel()
                    metric.persistent(True)
                    metric.update(silent, silent)
                    self.assertEqual(metric.compute().item(), 100.0)

                    src_sum = torch.tensor(65500.0, dtype=torch.float16)
                    expected_loaded = src_sum.double().item()  # 65504.0 in IEEE-754 float16
                    src_total = torch.tensor(655, dtype=torch.int32)
                    if wrap:
                        holder = torch.nn.ModuleDict({"metric": metric})
                        state = {"metric.sum_score": src_sum, "metric.total": src_total}
                    else:
                        holder = metric
                        state = {"sum_score": src_sum, "total": src_total}

                    result = holder.load_state_dict(state, strict=True, assign=assign)
                    self.assertEqual(result.missing_keys, [])
                    self.assertEqual(result.unexpected_keys, [])
                    self.assertEqual(metric.sum_score.dtype, torch.float64)
                    self.assertEqual(metric.total.dtype, torch.int64)
                    self.assertEqual(metric.dtype, torch.float64)
                    self.assertEqual(metric.sum_score.item(), expected_loaded)
                    self.assertEqual(metric.total.item(), 655)
                    self.assertEqual(metric.compute().item(), expected_loaded / 655)

                    # Mutating source tensors after load must not alias metric state.
                    src_sum.fill_(0.0)
                    src_total.fill_(0)
                    self.assertEqual(metric.sum_score.item(), expected_loaded)
                    self.assertEqual(metric.total.item(), 655)

                    # Adding one silent waveform (+100.0) stays finite (65604.0, not +Inf).
                    metric.update(silent, silent)
                    self.assertEqual(metric.sum_score.dtype, torch.float64)
                    self.assertEqual(metric.total.dtype, torch.int64)
                    self.assertEqual(metric.sum_score.item(), expected_loaded + 100.0)
                    self.assertEqual(metric.total.item(), 656)
                    self.assertEqual(metric.compute().item(), (expected_loaded + 100.0) / 656)

                    # Merging into a fresh TwoFModel succeeds cleanly.
                    receiver = twof.TwoFModel()
                    receiver.merge_state(metric)
                    self.assertEqual(receiver.sum_score.dtype, torch.float64)
                    self.assertEqual(receiver.total.dtype, torch.int64)
                    self.assertEqual(receiver.sum_score.item(), expected_loaded + 100.0)
                    self.assertEqual(receiver.total.item(), 656)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        self.assertEqual(receiver.compute().item(), (expected_loaded + 100.0) / 656)

    def test_planted_mistake_negative_control_downgrades_overflows_and_crashes_merge(self):
        # Negative control: pre-fix _load_from_state_dict silently downgrades dtypes,
        # overflows sum_score to +Inf on one valid update, and crashes merge_state.
        silent = torch.zeros(4096, dtype=torch.float64)
        broken = _UncheckedStateDictMetric()
        broken.persistent(True)
        broken.load_state_dict({
            "sum_score": torch.tensor(65500.0, dtype=torch.float16),
            "total": torch.tensor(655, dtype=torch.int32),
        })
        self.assertEqual(broken.sum_score.dtype, torch.float16)
        self.assertEqual(broken.total.dtype, torch.int32)
        broken.update(silent, silent)
        self.assertTrue(torch.isinf(broken.sum_score).item())
        self.assertTrue(torch.isinf(broken.compute()).item())
        with self.assertRaisesRegex(TypeError, "torch.float64"):
            twof.TwoFModel().merge_state(broken)
        with self.assertRaisesRegex(TypeError, "torch.int64"):
            twof.TwoFModel().merge_state({
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": broken.total,
            })

    def test_lossless_promotion_strict_inference_and_meta_device_handling(self):
        silent = torch.zeros(4096, dtype=torch.float64)

        # Promote all supported narrower floating and integer dtypes cleanly.
        for float_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for int_dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                with self.subTest(float_dtype=float_dtype, int_dtype=int_dtype):
                    m = twof.TwoFModel()
                    m.persistent(True)
                    m.load_state_dict({
                        "sum_score": torch.tensor(120.0, dtype=float_dtype),
                        "total": torch.tensor(2, dtype=int_dtype),
                    })
                    self.assertEqual(m.sum_score.dtype, torch.float64)
                    self.assertEqual(m.total.dtype, torch.int64)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        self.assertEqual(m.compute().item(), 60.0)

        # strict=True still rejects unexpected keys atomically; strict=False reports them.
        m_strict = twof.TwoFModel()
        m_strict.persistent(True)
        with self.assertRaises(RuntimeError):
            m_strict.load_state_dict({
                "sum_score": torch.tensor(50.0, dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int32),
                "extra_key": torch.tensor(0),
            }, strict=True)
        self.assertEqual(m_strict.sum_score.item(), 0.0)
        self.assertEqual(m_strict.total.item(), 0)
        res = m_strict.load_state_dict({
            "sum_score": torch.tensor(50.0, dtype=torch.float16),
            "total": torch.tensor(1, dtype=torch.int32),
            "extra_key": torch.tensor(0),
        }, strict=False)
        self.assertEqual(res.unexpected_keys, ["extra_key"])
        self.assertEqual(m_strict.sum_score.dtype, torch.float64)
        self.assertEqual(m_strict.total.dtype, torch.int64)

        # Loading inference tensors inside inference_mode still produces writable normal state.
        m_inf = twof.TwoFModel()
        m_inf.persistent(True)
        with torch.inference_mode():
            inf_state = {
                "sum_score": torch.tensor(100.0, dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int32),
            }
            m_inf.load_state_dict(inf_state)
        self.assertFalse(torch.is_inference(m_inf.sum_score))
        self.assertFalse(torch.is_inference(m_inf.total))
        self.assertFalse(m_inf.sum_score.requires_grad)
        m_inf.update(silent, silent)
        self.assertEqual(m_inf.total.item(), 2)
        self.assertEqual(m_inf.compute().item(), 100.0)

        # Meta-device preservation: assign=False rejects cross-meta loads; assign=True materializes.
        cpu_m = twof.TwoFModel()
        cpu_m.update(silent, silent)
        before_cpu = (cpu_m.sum_score.clone(), cpu_m.total.clone(), cpu_m.compute())
        with self.assertRaisesRegex(RuntimeError, "meta"):
            cpu_m.load_state_dict({
                "sum_score": torch.empty((), dtype=torch.float16, device="meta"),
                "total": torch.empty((), dtype=torch.int32, device="meta"),
            }, assign=False)
        self.assertTrue(torch.equal(cpu_m.sum_score, before_cpu[0]))
        self.assertTrue(torch.equal(cpu_m.total, before_cpu[1]))
        self.assertIs(cpu_m._computed, before_cpu[2])

        meta_m = twof.TwoFModel().to("meta")
        with self.assertRaisesRegex(RuntimeError, "meta"):
            meta_m.load_state_dict({
                "sum_score": torch.tensor(100.0, dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int32),
            }, assign=False)
        self.assertEqual(meta_m.sum_score.device, torch.device("meta"))
        self.assertEqual(meta_m.total.device, torch.device("meta"))

        # Partial assign=True across devices is rejected atomically (no split devices).
        with self.assertRaisesRegex(RuntimeError, "meta.*cpu|cpu.*meta"):
            meta_m.load_state_dict({"sum_score": torch.tensor(100.0, dtype=torch.float16)}, assign=True)
        self.assertEqual(meta_m.sum_score.device, torch.device("meta"))
        self.assertEqual(meta_m.total.device, torch.device("meta"))

        # Full assign=True materializes meta -> cpu cleanly and updates defaults for reset().
        src_half = torch.tensor(65500.0, dtype=torch.float16)
        meta_m.load_state_dict({
            "sum_score": src_half,
            "total": torch.tensor(655, dtype=torch.int32),
        }, assign=True)
        self.assertEqual(meta_m.device, torch.device("cpu"))
        self.assertEqual(meta_m.sum_score.device, torch.device("cpu"))
        self.assertEqual(meta_m.total.device, torch.device("cpu"))
        self.assertEqual(meta_m.sum_score.dtype, torch.float64)
        self.assertEqual(meta_m.total.dtype, torch.int64)
        meta_m.update(silent, silent)
        self.assertEqual(meta_m.sum_score.item(), src_half.double().item() + 100.0)
        meta_m.reset()
        self.assertEqual(meta_m.sum_score.device, torch.device("cpu"))
        self.assertEqual(meta_m.total.device, torch.device("cpu"))
        self.assertEqual(meta_m.total.item(), 0)

    def test_invalid_state_dict_entries_rejected_atomically(self):
        silent = torch.zeros(4096, dtype=torch.float64)
        metric = twof.TwoFModel()
        metric.persistent(True)
        metric.update(silent, silent)
        before_sum = metric.sum_score.clone()
        before_total = metric.total.clone()
        before_computed = metric.compute()

        bad_cases = (
            ("float32_into_total", TypeError, {
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor(1.0, dtype=torch.float32),
            }),
            ("bool_into_total", TypeError, {
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor(True, dtype=torch.bool),
            }),
            ("bool_into_sum_score", TypeError, {
                "sum_score": torch.tensor(True, dtype=torch.bool),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("complex64_into_sum_score", TypeError, {
                "sum_score": torch.tensor(100.0 + 0.0j, dtype=torch.complex64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("complex64_into_total", TypeError, {
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor(1 + 0j, dtype=torch.complex64),
            }),
            ("int64_into_sum_score", TypeError, {
                "sum_score": torch.tensor(100, dtype=torch.int64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("uint64_into_total", TypeError, {
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.uint64),
            }),
            ("non_tensor_sum_score", TypeError, {
                "sum_score": 100.0,
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_sum_score", ValueError, {
                "sum_score": torch.tensor([100.0], dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_total", ValueError, {
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor([1], dtype=torch.int64),
            }),
            ("nan_sum_score", ValueError, {
                "sum_score": torch.tensor(float("nan"), dtype=torch.float32),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("pos_inf_sum_score", ValueError, {
                "sum_score": torch.tensor(float("inf"), dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("neg_inf_sum_score", ValueError, {
                "sum_score": torch.tensor(float("-inf"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("negative_total", ValueError, {
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor(-1, dtype=torch.int32),
            }),
            ("negative_sum_score", ValueError, {
                "sum_score": torch.tensor(-1.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("nonzero_sum_with_zero_total", ValueError, {
                "sum_score": torch.tensor(1.0, dtype=torch.float64),
                "total": torch.tensor(0, dtype=torch.int64),
            }),
            ("subnormal_sum_with_zero_total", ValueError, {
                "sum_score": torch.tensor(1e-320, dtype=torch.float64),
                "total": torch.tensor(0, dtype=torch.int64),
            }),
            ("sparse_sum_score", TypeError, {
                "sum_score": torch.tensor([100.0], dtype=torch.float64).to_sparse(),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
        )

        for label, exc_type, bad_state in bad_cases:
            for assign in (False, True):
                with self.subTest(case=label, assign=assign):
                    with self.assertRaisesRegex(RuntimeError, exc_type.__name__):
                        metric.load_state_dict(bad_state, assign=assign)
                    self.assertEqual(metric.sum_score.dtype, torch.float64)
                    self.assertEqual(metric.total.dtype, torch.int64)
                    self.assertTrue(torch.equal(metric.sum_score, before_sum))
                    self.assertTrue(torch.equal(metric.total, before_total))
                    self.assertIs(metric._computed, before_computed)

    def test_saved_state_above_100_per_example_is_rejected(self):
        # Clipped scores never exceed 100, so no sequence of updates reaches these sums.
        metric = twof.TwoFModel()
        for dtype, value, total in ((torch.float64, 200.8, 2), (torch.float32, 201.0, 2),
                                    (torch.float64, 1.0e308, 1)):
            state = {"sum_score": torch.tensor(value, dtype=dtype), "total": torch.tensor(total)}
            with self.subTest(call="load", value=value):
                with self.assertRaisesRegex(RuntimeError, "at most 100"):
                    metric.load_state_dict(state)
            with self.subTest(call="merge", value=value):
                with self.assertRaisesRegex(ValueError, "at most 100"):
                    metric.merge_state({"sum_score": state["sum_score"].double(), "total": state["total"]})
            self.assertEqual((metric.sum_score.item(), metric.total.item()), (0.0, 0))
        # A narrow saved dtype rounds 100 * total: float16 stores 65500 as 65504.
        for dtype, total in ((torch.float16, 655), (torch.bfloat16, 11), (torch.float32, 3)):
            with self.subTest(rounded=dtype):
                saved = torch.tensor(100.0 * total, dtype=dtype)
                metric.load_state_dict({"sum_score": saved, "total": torch.tensor(total)})
                self.assertEqual((metric.sum_score.item(), metric.total.item()), (saved.item(), total))
                # The promoted totals must also survive a float64 save and a merge.
                metric.persistent(True)
                metric.load_state_dict(metric.state_dict())
                other = twof.TwoFModel()
                other.merge_state(metric)
                self.assertEqual(other.total.item(), total)

    def test_rejected_saved_state_is_reported_like_pytorch_load_errors(self):
        parent = torch.nn.ModuleDict({"metric": twof.TwoFModel(), "linear": torch.nn.Linear(1, 1)})
        parent["metric"].persistent(True)
        good = parent.state_dict()
        cases = (
            ("value", torch.tensor(float("nan"), dtype=torch.float64), "finite non-negative"),
            ("type", torch.tensor(1, dtype=torch.int64), "floating-point dtype"),
        )
        for label, bad, message in cases:
            for strict in (False, True):
                with self.subTest(case=label, strict=strict):
                    with torch.no_grad():
                        parent["linear"].weight.fill_(0.0)
                    state = dict(good, **{"metric.sum_score": bad, "linear.weight": torch.ones(1, 1)})
                    with self.assertRaisesRegex(RuntimeError, message):
                        parent.load_state_dict(state, strict=strict)
                    # The sibling loaded, and the metric kept its own totals.
                    self.assertEqual(parent["linear"].weight.item(), 1.0)
                    self.assertEqual(parent["metric"].sum_score.item(), 0.0)

    def test_load_state_dict_strict_atomicity_partial_loads_and_invariants(self):
        silent = torch.zeros(4096, dtype=torch.float64)
        metric = twof.TwoFModel()
        metric.persistent(True)
        metric.update(silent, silent)
        before_sum = metric.sum_score.clone()
        before_total = metric.total.clone()
        before_computed = metric.compute()

        # 1. Direct strict=True with valid replacement totals + unexpected key is 100% atomic.
        for assign in (False, True):
            with self.subTest(strict_unexpected_assign=assign):
                with self.assertRaises(RuntimeError):
                    metric.load_state_dict({
                        "sum_score": torch.tensor(50.0, dtype=torch.float32),
                        "total": torch.tensor(2, dtype=torch.int32),
                        "unexpected_key": torch.tensor(0),
                    }, strict=True, assign=assign)
                self.assertTrue(torch.equal(metric.sum_score, before_sum))
                self.assertTrue(torch.equal(metric.total, before_total))
                self.assertIs(metric._computed, before_computed)

        # Planted-mistake negative control: bypassing TwoFModel.load_state_dict leaves
        # mutated replacement totals and wipes _computed before nn.Module raises RuntimeError.
        class _UnwrappedLoadStateDictMetric(twof.TwoFModel):
            def load_state_dict(self, state_dict, strict=True, assign=False):
                return torch.nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)

        broken_strict = _UnwrappedLoadStateDictMetric()
        broken_strict.persistent(True)
        broken_strict.update(silent, silent)
        broken_cached = broken_strict.compute()
        with self.assertRaises(RuntimeError):
            broken_strict.load_state_dict({
                "sum_score": torch.tensor(50.0, dtype=torch.float32),
                "total": torch.tensor(2, dtype=torch.int32),
                "unexpected_key": torch.tensor(0),
            }, strict=True)
        self.assertEqual(broken_strict.sum_score.item(), 50.0)
        self.assertEqual(broken_strict.total.item(), 2)
        self.assertIsNone(broken_strict._computed)
        self.assertIsNotNone(broken_cached)

        # 2. Direct strict=True with valid replacement totals + missing buffer is atomic,
        # and empty {} on persistent metric fails strict=True while reporting missing_keys on strict=False.
        class _MetricWithBuffer(twof.TwoFModel):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("extra_buf", torch.ones(()))

        m_buf = _MetricWithBuffer()
        m_buf.persistent(True)
        m_buf.update(silent, silent)
        buf_sum = m_buf.sum_score.clone()
        buf_total = m_buf.total.clone()
        buf_computed = m_buf.compute()
        with self.assertRaises(RuntimeError):
            m_buf.load_state_dict({
                "sum_score": torch.tensor(25.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }, strict=True)
        self.assertTrue(torch.equal(m_buf.sum_score, buf_sum))
        self.assertTrue(torch.equal(m_buf.total, buf_total))
        self.assertIs(m_buf._computed, buf_computed)

        with self.assertRaises(RuntimeError):
            metric.load_state_dict({}, strict=True)
        self.assertTrue(torch.equal(metric.sum_score, before_sum))
        self.assertTrue(torch.equal(metric.total, before_total))
        self.assertIs(metric._computed, before_computed)

        empty_res = metric.load_state_dict({}, strict=False)
        self.assertEqual(sorted(empty_res.missing_keys), ["sum_score", "total"])
        self.assertTrue(torch.equal(metric.sum_score, before_sum))
        self.assertTrue(torch.equal(metric.total, before_total))
        self.assertIs(metric._computed, before_computed)

        # 3. Partial loads (one of sum_score or total only) are rejected under both strict=False and strict=True.
        partial_cases = (
            {"sum_score": torch.tensor(50.0, dtype=torch.float32)},
            {"total": torch.tensor(5, dtype=torch.int32)},
            {"total": torch.tensor(0, dtype=torch.int64)},
        )
        for partial in partial_cases:
            for strict in (False, True):
                for assign in (False, True):
                    with self.subTest(partial=tuple(partial), strict=strict, assign=assign):
                        with self.assertRaisesRegex(RuntimeError, "ValueError: Cannot load partial"):
                            metric.load_state_dict(partial, strict=strict, assign=assign)
                        self.assertTrue(torch.equal(metric.sum_score, before_sum))
                        self.assertTrue(torch.equal(metric.total, before_total))
                        self.assertIs(metric._computed, before_computed)

        # Nested partial strict=False load under a parent module is also rejected atomically.
        parent = torch.nn.ModuleDict({"metric": metric})
        with self.assertRaisesRegex(RuntimeError, "ValueError: Cannot load partial"):
            parent.load_state_dict(
                {"metric.sum_score": torch.tensor(50.0, dtype=torch.float32)}, strict=False
            )
        self.assertTrue(torch.equal(metric.sum_score, before_sum))
        self.assertTrue(torch.equal(metric.total, before_total))
        self.assertIs(metric._computed, before_computed)

        # 4. Valid empty (0.0, 0) yields documented float64 NaN; valid (0.0, 1) yields 0.0.
        m_zero = twof.TwoFModel()
        m_zero.persistent(True)
        m_zero.load_state_dict({
            "sum_score": torch.tensor(0.0, dtype=torch.float32),
            "total": torch.tensor(0, dtype=torch.int32),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            zero_mean = m_zero.compute()
        self.assertEqual(zero_mean.dtype, torch.float64)
        self.assertTrue(torch.isnan(zero_mean).item())

        m_zero.load_state_dict({
            "sum_score": torch.tensor(0.0, dtype=torch.float32),
            "total": torch.tensor(1, dtype=torch.int32),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.assertEqual(m_zero.compute().item(), 0.0)

        # 5. Functorch-wrapped tensors, aliasing float64/int64 sources, pre-hook rollback, and AD stripping.
        with self.assertRaisesRegex(RuntimeError, "functorch"):
            torch.func.vmap(
                lambda x: (
                    metric.load_state_dict({
                        "sum_score": x,
                        "total": torch.tensor(1, dtype=torch.int64),
                    }),
                    x,
                )[1]
            )(torch.tensor([10.0, 20.0], dtype=torch.float64))
        with self.assertRaisesRegex(RuntimeError, "functorch"):
            torch.func.grad(
                lambda x: (
                    metric.load_state_dict({
                        "sum_score": x,
                        "total": torch.tensor(1, dtype=torch.int64),
                    }),
                    x,
                )[1]
            )(torch.tensor(10.0, dtype=torch.float64))
        self.assertTrue(torch.equal(metric.sum_score, before_sum))
        self.assertTrue(torch.equal(metric.total, before_total))
        self.assertIs(metric._computed, before_computed)

        # Failing load pre-hook restores prior state and cache atomically.
        def _failing_pre_hook(*_args):
            raise RuntimeError("injected load pre-hook failure")

        hook_handle = metric.register_load_state_dict_pre_hook(_failing_pre_hook)
        try:
            with self.assertRaisesRegex(RuntimeError, "injected load pre-hook failure"):
                metric.load_state_dict({
                    "sum_score": torch.tensor(50.0, dtype=torch.float64),
                    "total": torch.tensor(1, dtype=torch.int64),
                })
        finally:
            hook_handle.remove()
        self.assertTrue(torch.equal(metric.sum_score, before_sum))
        self.assertTrue(torch.equal(metric.total, before_total))
        self.assertIs(metric._computed, before_computed)

        # Aliasing check for canonical float64/int64 sources + reverse/forward AD stripping on load.
        for assign in (False, True):
            with self.subTest(canonical_alias_assign=assign):
                m_alias = twof.TwoFModel()
                m_alias.persistent(True)
                with torch.autograd.forward_ad.dual_level():
                    src_s = torch.tensor(80.0, dtype=torch.float64, requires_grad=True)
                    src_dual = torch.autograd.forward_ad.make_dual(
                        src_s, torch.tensor(1.0, dtype=torch.float64)
                    )
                    src_n = torch.tensor(2, dtype=torch.int64)
                    m_alias.load_state_dict({"sum_score": src_dual, "total": src_n}, assign=assign)
                    self.assertIsNone(torch.autograd.forward_ad.unpack_dual(m_alias.sum_score).tangent)
                with torch.no_grad():
                    src_s.fill_(0.0)
                    src_n.fill_(0)
                self.assertFalse(m_alias.sum_score.requires_grad)
                self.assertEqual(m_alias.sum_score.item(), 80.0)
                self.assertEqual(m_alias.total.item(), 2)

    def test_merge_state_leaves_subclass_states_to_torchmetrics(self):
        class WithWorst(twof.TwoFModel):
            def __init__(self):
                super().__init__()
                self.add_state("worst", default=torch.tensor(100.0, dtype=torch.float64),
                               dist_reduce_fx="min")

        silent = torch.zeros(2048)
        receiver, source = WithWorst(), WithWorst()
        receiver.update(silent, silent)
        source.update(silent, silent)
        source.worst.fill_(12.5)
        receiver.merge_state(source)
        self.assertEqual(receiver.worst.item(), 12.5)
        self.assertEqual(receiver.total.item(), 2)
        self.assertEqual(receiver.sum_score.item(), 200.0)
        # The package's own states stay checked on a subclass.
        source.total = source.total.double()
        with self.assertRaisesRegex(TypeError, "incoming 'total'"):
            receiver.merge_state(source)
        self.assertEqual(receiver.total.item(), 2)

    def test_merge_state_unified_validation_and_negative_control(self):
        silent = torch.zeros(4096, dtype=torch.float64)
        receiver = twof.TwoFModel()
        receiver.update(silent, silent)
        before_sum = receiver.sum_score.clone()
        before_total = receiver.total.clone()
        before_computed = receiver.compute()

        bad_merges = (
            ("float32_sum", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float32),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("float16_sum", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float16),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("bfloat16_sum", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.bfloat16),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("int64_sum", TypeError, {
                "sum_score": torch.tensor(50, dtype=torch.int64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("bool_sum", TypeError, {
                "sum_score": torch.tensor(True, dtype=torch.bool),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("complex64_sum", TypeError, {
                "sum_score": torch.tensor(50.0 + 0j, dtype=torch.complex64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("int32_total", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int32),
            }),
            ("float32_total", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor(1.0, dtype=torch.float32),
            }),
            ("bool_total", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor(True, dtype=torch.bool),
            }),
            ("uint64_total", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.uint64),
            }),
            ("python_float_sum", TypeError, {
                "sum_score": 50.0,
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("python_int_total", TypeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": 1,
            }),
            ("sparse_sum", TypeError, {
                "sum_score": torch.tensor([50.0], dtype=torch.float64).to_sparse(),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_sum", ValueError, {
                "sum_score": torch.tensor([50.0], dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("non_scalar_total", ValueError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor([1], dtype=torch.int64),
            }),
            ("nan_sum", ValueError, {
                "sum_score": torch.tensor(float("nan"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("pos_inf_sum", ValueError, {
                "sum_score": torch.tensor(float("inf"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("neg_inf_sum", ValueError, {
                "sum_score": torch.tensor(float("-inf"), dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("negative_sum", ValueError, {
                "sum_score": torch.tensor(-1.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("negative_total", ValueError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor(-1, dtype=torch.int64),
            }),
            ("nonzero_sum_zero_total", ValueError, {
                "sum_score": torch.tensor(1.0, dtype=torch.float64),
                "total": torch.tensor(0, dtype=torch.int64),
            }),
            ("subnormal_sum_zero_total", ValueError, {
                "sum_score": torch.tensor(1e-320, dtype=torch.float64),
                "total": torch.tensor(0, dtype=torch.int64),
            }),
            ("requires_grad_sum", RuntimeError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64, requires_grad=True),
                "total": torch.tensor(1, dtype=torch.int64),
            }),
            ("missing_total", ValueError, {
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
            }),
            ("missing_sum_score", ValueError, {
                "total": torch.tensor(1, dtype=torch.int64),
            }),
        )

        for label, exc_type, bad in bad_merges:
            with self.subTest(case=label):
                with self.assertRaises(exc_type):
                    receiver.merge_state(bad)
                self.assertEqual(receiver.sum_score.dtype, torch.float64)
                self.assertEqual(receiver.total.dtype, torch.int64)
                self.assertTrue(torch.equal(receiver.sum_score, before_sum))
                self.assertTrue(torch.equal(receiver.total, before_total))
                self.assertIs(receiver._computed, before_computed)

        # Forward-AD dual and functorch-wrapped tensors are rejected atomically.
        with torch.autograd.forward_ad.dual_level():
            dual_sum = torch.autograd.forward_ad.make_dual(
                torch.tensor(50.0, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            )
            with self.assertRaisesRegex(RuntimeError, "forward-AD dual"):
                receiver.merge_state({"sum_score": dual_sum, "total": torch.tensor(1, dtype=torch.int64)})
        with self.assertRaisesRegex(RuntimeError, "functorch"):
            torch.func.vmap(
                lambda x: (
                    receiver.merge_state({"sum_score": x, "total": torch.tensor(1, dtype=torch.int64)}),
                    x,
                )[1]
            )(torch.tensor([10.0, 20.0], dtype=torch.float64))
        with self.assertRaisesRegex(RuntimeError, "functorch"):
            torch.func.grad(
                lambda x: (
                    receiver.merge_state({"sum_score": x, "total": torch.tensor(1, dtype=torch.int64)}),
                    x,
                )[1]
            )(torch.tensor(10.0, dtype=torch.float64))
        self.assertTrue(torch.equal(receiver.sum_score, before_sum))
        self.assertTrue(torch.equal(receiver.total, before_total))
        self.assertIs(receiver._computed, before_computed)

        # dist_sync_on_step=True still rejects merge_state with RuntimeError.
        synced_m = twof.TwoFModel(dist_sync_on_step=True)
        with self.assertRaises(RuntimeError):
            synced_m.merge_state({
                "sum_score": torch.tensor(50.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            })

        # Valid empty merge (0.0, 0) succeeds cleanly as an identity update.
        receiver.merge_state({
            "sum_score": torch.tensor(0.0, dtype=torch.float64),
            "total": torch.tensor(0, dtype=torch.int64),
        })
        self.assertTrue(torch.equal(receiver.sum_score, before_sum))
        self.assertTrue(torch.equal(receiver.total, before_total))
        self.assertEqual(receiver.compute().item(), 100.0)

        # Planted-mistake negative control: stock TorchMetrics merge_state accepts NaN,
        # negative counts, and broadcasts 1-D shapes into scalar state.
        class _UncheckedMergeStateMetric(twof.TwoFModel):
            merge_state = torchmetrics.Metric.merge_state
            _reduce_states = torchmetrics.Metric._reduce_states

        broken_nan = _UncheckedMergeStateMetric()
        broken_nan.merge_state({
            "sum_score": torch.tensor(float("nan"), dtype=torch.float64),
            "total": torch.tensor(-5, dtype=torch.int64),
        })
        self.assertTrue(torch.isnan(broken_nan.sum_score).item())
        self.assertEqual(broken_nan.total.item(), -5)

        broken_shape = _UncheckedMergeStateMetric()
        broken_shape.merge_state({
            "sum_score": torch.tensor([1.0, 2.0], dtype=torch.float64),
            "total": torch.tensor([1, 2], dtype=torch.int64),
        })
        self.assertEqual(broken_shape.sum_score.shape, (2,))

    def test_checked_int64_and_float64_overflow_across_update_forward_and_merge_state(self):
        silent = torch.zeros(4096, dtype=torch.float64)
        int64_max = (1 << 63) - 1

        # 1. total == 2**63 - 1 rejects update(), forward(), and positive merge_state() atomically.
        m = twof.TwoFModel()
        m.persistent(True)
        m.load_state_dict({
            "sum_score": torch.tensor(100.0, dtype=torch.float64),
            "total": torch.tensor(int64_max, dtype=torch.int64),
        })
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cached = m.compute()

        with self.assertRaises(OverflowError):
            m.update(silent, silent)
        self.assertEqual(m.sum_score.item(), 100.0)
        self.assertEqual(m.total.item(), int64_max)
        self.assertEqual(m.update_count, 0)
        self.assertIs(m._computed, cached)

        with self.assertRaises(OverflowError):
            m(silent, silent)
        self.assertEqual(m.sum_score.item(), 100.0)
        self.assertEqual(m.total.item(), int64_max)
        self.assertEqual(m.update_count, 0)
        self.assertIs(m._computed, cached)
        self.assertIsNone(m._forward_cache)

        with self.assertRaises(OverflowError):
            m.merge_state({
                "sum_score": torch.tensor(100.0, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            })
        self.assertEqual(m.sum_score.item(), 100.0)
        self.assertEqual(m.total.item(), int64_max)
        self.assertIs(m._computed, cached)

        # Empty (0.0, 0) merge at INT64_MAX still succeeds as an identity no-op.
        m.merge_state({
            "sum_score": torch.tensor(0.0, dtype=torch.float64),
            "total": torch.tensor(0, dtype=torch.int64),
        })
        self.assertEqual(m.total.item(), int64_max)

        # 2. Boundary success: 2**63 - 2 + 1 == 2**63 - 1 succeeds cleanly, including under checkpointing.
        m_edge = twof.TwoFModel()
        m_edge.persistent(True)
        m_edge.load_state_dict({
            "sum_score": torch.tensor(100.0, dtype=torch.float64),
            "total": torch.tensor(int64_max - 1, dtype=torch.int64),
        })
        m_edge.update(silent, silent)
        self.assertEqual(m_edge.total.item(), int64_max)
        self.assertEqual(m_edge.sum_score.item(), 200.0)

        preds, target = MetricCheckpointRecomputation._pairs()
        for use_reentrant in (True, False):
            with self.subTest(checkpoint_boundary_reentrant=use_reentrant):
                m_ckpt = twof.TwoFModel()
                m_ckpt.persistent(True)
                m_ckpt.load_state_dict({
                    "sum_score": torch.tensor(100.0, dtype=torch.float64),
                    "total": torch.tensor(int64_max - 1, dtype=torch.int64),
                })
                y = preds[:1].clone().requires_grad_()
                torch.utils.checkpoint.checkpoint(
                    lambda x: m_ckpt(x, target[:1]).square(), y, use_reentrant=use_reentrant
                ).backward()
                self.assertEqual(m_ckpt.total.item(), int64_max)
                self.assertTrue(torch.isfinite(y.grad).all().item())

        # 3. Repeated self-merge hits 2**62 on step 62 and rejects step 63 atomically.
        m_self = twof.TwoFModel()
        m_self.persistent(True)
        m_self.load_state_dict({
            "sum_score": torch.tensor(1.0, dtype=torch.float64),
            "total": torch.tensor(1, dtype=torch.int64),
        })
        for _ in range(62):
            m_self.merge_state(m_self)
        self.assertEqual(m_self.total.item(), 1 << 62)
        self.assertEqual(m_self.sum_score.item(), float(1 << 62))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self_cached = m_self.compute()
        with self.assertRaises(OverflowError):
            m_self.merge_state(m_self)
        self.assertEqual(m_self.total.item(), 1 << 62)
        self.assertEqual(m_self.sum_score.item(), float(1 << 62))
        self.assertIs(m_self._computed, self_cached)

        # The per-example bound keeps checkpoints and merges far from float64 overflow.
        # We lift it to keep testing the overflow guard behind it.
        with patch.object(metric_module, "_MAX_SUM_PER_EXAMPLE", float("inf")):
            # 4. float64 sum_score overflow is rejected atomically in merge_state, update, and forward.
            m_f64 = twof.TwoFModel()
            m_f64.persistent(True)
            m_f64.load_state_dict({
                "sum_score": torch.tensor(1e308, dtype=torch.float64),
                "total": torch.tensor(1, dtype=torch.int64),
            })
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                f64_cached = m_f64.compute()
            with self.assertRaises(OverflowError):
                m_f64.merge_state(m_f64)
            self.assertEqual(m_f64.sum_score.item(), 1e308)
            self.assertEqual(m_f64.total.item(), 1)
            self.assertIs(m_f64._computed, f64_cached)

            with patch.object(
                metric_module,
                "two_f_model",
                lambda *_args, **_kwargs: torch.tensor([1e308], dtype=torch.float64),
            ):
                with self.assertRaises(OverflowError):
                    m_f64.update(silent, silent)
                self.assertEqual(m_f64.sum_score.item(), 1e308)
                self.assertEqual(m_f64.total.item(), 1)
                self.assertEqual(m_f64.update_count, 0)
                self.assertIs(m_f64._computed, f64_cached)

                with self.assertRaises(OverflowError):
                    m_f64(silent, silent)
                self.assertEqual(m_f64.sum_score.item(), 1e308)
                self.assertEqual(m_f64.total.item(), 1)
                self.assertEqual(m_f64.update_count, 0)
                self.assertIs(m_f64._computed, f64_cached)

            # 5. Remove only the addition guard, leaving real scoring and state reduction in place.
            class Unchecked(twof.TwoFModel):
                @patch.object(metric_module, "_check_state_addition", lambda *args, **kwargs: None)
                def update(self, preds, target):
                    super().update(preds, target)

                @patch.object(metric_module, "_check_state_addition", lambda *args, **kwargs: None)
                def _reduce_states(self, incoming_state):
                    super()._reduce_states(incoming_state)

            unchecked = Unchecked()
            unchecked.total.fill_(int64_max)
            unchecked.update(silent, silent)
            self.assertEqual(unchecked.total.item(), -(1 << 63))
            unchecked.total.fill_(int64_max)
            unchecked.sum_score.fill_(1e308)
            unchecked.merge_state(unchecked)
            self.assertEqual(unchecked.total.item(), -2)
            self.assertEqual(unchecked.sum_score.item(), float("inf"))

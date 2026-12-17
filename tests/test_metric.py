"""Normalized prediction-first calls against the PCM scorer installed from the wheel."""
import importlib.util
import unittest
import warnings

import torch
import torch2fmodel as twof
from torch2fmodel.functional import two_f_model

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
if HAS_TORCHMETRICS:
    import torchmetrics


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
        reported = twof.score_batch(reference[None], counts[None], chunk_frames=7).clipped
        count_gradient, = torch.autograd.grad(reported.sum(), counts)
        torch.testing.assert_close(preds.grad, (32768 * count_gradient).to(preds.dtype),
                                   rtol=0, atol=0)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_leading_dimensions_and_weighted_mean(self):
        preds, target = self.signals()
        metric = twof.TwoFModel(channel_dim=-2)
        batch = torch.stack((preds, target))
        refs = target.expand_as(batch)
        expected = twof.score_batch((refs * 32768).short(), batch.double() * 32768).clipped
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
        expected = twof.score_batch(ref[None], test[None]).clipped[0]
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

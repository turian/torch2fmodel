"""Compare the CUDA tile recurrence with the per-frame stages that CPU scoring runs.

_advance_stream uses the same operations on both devices, so this also runs on CPU.
"""
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch
from torch2fmodel.modulation import ModulationState
from torch2fmodel.temporal import _basic_retention, _temporal_spread

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
FRAMES = 33


def _excitation(device):
    g = torch.Generator().manual_seed(5)
    es = torch.rand((2, FRAMES, 2, 109), dtype=torch.float64, generator=g).pow(8) * 1e6
    es[0, 5:9] = 0  # Silence between sounds leaves only the carried state.
    es[1, :3] = 0  # Silence from the start ties the spread with the excitation at zero.
    es[1, 20] = es[1, 19]  # An unchanged frame puts the difference at its kink.
    return es.to(device)


def _by_frame(ref_es, tst_es, temporal, modulation, noise):
    zero = ref_es.new_zeros(ref_es[:, 0].shape)
    filtered = [zero, zero]
    states = [ModulationState(zero, zero, zero)] * 2
    rows = []
    for ref, tst in zip(ref_es.unbind(1), tst_es.unbind(1), strict=True):
        spread = [_temporal_spread(es, f, temporal) for es, f in zip((ref, tst), filtered, strict=True)]
        filtered = [s.filtered for s in spread]
        value, weight, ref_pattern, tst_pattern, *states = batch._modulation(ref, tst, *states, modulation, noise)
        rows.append((spread[0].pattern, spread[1].pattern, ref_pattern, tst_pattern, states[0].average))
    return [torch.stack(column, 1) for column in zip(*rows, strict=True)]


def _by_tile(ref_es, tst_es, temporal, modulation, size, *, carry=1):
    columns = []
    for es in (ref_es, tst_es):
        zero = es.new_zeros(es[:, 0].shape)
        filtered, state, rows = zero, ModulationState(zero, zero, zero), []
        for tile in es.split(size, 1):
            pattern, change, average, filtered, state = batch._advance_stream(
                tile, carry * filtered, state, temporal, modulation)
            rows.append((pattern, change, average))
        columns.append([torch.cat(column, 1) for column in zip(*rows, strict=True)])
    (rp, rc, ra), (tp, tc, _) = columns
    return [rp, tp, rc, tc, ra]


def tile_scorer(*edits):
    """Return a copy of batch.py that takes the CUDA branch on every device."""
    text = Path(batch.__file__).read_text()
    for old, new in (('if device.type == "cuda" and (_temporal', "if (_temporal"), *edits):
        if text.count(old) != 1:
            raise AssertionError(f"expected {old!r} once")
        text = text.replace(old, new)
    module = types.ModuleType("torch2fmodel._forced_tiles")
    module.__package__ = "torch2fmodel"
    exec(compile(text, "forced_tiles", "exec"), module.__dict__)
    return module


class StreamTileTests(unittest.TestCase):
    def test_tiles_match_the_per_frame_stages(self):
        for device in DEVICES:
            temporal, modulation = _basic_retention(0.030, device), _basic_retention(0.050, device)
            self.assertTrue(bool((temporal > 0).all() and (modulation > 0).all()))
            noise = batch._noise_weight(device)
            ref_es = _excitation(device)
            source = ref_es.flip(-1) * 0.5
            seeds = [torch.rand(ref_es.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(i)).to(device)
                     for i in range(2)]

            def gradient(rows, x):
                return torch.autograd.grad((rows[1] * seeds[0]).sum() + (rows[3] * seeds[1]).sum(), x)[0]

            x = source.clone().requires_grad_()
            expected = _by_frame(ref_es, x, temporal, modulation, noise)
            wanted = gradient(expected, x)
            for size in (1, 2, 16, 17, 32, FRAMES):
                with self.subTest(device=device, size=size):
                    y = source.clone().requires_grad_()
                    actual = _by_tile(ref_es, y, temporal, modulation, size)
                    # CPU pow can differ in the last bit between layouts, so CPU
                    # scoring keeps the per-frame stages and gets a rounding bound here.
                    if device == "cuda":
                        self.assertTrue(all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True)))
                    for a, e in zip(actual, expected, strict=True):
                        torch.testing.assert_close(a, e, rtol=1e-13, atol=0)
                    torch.testing.assert_close(gradient(actual, y), wanted, rtol=1e-12, atol=1e-12)
                    # Compare band sums with the per-frame reduction in _modulation.
                    sums = batch._sum_bands(actual[1][:, :size])
                    per_frame = [f.cumsum(-1)[..., -1] for f in expected[1][:, :size].unbind(1)]
                    if device == "cuda":
                        self.assertTrue(torch.equal(sums, torch.stack(per_frame, -1)))
            # Dropping the state carried between tiles must be noticed.
            broken = _by_tile(ref_es, source, temporal, modulation, 16, carry=0)
            self.assertFalse(torch.allclose(broken[1], expected[1], rtol=1e-6, atol=0))
            # At a tie, _tied_maximum splits the gradient. A strict comparison does not.
            y = source.clone().requires_grad_()
            with patch.object(batch, "_tied_maximum", lambda a, b: torch.where(a > b, a, b)):
                strict = _by_tile(ref_es, y, temporal, modulation, 16)
            torch.testing.assert_close(strict[1], expected[1], rtol=1e-13, atol=0)
            self.assertFalse(torch.allclose(gradient(strict, y), wanted, rtol=1e-6, atol=1e-6))

    def test_tile_branch_of_the_scorer_on_cpu(self):
        """Force the CUDA branch on CPU, so that CI without a GPU checks its wiring."""
        g = torch.Generator().manual_seed(13)
        reference = torch.randint(-10000, 10001, (2, 2, 1024 * 40 + 2048), dtype=torch.int16, generator=g)
        reference[1, :, 1024 * 30:] = 0  # The second clip ends early and leaves the batch.
        test = 0.7 * reference + 2000 * (torch.rand(reference.shape, dtype=torch.float64, generator=g) - 0.5)

        def run(module):
            x = test.clone().requires_grad_()
            features = module.features_batch(reference, x)
            return *features, *(torch.autograd.grad(f.sum(), x, retain_graph=True)[0] for f in features)

        def agrees(actual):
            return all(torch.allclose(a, e, rtol=1e-6, atol=1e-10) for a, e in zip(actual, expected, strict=True))

        expected = run(batch)
        forced = tile_scorer()
        with patch.object(forced, "_advance_stream", wraps=forced._advance_stream) as tiles:
            self.assertTrue(agrees(run(forced)))
        self.assertGreater(tiles.call_count, 2)
        for mistake in (
            ("average / (average + noise_weight)", "ref_change / (ref_change + noise_weight)"),
            ("tst_pattern, tst_change, tst_average, tst_filtered, tst_state =", "tst_pattern, tst_change, tst_average, _, tst_state ="),
        ):
            with self.subTest(mistake=mistake[1]):
                self.assertFalse(agrees(run(tile_scorer(mistake))))

    def test_replacing_a_stage_routes_every_frame_through_it(self):
        g = torch.Generator().manual_seed(11)
        samples = 1024 * 40 + 2048  # Modulation counts only after a 24-frame delay.
        reference = torch.rand((2, 2, samples), generator=g) - 0.5
        degraded = 0.7 * reference + 0.1 * (torch.rand(reference.shape, generator=g) - 0.5)

        def score(device):
            x = degraded.to(device).requires_grad_()
            details = twof.two_f_model_details(reference=reference.to(device), degraded=x, channel_dim=-2)
            return details, torch.autograd.grad(details.raw.sum(), x)[0]

        # _temporal_spread runs once per stream and frame, _modulation once per frame.
        for device in DEVICES:
            expected, wanted = score(device)
            for name, streams in (("_temporal_spread", 2), ("_modulation", 1)):
                original, calls = getattr(batch, name), []

                def observed(*args):
                    calls.append(None)
                    return original(*args)

                def detached(*args):
                    return original(*(a.detach() if isinstance(a, torch.Tensor) else a for a in args))

                with self.subTest(device=device, stage=name):
                    with patch.object(batch, "_advance_stream", side_effect=AssertionError("tile path")), \
                            patch.object(batch, name, observed):
                        actual, gradient = score(device)
                    self.assertEqual(len(calls), streams * expected.active_frames.max().item())
                    self.assertTrue(torch.equal(actual.raw, expected.raw))
                    self.assertTrue(torch.equal(actual.avg_mod_diff_1b, expected.avg_mod_diff_1b))
                    self.assertTrue(torch.equal(actual.adb_b, expected.adb_b))
                    torch.testing.assert_close(gradient, wanted, rtol=1e-6, atol=1e-10)
                    # A fault planted through the stage must still reach the gradient.
                    with patch.object(batch, name, detached):
                        self.assertGreater((score(device)[1] - wanted).abs().max().item(), 1e-6)
            # Restored stages use the tiles again, on CUDA only.
            with patch.object(batch, "_advance_stream", wraps=batch._advance_stream) as tiles:
                score(device)
            self.assertEqual(tiles.called, device == "cuda")


if __name__ == "__main__":
    unittest.main()

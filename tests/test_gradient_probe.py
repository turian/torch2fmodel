"""Check that the CUDA gradient probe tests the tiles that ordinary batch calls use.

A copy of batch.py that takes the CUDA tiles on every device stands in for a GPU.
"""
from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import batch

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments" / "batch"
sys.path.insert(0, str(EXPERIMENTS))
import gradient_observations  # noqa: E402
import probe_gradients as probe  # noqa: E402


def tiled_batch():
    source = Path(batch.__file__).read_text()
    gate = 'device.type == "cuda" and ('
    assert source.count(gate) == 1, "The tile condition moved"
    module = types.ModuleType("torch2fmodel._tiled_batch")
    module.__package__ = "torch2fmodel"
    exec(compile(source.replace(gate, "("), batch.__file__, "exec"), module.__dict__)
    return module


class TiledProbeTests(unittest.TestCase):
    def setUp(self):
        self.batch = tiled_batch()
        stack = ExitStack()
        self.addCleanup(stack.close)
        for module in (probe, gradient_observations):
            stack.enter_context(patch.object(module, "batch", self.batch))
        stack.enter_context(patch.object(probe, "tiled", lambda x: True, create=True))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def plant_in_tiles(self, change):
        original = self.batch._advance_stream

        def planted(es, filtered, state, *retentions):
            return original(*change(es, filtered, state), *retentions)

        return patch.object(self.batch, "_advance_stream", planted)

    def test_sweep_and_chunk_control_run_the_tiles(self):
        reference, test = (x[:2] for x in probe.mixed_fixture())
        # The whole sustained comparison, the finite differences and the chunk control.
        probe.compare("sustained", reference, test, 0)
        probe.cross_chunk(reference, test)
        # The asymmetric fixture also detaches the state carried between tiles.
        probe.compare("asymmetric", *probe.asymmetric(), 0)
        # A tile mistake in the shifted scores alone must reach the finite differences.
        _, baseline, gradients = gradient_observations.observed(reference, test, batched=True, active=0, backward=True)
        slope = probe.prefix_slope(gradients["raw"], test[0])
        with self.plant_in_tiles(lambda es, filtered, state: (es ** 1.001, filtered, state)), \
                self.assertRaisesRegex(ValueError, "branch-stable steps"):
            probe.sweep(reference, test, 0, baseline, slope)

    def test_a_changed_sign_excuses_no_sustained_difference(self):
        gradients = {name: torch.full((2, 4), 1e-3, dtype=torch.float64) for name in ("AvgModDiff1B", "ADBB", "raw")}
        signs = {name: {} for name in ("modulation difference", "envelope change", "signed dB")}
        probe.sustained_gate(gradients, gradients, signs)
        for name in gradients:
            # Far more than the comparison allows, and still below the ceiling for one element.
            moved = {**gradients, name: gradients[name] + 1e-6}
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"{name} gradient changed"):
                probe.sustained_gate(gradients, moved, signs)

    def test_each_feature_gradient_of_the_ordinary_call_is_checked(self):
        reference, test = probe.asymmetric()
        _, _, gradients = gradient_observations.observed(reference, test, batched=True, active=0, backward=True)
        scores, _, _ = gradient_observations.observed(reference, test, batched=True, active=0, backward=False)
        for name in ("AvgModDiff1B", "ADBB", "raw"):
            wrong = {**gradients, name: gradients[name] * 1.001}
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"{name} gradient differs"):
                probe.ordinary_gate(probe.ordinary_call(reference, test, 0, scores["raw"], wrong))
        probe.ordinary_gate(probe.ordinary_call(reference, test, 0, scores["raw"], gradients))


if __name__ == "__main__":
    unittest.main()

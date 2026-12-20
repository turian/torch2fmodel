"""Fast deterministic CI smoke tests for experiments/batch/diagnose_tied_gradients.py."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import batch, waveform


ROOT = Path(__file__).resolve().parents[1]
DIAG_PATH = ROOT / "experiments" / "batch" / "diagnose_tied_gradients.py"


def _load_diag():
    spec = importlib.util.spec_from_file_location("diagnose_tied_gradients_under_test", DIAG_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_tied_gradients_under_test"] = module
    spec.loader.exec_module(module)
    return module


diag = _load_diag()


def _stereo_pair_fixture(samples: int = 32768) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a 2-clip stereo fixture long enough (> 24 frames) to exercise AvgModDiff1B and ADBB."""
    t = torch.arange(samples, dtype=torch.float64) / 48000.0
    env0 = 0.55 + 0.45 * torch.sin(2.0 * math.pi * 6.0 * t)
    env1 = 0.60 + 0.40 * torch.cos(2.0 * math.pi * 4.5 * t)
    ref0_l = (env0 * (9000.0 * torch.sin(2.0 * math.pi * 440.0 * t) + 5000.0 * torch.sin(2.0 * math.pi * 1760.0 * t)))
    ref0_r = (env1 * (8000.0 * torch.cos(2.0 * math.pi * 660.0 * t) + 4500.0 * torch.sin(2.0 * math.pi * 2640.0 * t)))
    ref0 = torch.stack([ref0_l, ref0_r], dim=0).round().clamp(-32768, 32767).to(torch.int16)

    # Distinct active second clip so both lanes stay active across all chunks.
    ref1_l = (10000.0 * torch.sin(2.0 * math.pi * 550.0 * t)).round().clamp(-32768, 32767).to(torch.int16)
    ref1_r = (9500.0 * torch.cos(2.0 * math.pi * 880.0 * t)).round().clamp(-32768, 32767).to(torch.int16)
    ref1 = torch.stack([ref1_l, ref1_r], dim=0)

    g = torch.Generator().manual_seed(20260417)
    noise0 = torch.randn((2, samples), generator=g, dtype=torch.float64) * 1400.0
    test0 = (0.75 * ref0.to(torch.float64) + noise0).clamp(-32768.0, 32767.0)
    test1 = ref1.to(torch.float64)

    return torch.stack([ref0, ref1], dim=0), torch.stack([test0, test1], dim=0)


class DiagnoseTiedGradientsSmokeTests(unittest.TestCase):
    def test_observe_captures_three_unstacked_abs_sites_and_all_arms_succeed(self):
        ref, test = _stereo_pair_fixture(32768)
        scalar = diag.observe(ref, test, batched=False)
        baseline = diag.observe(ref, test, batched=True)

        self.assertEqual(tuple(scalar.operands.keys()), diag.ABS_CALLS)
        self.assertEqual(tuple(baseline.operands.keys()), diag.ABS_CALLS)
        self.assertEqual(diag.ABS_CALLS, ("ref_envelope", "test_envelope", "modulation"))

        n_frames = scalar.operands["modulation"].size(0)
        self.assertGreater(n_frames, 24)
        for site in diag.ABS_CALLS:
            self.assertEqual(scalar.operands[site].shape, (n_frames, 2, 109))
            self.assertEqual(baseline.operands[site].shape, (n_frames, 2, 2, 109))

        # Both modulation and ADB gradients must be genuinely active on this fixture.
        self.assertGreater(baseline.gradients["avg_mod_diff_1b"].abs().max().item(), 0.0)
        self.assertGreater(baseline.gradients["adb_b"].abs().max().item(), 0.0)

        emitted: list[dict] = []
        report = diag.run_diagnostic(
            ref,
            test,
            expected_frames=n_frames,
            require_switches=False,
            require_baseline_discrepancy=False,
            fixed_coordinates=((1, 26605),),
            emit=emitted.append,
        )
        self.assertEqual(
            set(report["outcomes"].keys()),
            {"native", "same_sign", "test_envelope", "modulation", "both", "restored"},
        )
        self.assertTrue(report["summary"]["all_forward_and_restoration_controls_passed"])
        self.assertEqual(len(emitted), 8)  # header + 6 arms + summary
        for arm in report["outcomes"].values():
            fixed, = arm["raw"]["fixed"]
            self.assertEqual(fixed["index"], (1, 26605))
            self.assertEqual(fixed["scalar"], scalar.gradients["raw"][1, 26605].item())
        self.assertEqual(report["header"]["batch"], baseline.values[:, 0].tolist())

    def test_agreement_rejects_a_sign_change_or_a_single_failed_coordinate(self):
        report = {
            "header": {"switches": {site: {"count": 0} for site in diag.ABS_CALLS}},
            "outcomes": {
                arm: {name: {"failed": 0} for name in ("avg_mod_diff_1b", "adb_b", "raw")}
                for arm in ("native", "same_sign", "test_envelope", "modulation", "both", "restored")
            },
        }
        diag.require_agreement(report)
        with patch.dict(report["outcomes"], clear=True):
            with self.assertRaisesRegex(ValueError, "gradient arms"):
                diag.require_agreement(report)
        with patch.dict(report["header"]["switches"]["test_envelope"], count=1):
            with self.assertRaisesRegex(ValueError, "test_envelope sign"):
                diag.require_agreement(report)
        with patch.dict(report["outcomes"]["restored"]["avg_mod_diff_1b"], failed=1):
            with self.assertRaisesRegex(ValueError, "restored avg_mod_diff_1b"):
                diag.require_agreement(report)

    def test_planted_flipped_signs_prove_backward_hook_intercepts_both_differentiable_sites(self):
        ref, test = _stereo_pair_fixture(32768)
        scalar = diag.observe(ref, test, batched=False)
        baseline = diag.observe(ref, test, batched=True)
        negated = {site: -tensor for site, tensor in scalar.operands.items()}

        for site in diag.SITES:
            with self.subTest(site=site):
                perturbed = diag.observe(
                    ref,
                    test,
                    batched=True,
                    scalar_operands=negated,
                    substitute=(site,),
                )
                # Forward values, operands, and ADBB gradient stay bitwise identical.
                diag.require_identical(f"{site} values", perturbed.values, baseline.values)
                for call_site in diag.ABS_CALLS:
                    diag.require_identical(
                        f"{site}/{call_site} operands",
                        perturbed.operands[call_site],
                        baseline.operands[call_site],
                    )
                diag.require_identical(
                    f"{site} adb_b gradient",
                    perturbed.gradients["adb_b"],
                    baseline.gradients["adb_b"],
                )
                # Modulation and raw gradients MUST change when backward signs are inverted.
                mod_delta = (perturbed.gradients["avg_mod_diff_1b"] - baseline.gradients["avg_mod_diff_1b"]).abs().max().item()
                raw_delta = (perturbed.gradients["raw"] - baseline.gradients["raw"]).abs().max().item()
                self.assertGreater(mod_delta, 0.0)
                self.assertGreater(raw_delta, 0.0)

    def test_structural_guards_reject_detached_site_and_unexpected_abs_call_counts(self):
        ref, test = _stereo_pair_fixture(4096)
        scalar = diag.observe(ref, test, batched=False)

        # ref_envelope is detached under torch.no_grad and cannot be substituted.
        with self.assertRaisesRegex(ValueError, "Unsupported substitution site"):
            diag.observe(ref, test, batched=True, scalar_operands=scalar.operands, substitute=("ref_envelope",))

        # Extra abs() call inside _modulation_detached must raise ValueError.
        orig_detached = waveform._modulation_detached

        def extra_abs(*args):
            out = orig_detached(*args)
            _ = args[1].abs()
            return out

        with patch.object(waveform, "_modulation_detached", extra_abs):
            with self.assertRaisesRegex(ValueError, "Unexpected extra abs call"):
                diag.observe(ref, test, batched=False)

        # Executing test_envelope under torch.no_grad must trip the grad-mode guard.
        orig_batch_mod = batch._modulation

        def detached_test_mod(*args):
            with torch.no_grad():
                return orig_batch_mod(*args)

        with patch.object(batch, "_modulation", detached_test_mod):
            with self.assertRaisesRegex(ValueError, "gradients enabled"):
                diag.observe(ref, test, batched=True)

        # Dropping abs() calls inside _modulation_detached must trip the sequence guard.
        def dropped_abs(ref_es, test_es, ref_state, test_state, retention, noise_weight):
            with torch.no_grad():
                _ = ref_es.abs()
            zero = test_es.sum(dim=-1) * 0.0
            return zero, zero.detach(), ref_es, test_es, ref_state, test_state

        with patch.object(batch, "_modulation", dropped_abs):
            with self.assertRaisesRegex(ValueError, "Unexpected abs call sequence"):
                diag.observe(ref, test, batched=True)


if __name__ == "__main__":
    unittest.main()

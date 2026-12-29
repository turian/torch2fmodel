"""Check the public API, signatures, and coverage semantics."""

from __future__ import annotations

from contextlib import redirect_stdout
from importlib import metadata
import importlib.util
import inspect
import math
from io import StringIO
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch2fmodel as twof

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ALL = [
    "ShortClipWarning",
    "TwoFModel",
    "TwoFModelDetails",
    "two_f_model",
    "two_f_model_details",
]

EXPECTED_DIR = sorted([*EXPECTED_ALL, "__version__"])

REMOVED_LEGACY_ATTRS = (
    "FeatureScore",
    "McGillFrames",
    "McGillRead",
    "McGillReadPlan",
    "TemporalSpread",
    "WaveformFeatures",
    "adb_b",
    "avg_mod_diff_1b",
    "features",
    "features_batch",
    "mcgill_frames",
    "mcgill_read_plan",
    "score_batch",
    "score_from_features",
    "temporal_spread",
)


def _sig_spec(callable_obj) -> list[tuple[str, inspect._ParameterKind, object]]:
    return [
        (param.name, param.kind, param.default)
        for param in inspect.signature(callable_obj).parameters.values()
    ]


class PublicApiSnapshot(unittest.TestCase):
    def test_exact_all_dir_and_version(self):
        self.assertEqual(sorted(twof.__all__), EXPECTED_ALL)
        self.assertNotIn("__version__", twof.__all__)
        self.assertEqual(dir(twof), EXPECTED_DIR)
        self.assertIsInstance(twof.__version__, str)
        self.assertTrue(twof.__version__)
        try:
            installed_version = metadata.version("torch2fmodel")
        except metadata.PackageNotFoundError:
            self.assertEqual(twof.__version__, "0+unknown")
        else:
            self.assertEqual(twof.__version__, installed_version)
            with (REPO_ROOT / "pyproject.toml").open("rb") as stream:
                self.assertEqual(installed_version, tomllib.load(stream)["project"]["version"])

    def test_version_fallback_when_distribution_uninstalled(self):
        had_cached = "__version__" in twof.__dict__
        cached_version = twof.__dict__.pop("__version__", None)
        try:
            with patch.object(
                metadata,
                "version",
                side_effect=metadata.PackageNotFoundError("torch2fmodel"),
            ) as mocked_version:
                self.assertEqual(twof.__version__, "0+unknown")
                mocked_version.assert_called_once_with("torch2fmodel")
                self.assertEqual(twof.__dict__.get("__version__"), "0+unknown")
        finally:
            twof.__dict__.pop("__version__", None)
            if had_cached:
                twof.__dict__["__version__"] = cached_version

    def test_removed_legacy_exports_absent_from_top_level(self):
        for name in REMOVED_LEGACY_ATTRS:
            with self.subTest(removed=name):
                self.assertNotIn(name, twof.__all__)
                self.assertNotIn(name, dir(twof))
                self.assertFalse(hasattr(twof, name))
                with self.assertRaises(AttributeError):
                    getattr(twof, name)

        # Internal submodule torch2fmodel.score remains importable as a module,
        # but the conflicting reference-first callable score() is removed.
        self.assertNotIn("score", twof.__all__)
        self.assertNotIn("score", dir(twof))
        self.assertFalse(callable(getattr(twof, "score", None)))
        if hasattr(twof, "score"):
            with self.assertRaises(TypeError):
                twof.score(torch.zeros(4096), torch.zeros(4096))  # type: ignore[operator]

    def test_exact_public_signatures(self):
        empty = inspect.Parameter.empty
        pos_or_kw = inspect.Parameter.POSITIONAL_OR_KEYWORD
        kw_only = inspect.Parameter.KEYWORD_ONLY
        var_kw = inspect.Parameter.VAR_KEYWORD

        self.assertEqual(
            _sig_spec(twof.two_f_model),
            [
                ("preds", pos_or_kw, empty),
                ("target", pos_or_kw, empty),
                ("fs", pos_or_kw, 48_000),
                ("channel_dim", kw_only, None),
                ("chunk_frames", kw_only, 16),
            ],
        )
        self.assertEqual(
            _sig_spec(twof.two_f_model_details),
            [
                ("reference", kw_only, empty),
                ("degraded", kw_only, empty),
                ("fs", kw_only, 48_000),
                ("channel_dim", kw_only, None),
                ("chunk_frames", kw_only, 16),
                ("return_coverage", kw_only, False),
            ],
        )
        self.assertEqual(
            twof.TwoFModelDetails._fields,
            (
                "raw",
                "clipped",
                "avg_mod_diff_1b",
                "adb_b",
                "active_frames",
                "has_active_reference",
            ),
        )
        self.assertEqual(
            _sig_spec(twof.TwoFModelDetails),
            [(name, pos_or_kw, empty) for name in twof.TwoFModelDetails._fields],
        )

        self.assertEqual(twof.ShortClipWarning.__mro__[1], UserWarning)

        if HAS_TORCHMETRICS:
            cls = twof.TwoFModel
            self.assertIs(cls.higher_is_better, True)
            self.assertIs(cls.is_differentiable, True)
            self.assertIs(cls.full_state_update, False)
            self.assertEqual(
                _sig_spec(cls.__init__),
                [
                    ("self", pos_or_kw, empty),
                    ("fs", pos_or_kw, 48_000),
                    ("channel_dim", kw_only, None),
                    ("chunk_frames", kw_only, 16),
                    ("kwargs", var_kw, empty),
                ],
            )
            self.assertEqual(
                _sig_spec(cls.forward),
                [
                    ("self", pos_or_kw, empty),
                    ("preds", pos_or_kw, empty),
                    ("target", pos_or_kw, empty),
                ],
            )
            self.assertEqual(
                _sig_spec(cls.update),
                [
                    ("self", pos_or_kw, empty),
                    ("preds", pos_or_kw, empty),
                    ("target", pos_or_kw, empty),
                ],
            )
            self.assertEqual(
                _sig_spec(cls.compute),
                [("self", pos_or_kw, empty)],
            )
            self.assertEqual(
                _sig_spec(cls.sync),
                [
                    ("self", pos_or_kw, empty),
                    ("dist_sync_fn", pos_or_kw, None),
                    ("process_group", pos_or_kw, None),
                    ("should_sync", pos_or_kw, True),
                    ("distributed_available", pos_or_kw, None),
                ],
            )

    def test_details_helpers(self):
        self_param = [("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty)]
        self.assertEqual(_sig_spec(twof.TwoFModelDetails.require_score), self_param)
        for name in ("profile", "score_or_nan"):
            self.assertIsInstance(getattr(twof.TwoFModelDetails, name), property)
        for name in ("profile", "score_or_nan", "require_score()"):
            self.assertIn(f"``{name}``", twof.TwoFModelDetails.__doc__)

    def test_score_or_nan_gradient_matches_clipped(self):
        t = torch.arange(48_000, dtype=torch.float32) / 48_000
        tone = 0.25 * torch.sin(2 * torch.pi * 1000 * t)
        noisy = tone + 0.05 * torch.sin(2 * torch.pi * 3100 * t)
        reference = torch.stack([tone, torch.zeros_like(tone)])
        degraded = torch.stack([noisy, noisy]).requires_grad_()
        details = twof.two_f_model_details(reference=reference, degraded=degraded)
        self.assertEqual(details.has_active_reference.tolist(), [True, False])
        self.assertGreater(details.clipped[0].item(), 0.)
        self.assertLess(details.clipped[0].item(), 100.)
        expected, = torch.autograd.grad(details.clipped[0], degraded, retain_graph=True)
        measured, = torch.autograd.grad(details.score_or_nan[0], degraded)
        self.assertGreater(expected[0].abs().max().item(), 0.)
        torch.testing.assert_close(measured, expected, rtol=0, atol=0)

    def test_release_runbook_tag_keeps_hash_lines(self):
        runbook = (REPO_ROOT / "docs" / "release.md").read_text(encoding="utf-8")
        commands = [line for line in runbook.splitlines() if "git tag -a " in line and " -F " in line]
        self.assertEqual(len(commands), 1)
        argv = shlex.split(commands[0])
        argv = argv[argv.index("git") + 1:]
        message = "Release\n\n## Verification\n#529 stays open.\n"
        with tempfile.TemporaryDirectory() as repo:
            def git(*args):
                return subprocess.run(
                    ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.com",
                     "-c", "tag.gpgSign=false", *args],
                    check=True, capture_output=True, text=True).stdout

            git("init", "-q")
            git("-c", "commit.gpgSign=false", "commit", "-q", "--allow-empty", "-m", "c")
            (Path(repo) / "message").write_text(message, encoding="utf-8")
            values = {"$tag": "v0", "$commit": "HEAD", "$tag_message": "message"}
            git(*(values.get(arg, arg) for arg in argv))
            self.assertEqual(git("tag", "-l", "--format=%(contents)", "v0").rstrip("\n"),
                             message.rstrip("\n"))

    def test_details_rejects_positional_arguments(self):
        x = torch.zeros(4096, dtype=torch.float32)
        with self.assertRaises(TypeError):
            twof.two_f_model_details(x, x)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            twof.two_f_model_details(x, degraded=x)  # type: ignore[misc]

    def test_silent_reference_coverage_and_canonical_parity(self):
        t = torch.arange(5120, dtype=torch.float32)
        loud_square = ((t // 24) % 2 * 2 - 1) * 0.25
        zeros = torch.zeros_like(loud_square)

        details = twof.two_f_model_details(reference=zeros, degraded=loud_square, fs=48_000)
        self.assertIsInstance(details, twof.TwoFModelDetails)
        self.assertEqual(details.active_frames.dtype, torch.int64)
        self.assertEqual(details.has_active_reference.dtype, torch.bool)
        self.assertEqual(details.active_frames.shape, ())
        self.assertEqual(details.has_active_reference.shape, ())
        self.assertEqual(details.active_frames.item(), 0)
        self.assertFalse(details.has_active_reference.item())
        self.assertEqual(details.avg_mod_diff_1b.item(), 0.0)
        self.assertEqual(details.adb_b.item(), 0.0)
        self.assertAlmostEqual(details.raw.item(), 118.530892825, places=8)
        self.assertEqual(details.clipped.item(), 100.0)
        self.assertTrue(torch.isnan(details.score_or_nan))
        with self.assertRaisesRegex(ValueError, "No retained reference frames"):
            details.require_score()

        # Canonical two_f_model preserves exact historical parity.
        direct = twof.two_f_model(loud_square, zeros, fs=48_000)
        torch.testing.assert_close(direct, details.clipped, rtol=0, atol=0)

    @torch.no_grad()
    def test_nonzero_reference_at_the_pcm_activity_threshold(self):
        # Each five-sample window has the same absolute PCM16 sum, even
        # across repetitions. McGill retains only sums strictly above 200.
        counts = torch.tensor([[40, -40, 40, -40, n] for n in (39, 40, 41)])
        samples = counts.repeat(1, 1024).float() / 32768
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                values = samples[[2, 0, 1]].to(device)
                details = twof.two_f_model_details(reference=values, degraded=values)
                self.assertEqual(details.profile, "mcgill_v1r0_audiolabs2020")
                self.assertEqual(details.active_frames.tolist(), [5, 0, 0])
                self.assertEqual(details.has_active_reference.tolist(), [True, False, False])
                measured = details.score_or_nan
                self.assertEqual(measured.device, values.device)
                self.assertEqual(measured.dtype, torch.float64)
                self.assertEqual(measured[0].item(), 100.)
                self.assertEqual(measured.isnan().tolist(), [False, True, True])
                self.assertTrue(measured.mean().isnan())
                with self.assertRaisesRegex(ValueError, "No retained reference frames"):
                    details.require_score()
                self.assertEqual(details.clipped.tolist(), [100., 100., 100.])
                for i, pair in enumerate(values):
                    one = twof.two_f_model_details(reference=pair, degraded=pair)
                    self.assertEqual(one.active_frames.item(), details.active_frames[i].item())
                    self.assertEqual(one.has_active_reference.item(), i == 0)
                    self.assertEqual(one.clipped.item(), 100.)
                    torch.testing.assert_close(one.score_or_nan, measured[i], equal_nan=True)
                    if i == 0:
                        self.assertEqual(one.require_score().item(), 100.)
                    else:
                        with self.assertRaises(ValueError):
                            one.require_score()

    def _assert_batch_matches_singles(self, reference, degraded, frames, **options):
        """Score every row alone and in a shuffled batch, and require the expected frame counts."""
        order = [2, 0, 1]
        details = twof.two_f_model_details(reference=reference[order], degraded=degraded[order], **options)
        self.assertEqual(details.active_frames.tolist(), [frames[j] for j in order])
        self.assertEqual(details.has_active_reference.tolist(), [frames[j] > 0 for j in order])
        for i, j in enumerate(order):
            one = twof.two_f_model_details(reference=reference[j], degraded=degraded[j], **options)
            self.assertEqual(one.active_frames.item(), frames[j])
            torch.testing.assert_close(one.clipped, details.clipped[i], rtol=0, atol=1e-10)
            torch.testing.assert_close(one.score_or_nan, details.score_or_nan[i], rtol=0, atol=1e-10,
                                       equal_nan=True)
        return details

    @torch.no_grad()
    def test_unequal_inputs_at_the_pcm_activity_threshold(self):
        # The reference alone decides which frames count, so a loud prediction
        # cannot activate a reference that stays at the threshold.
        counts = torch.tensor([[40, -40, 40, -40, n] for n in (39, 40, 41)])
        reference = counts.repeat(1, 1024).float() / 32768
        square = ((torch.arange(5120) // 24) % 2 * 2 - 1).float()
        degraded = reference + 0.25 * square
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                details = self._assert_batch_matches_singles(
                    reference.to(device), degraded.to(device), [0, 0, 5])
                # Shuffled rows are the active one, then the two inactive ones.
                self.assertLess(details.score_or_nan[0].item(), 100.)
                self.assertEqual(details.score_or_nan.isnan().tolist(), [False, True, True])
                self.assertEqual(details.clipped[1:].tolist(), [100., 100.])

    @torch.no_grad()
    def test_crossing_inside_an_endpoint_search_block(self):
        # Every five-sample window of 40 counts sums to exactly 200. One sample
        # of 41 lifts a window above it, so the first such window starts four
        # samples before the step. McGill searches in 2,048-sample blocks; these
        # steps lie inside the second one, on either side of frame 3's start.
        counts = torch.full((3, 8192), 40.)
        counts[0, 3075:] = 41
        counts[1, 3076:] = 41
        reference = counts / 32768
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                values = reference.to(device)
                self._assert_batch_matches_singles(values, values, [6, 5, 0])

    @torch.no_grad()
    def test_stereo_channels_that_start_at_different_samples(self):
        # McGill takes the later channel's start when both become active in the
        # first active block, and ignores a channel that starts in a later block.
        def pair(left, right):
            counts = torch.zeros(2, 8192)
            counts[0, left:] = 41
            counts[1, right:] = 41
            return counts / 32768

        reference = torch.stack([pair(100, 1500), pair(1500, 100), pair(100, 5000)])
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                values = reference.to(device)
                self._assert_batch_matches_singles(values, values, [7, 7, 8], channel_dim=-2)

    @torch.no_grad()
    def test_quiet_bands_alone_and_permuted(self):
        t = torch.arange(48_000, dtype=torch.float64) / 48_000
        for hz in (1000, 15000):
            tone = torch.sin(2 * torch.pi * hz * t).float()
            quiet = 1e-6 * tone
            loud = quiet + 0.5 * tone
            for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
                with self.subTest(hz=hz, device=device):
                    ref = torch.stack([quiet, quiet, loud, loud]).to(device)
                    deg = torch.stack([quiet, loud, quiet, loud]).to(device)
                    order = [2, 0, 3, 1]
                    batch = dict(reference=ref[order], degraded=deg[order], fs=48_000)
                    details, coverage = twof.two_f_model_details(**batch, return_coverage=True)
                    self.assertEqual(details.active_frames.tolist(), [46, 0, 46, 0])
                    self.assertEqual(details.has_active_reference.tolist(), [True, False, True, False])
                    self.assertEqual(details.score_or_nan.isnan().tolist(), [False, True, False, True])
                    self.assertEqual(details.score_or_nan[0].item(), details.clipped[0].item())
                    self.assertEqual(details.clipped[1:].tolist(), [100., 100., 100.])
                    self.assertLess(details.clipped[0].item(), 100.)
                    self.assertEqual(coverage.last_examined_sample.tolist(), [47999, -1, 47999, -1])
                    expected_energy = deg[order].double().square().sum(-1)
                    expected_energy[details.has_active_reference] = 0
                    torch.testing.assert_close(coverage.unexamined_prediction_energy, expected_energy,
                                               rtol=1e-12, atol=0)
                    self.assertGreater(coverage.unexamined_prediction_energy[3].item(), 6000)
                    # Residuals cover the entire aligned pair, even when no frame was retained.
                    residual = (deg[order].double() - ref[order].double()).square().mean(-1)
                    torch.testing.assert_close(residual, residual.new_tensor([0.125, 0., 0., 0.125]),
                                               rtol=1e-6, atol=0)
                    for i, j in enumerate(order):
                        pair = dict(reference=ref[j], degraded=deg[j], fs=48_000)
                        single, info = twof.two_f_model_details(**pair, return_coverage=True)
                        for group, scalar in ((details, single), (coverage, info)):
                            for values, value in zip(group, scalar, strict=True):
                                torch.testing.assert_close(values[i], value, rtol=0, atol=1e-10)
                        if j < 2:
                            self.assertAlmostEqual(single.raw.item(), 118.53089282462454, places=10)

    def test_opt_in_coverage_finds_unscored_suffix_even_with_modulation(self):
        target = torch.zeros(65536)
        target[:32768] = 0.25
        preds = target.clone()
        preds[33792:] = 1.0
        details, coverage = twof.two_f_model_details(
            reference=target, degraded=preds.requires_grad_(), return_coverage=True)
        self.assertEqual(details.clipped.item(), 100.)
        self.assertTrue(details.has_active_reference.item())
        self.assertEqual(details.active_frames.item(), 32)
        self.assertEqual(details.require_score().item(), 100.)
        self.assertTrue(details.score_or_nan.requires_grad)
        self.assertTrue(details.raw.requires_grad)
        self.assertEqual(coverage.modulation_eligible_frames.item(), 8)
        self.assertEqual(coverage.detected_frames.item(), 0)
        self.assertEqual(coverage.last_examined_sample.item(), 33791)
        self.assertEqual(coverage.unexamined_prediction_energy.item(), 31744.)
        self.assertEqual(coverage.clipping_status.item(), 2)
        self.assertTrue(all(t.shape == () and not t.requires_grad for t in coverage))
        clean = twof.two_f_model_details(reference=target, degraded=target)
        for actual, expected in zip(details, clean, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_coverage_counts_retained_frames_and_both_channels(self):
        target = torch.zeros(2, 2, 25599)
        target[:, 0] = 0.25
        preds = torch.zeros_like(target)
        # DC against silence can stay below Pc = 0.5. A 1 kHz square wave
        # in the prediction drives the in-band positive control.
        preds[:, 0] = ((torch.arange(25599) // 24) % 2 * 2 - 1) * 0.5
        preds[:, 1, -1] = 0.5
        details, coverage = twof.two_f_model_details(
            reference=target, degraded=preds, channel_dim=0, return_coverage=True)
        self.assertEqual(coverage._fields, (
            "modulation_eligible_frames", "detected_frames", "last_examined_sample",
            "unexamined_prediction_energy", "clipping_status",
        ))
        self.assertEqual([v.dtype for v in details], [torch.float64] * 4 + [torch.int64, torch.bool])
        self.assertEqual([v.dtype for v in coverage], [torch.int64] * 3 + [torch.float64, torch.int64])
        for value in (*details, *coverage):
            self.assertEqual(value.shape, (2,))
            self.assertEqual(value.device, preds.device)
        self.assertEqual(details.active_frames.tolist(), [24, 0])
        self.assertEqual(details.score_or_nan.isnan().tolist(), [False, True])
        with self.assertRaises(ValueError):
            details.require_score()
        self.assertEqual(coverage.modulation_eligible_frames.tolist(), [0, 0])
        self.assertEqual(coverage.detected_frames[0].item(), 24)
        self.assertEqual(coverage.detected_frames[1].item(), 0)
        self.assertEqual(coverage.last_examined_sample.tolist(), [25598, -1])
        self.assertEqual(coverage.unexamined_prediction_energy.tolist(), [0., 0.5])
        target = torch.full((25600,), 0.25)
        _, at_delay = twof.two_f_model_details(reference=target, degraded=target, return_coverage=True)
        self.assertEqual(at_delay.modulation_eligible_frames.item(), 1)
        with self.assertRaisesRegex(TypeError, "return_coverage"):
            twof.two_f_model_details(reference=target, degraded=target, return_coverage=1)

    def test_details_matches_two_f_model_and_enforces_argument_order(self):
        t = torch.arange(8192, dtype=torch.float64) / 48_000
        ref = 0.25 * torch.sin(2.0 * torch.pi * 440.0 * t)
        # Asymmetric low-level distortion so swapping (preds, target) changes the score.
        deg = (ref + 0.05 * torch.sin(2.0 * torch.pi * 2200.0 * t)).clamp(-1.0, 1.0)
        silent = torch.zeros_like(ref)

        preds_batch = torch.stack([deg, deg])
        target_batch = torch.stack([ref, silent])

        direct = twof.two_f_model(preds_batch, target_batch, fs=48_000)
        details = twof.two_f_model_details(reference=target_batch, degraded=preds_batch, fs=48_000)
        torch.testing.assert_close(details.clipped, direct, rtol=0, atol=0)
        self.assertEqual(details.has_active_reference.tolist(), [True, False])
        self.assertGreater(details.active_frames[0].item(), 0)
        self.assertEqual(details.active_frames[1].item(), 0)

        # Swapping positional (preds, target) produces a strictly different score.
        swapped = twof.two_f_model(target_batch, preds_batch, fs=48_000)
        self.assertNotEqual(swapped[0].item(), direct[0].item())
        self.assertLess(swapped[1].item(), 50.0)
        self.assertEqual(direct[1].item(), 100.0)

        # Stereo joint channels with channel_dim=-2 and autograd through raw.
        stereo_ref = torch.stack([ref, 0.20 * torch.sin(2.0 * torch.pi * 660.0 * t)])
        stereo_deg = torch.stack([deg, 0.14 * torch.sin(2.0 * torch.pi * 660.0 * t)]).requires_grad_()
        stereo_ref_grad = stereo_ref.clone().requires_grad_()
        stereo_details = twof.two_f_model_details(
            reference=stereo_ref_grad,
            degraded=stereo_deg,
            fs=48_000,
            channel_dim=-2,
        )
        stereo_direct = twof.two_f_model(stereo_deg, stereo_ref_grad, fs=48_000, channel_dim=-2)
        torch.testing.assert_close(stereo_details.clipped, stereo_direct, rtol=0, atol=0)
        self.assertEqual(stereo_details.active_frames.shape, ())
        self.assertGreater(stereo_details.active_frames.item(), 0)
        self.assertTrue(stereo_details.has_active_reference.item())
        stereo_details.raw.backward()
        self.assertIsNone(stereo_ref_grad.grad)
        self.assertIsNotNone(stereo_deg.grad)
        self.assertTrue(torch.isfinite(stereo_deg.grad).all())
        self.assertGreater(stereo_deg.grad.abs().max().item(), 0.0)

        # vmap rejection on two_f_model_details.
        with self.assertRaisesRegex(RuntimeError, r"torch\.func\.vmap.*two_f_model_details"):
            torch.func.vmap(
                lambda d: twof.two_f_model_details(reference=ref, degraded=d).clipped
            )(preds_batch)

        # Validation of fs and chunk_frames before input conversion.
        with self.assertRaisesRegex(ValueError, "fs"):
            twof.two_f_model_details(reference=None, degraded=None, fs=44_100)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "chunk_frames"):
            twof.two_f_model_details(reference=None, degraded=None, chunk_frames=0)  # type: ignore[arg-type]

    def test_torch_func_transforms_on_two_f_model_details(self):
        t = torch.arange(4096, dtype=torch.float64) / 48_000
        ref = 0.25 * torch.sin(2.0 * torch.pi * 440.0 * t)
        deg = (ref + 0.05 * torch.sin(2.0 * torch.pi * 2200.0 * t)).clamp(-1.0, 1.0)

        deg_req = deg.clone().requires_grad_()
        raw_eager = twof.two_f_model_details(reference=ref, degraded=deg_req, fs=48_000).raw
        raw_eager.backward()
        expected_grad = deg_req.grad
        self.assertIsNotNone(expected_grad)
        self.assertTrue(torch.isfinite(expected_grad).all())
        self.assertGreater(expected_grad.abs().max().item(), 0.0)

        fn = lambda x: twof.two_f_model_details(reference=ref, degraded=x, fs=48_000).raw

        # torch.func.grad matches .backward() bitwise.
        func_grad = torch.func.grad(fn)(deg)
        torch.testing.assert_close(func_grad, expected_grad, rtol=0, atol=0)

        # torch.func.vjp matches eager primal and .backward() bitwise.
        primal, vjp_fn = torch.func.vjp(fn, deg)
        torch.testing.assert_close(primal, raw_eager.detach(), rtol=0, atol=0)
        torch.testing.assert_close(vjp_fn(torch.ones_like(primal))[0], expected_grad, rtol=0, atol=0)

        # torch.func.jacrev over a 2-clip batch matches batched .backward() bitwise and is block diagonal.
        deg2 = (ref + 0.09 * torch.sin(2.0 * torch.pi * 1760.0 * t)).clamp(-1.0, 1.0)
        ref_batch = torch.stack([ref, ref])
        deg_batch = torch.stack([deg, deg2])
        deg_batch_req = deg_batch.clone().requires_grad_()
        twof.two_f_model_details(reference=ref_batch, degraded=deg_batch_req, fs=48_000).raw.sum().backward()
        jac = torch.func.jacrev(
            lambda x: twof.two_f_model_details(reference=ref_batch, degraded=x, fs=48_000).raw
        )(deg_batch)
        self.assertEqual(jac.shape, (2, 2, 4096))
        torch.testing.assert_close(jac[0, 0], deg_batch_req.grad[0], rtol=0, atol=0)
        torch.testing.assert_close(jac[1, 1], deg_batch_req.grad[1], rtol=0, atol=0)
        torch.testing.assert_close(jac[0, 1], torch.zeros_like(deg), rtol=0, atol=0)
        torch.testing.assert_close(jac[1, 0], torch.zeros_like(deg), rtol=0, atol=0)

        # torch.func.hessian on one retained frame (1024 samples) is finite, nonzero, and symmetric.
        short_ref, short_deg = ref[:1024], deg[:1024]
        short_details = twof.two_f_model_details(reference=short_ref, degraded=short_deg, fs=48_000)
        self.assertEqual(short_details.active_frames.item(), 1)
        hessian = torch.func.hessian(
            lambda x: twof.two_f_model_details(reference=short_ref, degraded=x, fs=48_000).raw
        )(short_deg)
        self.assertEqual(hessian.shape, (1024, 1024))
        self.assertTrue(torch.isfinite(hessian).all())
        self.assertGreater(hessian.abs().max().item(), 0.0)
        torch.testing.assert_close(hessian, hessian.T, rtol=0, atol=1e-9 * hessian.abs().max().item())


def _python_examples(name):
    lines = (REPO_ROOT / name).read_text(encoding="utf-8").splitlines()
    markdown = "\n".join(line.removeprefix("> ") if line != ">" else "" for line in lines)
    blocks = re.findall(r"^```python\n(.*?)\n```$", markdown, re.MULTILINE | re.DOTALL)
    return [compile(block, name, "exec") for block in blocks]


class RunnableExamplesSmoke(unittest.TestCase):
    def test_pcm_migration_examples(self):
        # The README supplies the two PCM tensors assumed in the migration guide.
        inputs = {}
        for name in ("README.md", "COMPATIBILITY.md"):
            with self.subTest(name=name):
                namespace = inputs.copy()
                exec(_python_examples(name)[0], namespace)
                inputs = {key: namespace[key] for key in ("reference_pcm", "test_pcm")}
                # Swapping the active reference and silent estimate loses all active frames.
                details = namespace["details"]
                self.assertTrue(details.has_active_reference.item())
                score = twof.two_f_model(inputs["test_pcm"].double() / 32768,
                                         inputs["reference_pcm"].double() / 32768, channel_dim=0)
                self.assertEqual(score.shape, ())
                self.assertEqual(score.dtype, torch.float64)
                torch.testing.assert_close(namespace["clipped"], score, rtol=0, atol=0)
                torch.testing.assert_close(namespace["raw"], details.raw, rtol=0, atol=0)

    def test_readme_diagnostics_and_collection(self):
        _, coverage, batch_mean, collection, diagnostics, compiled = _python_examples("README.md")
        target = torch.full((5120,), 0.25)
        preds = torch.zeros_like(target)
        namespace = dict(twof=twof, preds=preds, target=target)
        with redirect_stdout(StringIO()):
            exec(coverage, namespace)
            self.assertEqual(namespace["coverage"].unexamined_prediction_energy.item(), 0)
            exec(diagnostics, namespace)
            self.assertTrue(namespace["details"].has_active_reference.item())
        # test_compile_contract.py runs the compiler. Here we check that the example runs.
        torch.manual_seed(0)
        noisy = (torch.rand(5120) - 0.5).requires_grad_()
        with patch.object(torch, "compile", lambda model: model):
            exec(compiled, dict(torch=torch, twof=twof, model=torch.nn.Identity(), noisy=noisy, clean=noisy.detach() / 2))
        self.assertTrue(noisy.grad.isfinite().all() and noisy.grad.any())
        if HAS_TORCHMETRICS:
            example = {}
            exec(batch_mean, example)
            expected = twof.two_f_model(example["preds"], example["target"])
            self.assertEqual(expected.shape, (2,))
            self.assertNotEqual(*expected.tolist())
            torch.testing.assert_close(example["batch_mean"].double(), expected.mean())
            self.assertGreater(example["preds"].grad.abs().max().item(), 0)
            batch = (preds.repeat(1, 2, 1), target.repeat(1, 2, 1))
            namespace.update(device="cpu", local_loader=[batch])
            exec(collection, namespace)
            means = namespace["global_means"]
            torch.testing.assert_close(means["two_f_mono"], twof.two_f_model(*batch).mean())
            torch.testing.assert_close(means["two_f_stereo"],
                                       twof.two_f_model(*batch, channel_dim=-2).mean())

    def test_evaluate_recipe(self):
        out = StringIO()
        with redirect_stdout(out):
            ns = runpy.run_path(str(REPO_ROOT / "examples/evaluate.py"), run_name="__main__")
        text = out.getvalue()
        self.assertIn("Eligible 2/3", text)
        self.assertIn("Has active reference:", text)
        summary = ns["evaluate_batch"](*ns["make_synthetic_batch"]())
        self.assertEqual(summary["profile"], "mcgill_v1r0_audiolabs2020")
        self.assertEqual(summary["has_active_reference"], [True, True, False])
        self.assertEqual(summary["eligible"], 2)
        self.assertIsNone(summary["all_pairs_mean"])
        self.assertEqual(summary["residual_mse"][0], 0.)
        self.assertGreater(summary["residual_mse"][2], 0.)
        preds, target = ns["make_synthetic_batch"]()
        # Direct sum over all stereo samples, independent of the tensor reduction.
        expected = [
            math.fsum((a - b) ** 2 for a, b in zip(p.flatten().tolist(), t.flatten().tolist(), strict=True))
            / p.numel() for p, t in zip(preds, target, strict=True)
        ]
        for actual, value in zip(summary["residual_mse"], expected, strict=True):
            self.assertAlmostEqual(actual, value, places=14)
        direct = twof.two_f_model(preds, target, fs=48_000, channel_dim=-2)
        self.assertEqual(summary["clipped"], direct.tolist())
        active = ns["evaluate_batch"](preds[:2], target[:2])
        self.assertEqual(active["all_pairs_mean"], active["active_mean"])
        empty = ns["evaluate_batch"](preds[2:], target[2:])
        self.assertIsNone(empty["all_pairs_mean"])
        self.assertIsNone(empty["active_mean"])

    def test_train_recipe(self):
        out = StringIO()
        with redirect_stdout(out):
            ns = runpy.run_path(str(REPO_ROOT / "examples/train.py"), run_name="__main__")
        self.assertIn("Initial 2f score:", out.getvalue())
        res = ns["run_training_demo"](steps=4)
        self.assertGreater(res["final_score"], res["initial_score"])

    @unittest.skipUnless(
        HAS_TORCHMETRICS and dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "requires torch2fmodel[metrics] and POSIX gloo",
    )
    def test_distributed_eval_recipe(self):
        cmd = [sys.executable]
        if sys.flags.isolated:
            cmd.append("-I")
        cmd.append(str(REPO_ROOT / "examples/distributed_eval.py"))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(
            result.returncode,
            0,
            f"distributed_eval.py failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("Distributed active-reference 2f mean (2 ranks):", result.stdout)

    @unittest.skipUnless(
        HAS_TORCHMETRICS and dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "requires torch2fmodel[metrics] and POSIX gloo",
    )
    def test_distributed_eval_reports_a_failed_worker(self):
        ns = runpy.run_path(str(REPO_ROOT / "examples/distributed_eval.py"), run_name="distributed_eval_test")
        environment = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE")}

        def run(codes):
            # Stand in for the two workers. They have exited, each with its own code.
            workers = [Mock(**{"wait.return_value": code, "poll.return_value": code}) for code in codes]
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["distributed_eval.py"]),
                patch.object(subprocess, "Popen", side_effect=workers) as start,
            ):
                try:
                    ns["main"]()
                finally:
                    self.assertEqual(start.call_count, 2)

        run((0, 0))
        for codes in ((3, 0), (0, 3), (0, -9)):
            with self.subTest(codes=codes), self.assertRaisesRegex(SystemExit, "Distributed worker exited non-zero"):
                run(codes)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_distributed_eval_sets_cuda_device_before_nccl_init(self):
        ns = runpy.run_path(str(REPO_ROOT / "examples/distributed_eval.py"), run_name="distributed_eval_test")
        events: list[tuple[str, object]] = []

        class _StopAfterInit(RuntimeError):
            pass

        def fake_set_device(device: torch.device) -> None:
            events.append(("set_device", device))

        def fake_init_process_group(*, backend: str) -> None:
            events.append(("init_process_group", backend))
            raise _StopAfterInit()

        original_threads = torch.get_num_threads()
        try:
            with (
                patch.dict(os.environ, {"LOCAL_RANK": "3"}),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "set_device", side_effect=fake_set_device),
                patch.object(dist, "init_process_group", side_effect=fake_init_process_group),
                self.assertRaises(_StopAfterInit),
            ):
                ns["run_rank"](1, 2)
        finally:
            torch.set_num_threads(original_threads)

        self.assertEqual(torch.get_num_threads(), original_threads)

        self.assertEqual(
            events,
            [
                ("set_device", torch.device("cuda", 3)),
                ("init_process_group", "nccl"),
            ],
        )


def _score_or_nan(degraded, reference, **kwargs):
    return twof.two_f_model_details(reference=reference, degraded=degraded, **kwargs).score_or_nan


def _pair():
    """One covered row and one silent-reference row, with a sample on the positive rail."""
    t = torch.arange(8192, dtype=torch.float32) / 48_000
    tone = 0.25 * torch.sin(2 * torch.pi * 1000 * t)
    noisy = tone + 0.05 * torch.sin(2 * torch.pi * 3100 * t)
    degraded = torch.stack([noisy, noisy])
    degraded[1, 0] = 1.0
    return torch.stack([tone, torch.zeros_like(tone)]), degraded


class MissingRowGradientTests(unittest.TestCase):
    """A row without retained frames scores NaN, so its derivatives must not read as zero."""

    def assert_bad_row(self, grad):
        self.assertTrue(grad[1].isnan().all())
        self.assertTrue(grad[0].isfinite().all())
        self.assertEqual(grad[0].count_nonzero().item(), 0)

    def test_reverse_mode_marks_only_the_row_that_the_loss_reads(self):
        reference, degraded = _pair()
        x = degraded.clone().requires_grad_()
        details = twof.two_f_model_details(reference=reference, degraded=x)
        score = details.score_or_nan
        self.assertEqual(score.isnan().tolist(), [False, True])
        bad, = torch.autograd.grad(score[1], x, retain_graph=True)
        self.assert_bad_row(bad)
        total, = torch.autograd.grad(score.sum(), x, retain_graph=True)
        self.assertTrue(total[1].isnan().all())
        # The control: a constant NaN fill, as the property used to be, reads as a zero gradient.
        filled = details.clipped.masked_fill(~details.has_active_reference, float("nan"))
        silent, = torch.autograd.grad(filled[1], x, retain_graph=True)
        self.assertTrue(filled[1].isnan())
        self.assertEqual(silent.count_nonzero().item(), 0)
        expected, = torch.autograd.grad(details.clipped[0], x, retain_graph=True)
        self.assertGreater(expected[0].abs().max().item(), 0)
        self.assertEqual(expected[1].count_nonzero().item(), 0)
        for loss in (score[0], score[details.has_active_reference].sum(), score.nanmean(),
                     torch.where(score.isnan(), 0.0, score).sum()):
            kept, = torch.autograd.grad(loss, x, retain_graph=True)
            torch.testing.assert_close(kept, expected, rtol=0, atol=0)

    def test_transforms_and_channels(self):
        reference, degraded = _pair()
        bad = torch.func.grad(lambda x: _score_or_nan(x, reference)[1])(degraded)
        self.assert_bad_row(bad)
        jacobian = torch.func.jacrev(_score_or_nan)(degraded, reference)
        self.assert_bad_row(jacobian[1])
        self.assertEqual(jacobian[0, 1].count_nonzero().item(), 0)
        tangent = torch.func.jvp(lambda x: _score_or_nan(x, reference), (degraded,), (torch.ones_like(degraded),))[1]
        self.assertEqual(tangent.isnan().tolist(), [False, True])
        # Stereo lanes with the channel axis last but one of a moved layout.
        stereo = lambda x: x[:, None].expand(-1, 2, -1).movedim(1, 0)
        x = stereo(degraded).clone().requires_grad_()
        score = _score_or_nan(x, stereo(reference), channel_dim=0)
        grad, = torch.autograd.grad(score[1], x)
        self.assert_bad_row(grad.movedim(0, 1))

    def test_forward_mode_of_a_covered_batch_matches_clipped(self):
        reference, degraded = (x[:1].double() for x in _pair())
        directions = 0.01 * torch.stack([reference, degraded - reference])

        def along(field):
            def score(p):
                moved = degraded + torch.einsum("i,ijt->jt", p, directions)
                details = twof.two_f_model_details(reference=reference, degraded=moved)
                return getattr(details, field)[0]
            return score

        point, tangent = torch.tensor([0.1, -0.2], dtype=torch.float64), torch.ones(2, dtype=torch.float64)
        for name, derivative in (
                ("jvp", lambda f: torch.func.jvp(f, (point,), (tangent,))[1]),
                ("hessian", lambda f: torch.func.hessian(f)(point))):
            with self.subTest(name):
                expected = derivative(along("clipped"))
                self.assertGreater(expected.abs().max().item(), 0)
                torch.testing.assert_close(derivative(along("score_or_nan")), expected, rtol=0, atol=0)

    def test_higher_derivatives_are_nan(self):
        # Too short for a frame, so each row is missing and cheap to differentiate.
        reference = torch.zeros(2, 32, dtype=torch.float64)
        degraded = torch.full((2, 32), 0.25, dtype=torch.float64)
        x = degraded.clone().requires_grad_()
        value = _score_or_nan(x, reference)[1]
        self.assertTrue(value.isnan())
        for order in range(1, 4):
            value, = torch.autograd.grad(value if order == 1 else value.sum(), x, create_graph=True)
            with self.subTest(order=order):
                self.assertTrue(value[1].isnan().all())
                self.assertEqual(value[0].count_nonzero().item(), 0)

        second = torch.func.hessian(lambda x: _score_or_nan(x, reference)[1])(degraded)
        self.assertTrue(second[1, :, 1].isnan().all())
        self.assertEqual(second[0].count_nonzero().item(), 0)
        for outer in (torch.func.jacfwd, torch.func.jacrev):
            for inner in (torch.func.jacfwd, torch.func.jacrev):
                with self.subTest(outer=outer.__name__, inner=inner.__name__):
                    second = outer(inner(_score_or_nan))(degraded, reference)
                    self.assertTrue(second[1, 1, :, 1].isnan().all())


if __name__ == "__main__":
    unittest.main()

"""Differential checks of the scalar, batch and normalized scoring paths before and after warmup."""
import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, read_plan, reducers, score as score_mod, waveform

# The documented absolute budget for scalar and batch raw scores on the same profile.
RAW_BUDGET = 4e-8
MOD_BUDGET = 1e-8
THRESHOLD_BOUNDARY_TOL = 1e-9
PRECURSOR_BUDGETS = (
    ("modulation", 1e-9, 1e-9),
    ("weights", 1e-10, 1e-10),
    ("probability", 1e-10, 0.0),
    ("steps", 1e-9, 1e-9),
)
CORNERS = (5, 1024, 2044, 2048, 3072, 4088, 4096)


def lengths():
    dense = {n + d for n in CORNERS for d in range(-2, 3)}
    return sorted(dense | {1, 2, 3, 333, 777, 1500, 2600, 3500, 4200})


def planted(n, channels, seed):
    """Seeded PCM16 reference with per-channel onsets and endings, and a noisy estimate."""
    g = torch.Generator().manual_seed(seed)
    amplitude = int(torch.randint(300, 20000, (), generator=g))
    reference = torch.randint(-amplitude, amplitude + 1, (channels, n), generator=g)
    for c in range(channels):
        onset = int(torch.randint(0, max(1, n // 2), (), generator=g))
        end = int(torch.randint(onset, n + 1, (), generator=g))
        reference[c, :onset] = 0
        reference[c, end:] = 0
    if channels == 2 and seed % 3 == 0:
        reference[seed % 2] = 0  # One silent channel exercises the stereo onset rule.
    reference = reference.short()
    noise = torch.randn((channels, n), generator=g, dtype=torch.float64) * (0.2 * amplitude)
    return reference, (reference.double() + noise).clamp(-32768, 32767)


def compare(reference, estimate):
    """Return a list of disagreements between the three public paths."""
    plan = read_plan.mcgill_read_plan(reference)
    scalar = waveform.score(reference, estimate)
    scalar_rows = waveform._precursors(reference, estimate)
    rows = batch._batch_precursors(reference[None], estimate[None])
    pcm = batch.score_batch(reference[None], estimate[None])
    # Powers of two scale exactly, so the normalized call sees the same operands.
    preds, target = estimate / 32768, reference.double() / 32768
    if reference.size(0) == 1:
        normalized = twof.two_f_model(preds[0], target[0])
    else:
        normalized = twof.two_f_model(preds, target, channel_dim=0)
    problems, excluded = [], False
    expected_indices = list(plan.retained)
    expected_eligible = [i for i in expected_indices if i >= reducers.MODULATION_DELAY_FRAMES]
    frames = len(expected_indices)
    scalar_indices = [r.absolute_frame for r in scalar_rows.plan.reads(reference) if r.retained_relative >= 0]
    batch_indices = torch.nonzero(rows.retained_mask[0], as_tuple=False).flatten().tolist()
    batch_eligible = torch.nonzero(rows.eligible_mask[0], as_tuple=False).flatten().tolist()
    frames_ok = (
        scalar_indices == expected_indices
        and scalar_rows.steps.numel() == frames
        and list(rows.plans[0].retained) == expected_indices
        and batch_indices == expected_indices
        and batch_eligible == expected_eligible
    )
    if not frames_ok:
        problems.append(("frames", expected_indices, scalar_indices,
                         scalar_rows.steps.numel(), batch_indices, batch_eligible))

    precursors_ok = frames_ok
    boundary_flip = False
    scalar_precursors = None
    batch_precursors = None
    flipped = None
    if frames_ok and frames > 0:
        mask = rows.retained_mask[0]
        scalar_precursors = {
            "modulation": scalar_rows.modulation,
            "weights": scalar_rows.weights,
            "probability": scalar_rows.probability,
            "steps": scalar_rows.steps,
        }
        batch_precursors = {
            "modulation": rows.modulation[0][:, mask],
            "weights": rows.weights[0][:, mask],
            "probability": rows.probability[0, mask],
            "steps": rows.steps[0, mask],
        }
        for name, atol, rtol in PRECURSOR_BUDGETS:
            s_val = scalar_precursors[name]
            b_val = batch_precursors[name]
            if s_val.shape != b_val.shape or not (torch.isfinite(s_val).all() and torch.isfinite(b_val).all()):
                precursors_ok = False
                problems.append(("precursor", name, tuple(s_val.shape), tuple(b_val.shape)))
                continue
            close = torch.isclose(s_val, b_val, atol=atol, rtol=rtol)
            if not close.all():
                precursors_ok = False
                idx = tuple(torch.nonzero(~close, as_tuple=False)[0].tolist())
                problems.append(("precursor", name, idx, s_val[idx].item(), b_val[idx].item()))

        scalar_prob = scalar_precursors["probability"]
        batch_prob = batch_precursors["probability"]
        flipped = (scalar_prob > 0.5) != (batch_prob > 0.5)
        if flipped.any():
            scalar_near = (scalar_prob[flipped] - 0.5).abs().max().item()
            batch_near = (batch_prob[flipped] - 0.5).abs().max().item()
            if scalar_near <= THRESHOLD_BOUNDARY_TOL and batch_near <= THRESHOLD_BOUNDARY_TOL:
                boundary_flip = True
            else:
                idx = int(torch.nonzero(flipped, as_tuple=False)[0].item())
                problems.append(("detected_mask", idx, scalar_prob[idx].item(), batch_prob[idx].item()))

    if abs(scalar.raw.item() - pcm.raw.item()) > RAW_BUDGET:
        # Allow a raw-score gap ONLY when scalar and batch precursors agree,
        # the retained (p > 0.5) masks actually flipped at a 0.5 boundary frame,
        # and aligning only those flipped frames accounts for the full gap.
        if frames_ok and frames > 0 and precursors_ok and boundary_flip:
            scalar_prob = scalar_precursors["probability"]
            batch_prob = batch_precursors["probability"]
            scalar_mod = reducers.avg_mod_diff_1b(
                scalar_precursors["modulation"],
                scalar_precursors["weights"],
                warmup_frames=plan.warmup_frames,
            )
            batch_mod = reducers.avg_mod_diff_1b(
                batch_precursors["modulation"],
                batch_precursors["weights"],
                warmup_frames=plan.warmup_frames,
            )
            scalar_own_raw = score_mod.score_from_features(
                scalar_mod, reducers.adb_b(scalar_prob, scalar_precursors["steps"])
            ).raw.item()
            batch_own_raw = score_mod.score_from_features(
                batch_mod, reducers.adb_b(batch_prob, batch_precursors["steps"])
            ).raw.item()
            scalar_with_batch_flips_raw = score_mod.score_from_features(
                scalar_mod,
                reducers.adb_b(torch.where(flipped, batch_prob, scalar_prob), scalar_precursors["steps"]),
            ).raw.item()
            batch_with_scalar_flips_raw = score_mod.score_from_features(
                batch_mod,
                reducers.adb_b(torch.where(flipped, scalar_prob, batch_prob), batch_precursors["steps"]),
            ).raw.item()
            explained = (
                abs(scalar_mod.item() - batch_mod.item()) <= MOD_BUDGET
                and abs(scalar.raw.item() - scalar_own_raw) <= RAW_BUDGET
                and abs(pcm.raw.item() - batch_own_raw) <= RAW_BUDGET
                and abs(scalar_with_batch_flips_raw - pcm.raw.item()) <= RAW_BUDGET
                and abs(batch_with_scalar_flips_raw - scalar.raw.item()) <= RAW_BUDGET
            )
            if explained:
                excluded = True
            else:
                problems.append((
                    "raw_unexplained",
                    scalar.raw.item(),
                    pcm.raw.item(),
                    scalar_own_raw,
                    batch_own_raw,
                    scalar_with_batch_flips_raw,
                    batch_with_scalar_flips_raw,
                ))
        else:
            problems.append(("raw", scalar.raw.item(), pcm.raw.item(), boundary_flip))
    if normalized.shape != () or normalized.item() != pcm.clipped.item():
        problems.append(("normalized", normalized.tolist(), pcm.clipped.item()))
    return problems, frames, pcm.clipped.item(), excluded


class PathAgreement(unittest.TestCase):
    def test_scalar_batch_and_normalized_agree_on_every_short_length(self):
        cases, retained, interior, excluded = 0, 0, 0, []
        for n in lengths():
            for channels in (1, 2):
                with self.subTest(samples=n, channels=channels):
                    problems, frames, clipped, near_threshold = compare(
                        *planted(n, channels, 7919 * n + channels))
                    self.assertEqual(problems, [])
                    cases += 1
                    retained += frames > 0
                    interior += 0 < clipped < 100
                    if near_threshold:
                        excluded.append((n, channels))
        # The sweep must actually compare retained frames and interior scores.
        print("cases, retained, interior, verified-boundary-flip exclusions", cases, retained, interior, excluded)
        self.assertEqual(cases, 2 * len(lengths()))
        self.assertGreater(retained, 40)
        self.assertGreater(interior, 20)

    def test_comparison_detects_a_dropped_frame(self):
        # Negative control: if the batch path drops its last retained frame,
        # the frame comparison must fail on some multi-frame case.
        original = batch.mcgill_read_plan

        def shortened(clip):
            plan = original(clip)
            stop = max(plan.retained.start, plan.retained.stop - 1)
            return plan._replace(retained=range(plan.retained.start, stop))

        caught = []
        with patch.object(batch, "mcgill_read_plan", shortened):
            for n in (3072, 4096, 4200):
                problems, frames, _, _ = compare(*planted(n, 2, 11 * n))
                if frames:
                    caught.append(problems[0][0])
        self.assertIn("frames", caught)

    def test_comparison_detects_shifted_frame_indices(self):
        # Negative control: shifting retained frames by +1 keeps the exact same
        # retained frame count while changing indices; comparison must catch it.
        original = batch.mcgill_read_plan

        def shifted(clip):
            plan = original(clip)
            if not plan.retained:
                return plan
            return plan._replace(retained=range(plan.retained.start + 1, plan.retained.stop + 1))

        caught = []
        with patch.object(batch, "mcgill_read_plan", shifted):
            for n in (3072, 4096, 4200):
                problems, frames, _, _ = compare(*planted(n, 2, 11 * n))
                if frames:
                    caught.append(problems[0][0])
        self.assertIn("frames", caught)

    def test_comparison_detects_missing_first_eligible_frame(self):
        ref, est = self._boundary_fixture(samples=32768)
        problems, frames, _, _ = compare(ref, est)
        self.assertEqual(problems, [])
        self.assertGreater(frames, 24)
        original = batch._batch_precursors

        def omit_first_eligible(*args, **kwargs):
            rows = original(*args, **kwargs)
            eligible = rows.eligible_mask.clone()
            self.assertTrue(eligible[0, 24])
            eligible[0, 24] = False
            return rows._replace(eligible_mask=eligible)

        with patch.object(batch, "_batch_precursors", omit_first_eligible):
            problems, _, _, _ = compare(ref, est)
        self.assertIn("frames", [problem[0] for problem in problems])

    def _boundary_fixture(self, samples=6144):
        t = torch.arange(samples, dtype=torch.float64) / 48000.0
        ref = torch.stack([
            (12000.0 * torch.sin(2.0 * torch.pi * 1000.0 * t)).round(),
            (10000.0 * torch.cos(2.0 * torch.pi * 660.0 * t)).round(),
        ], dim=0).to(torch.int16)
        est = (0.8 * ref.double() + 1500.0 * torch.sin(2.0 * torch.pi * 1750.0 * t)).clamp(-32768.0, 32767.0)
        self.assertGreaterEqual(len(read_plan.mcgill_read_plan(ref).retained), 2)
        return ref, est

    def test_unexplained_score_discrepancy_near_boundary_without_flip_fails(self):
        # Planted-mistake negative control: both paths have a retained frame within
        # 1e-12 of 0.5 with NO (p > 0.5) flip, plus an unexplained +0.5 raw score bug.
        ref, est = self._boundary_fixture()
        orig_scalar_pre = waveform._precursors
        orig_batch_pre = batch._batch_precursors
        orig_score_from_features = batch.score_from_features

        def scalar_near_boundary(r, e, **kw):
            rows = orig_scalar_pre(r, e, **kw)
            prob = rows.probability.clone()
            prob[0] = 0.5 - 1e-12
            return rows._replace(probability=prob)

        def batch_near_boundary(r, e, **kw):
            rows = orig_batch_pre(r, e, **kw)
            prob = rows.probability.clone()
            first = int(torch.nonzero(rows.retained_mask[0], as_tuple=False)[0].item())
            prob[0, first] = 0.5 - 1e-12
            return rows._replace(probability=prob)

        def biased_score(mod, adb):
            out = orig_score_from_features(mod, adb)
            raw = out.raw + 0.5
            return score_mod.FeatureScore(raw, raw.clamp(0.0, 100.0))

        with (patch.object(waveform, "_precursors", scalar_near_boundary),
              patch.object(batch, "_batch_precursors", batch_near_boundary),
              patch.object(batch, "score_from_features", biased_score)):
            problems, frames, _, excluded = compare(ref, est)
        self.assertGreater(frames, 0)
        self.assertFalse(excluded)
        self.assertIn("raw", [p[0] for p in problems])

    def test_unexplained_score_discrepancy_during_boundary_flip_fails(self):
        # Planted-mistake negative control: a genuine boundary flip occurs at 0.5,
        # AND an extra +0.5 unexplained bug is injected into the batch raw score.
        ref, est = self._boundary_fixture()
        orig_scalar_pre = waveform._precursors
        orig_batch_pre = batch._batch_precursors
        orig_score_from_features = batch.score_from_features

        def scalar_side(r, e, **kw):
            rows = orig_scalar_pre(r, e, **kw)
            prob = rows.probability.clone()
            steps = rows.steps.clone()
            prob.fill_(0.1)
            prob[0] = 0.5 - 1e-12
            steps[0] = 2.0
            return rows._replace(probability=prob, steps=steps)

        def batch_side(r, e, **kw):
            rows = orig_batch_pre(r, e, **kw)
            prob = rows.probability.clone()
            steps = rows.steps.clone()
            retained = torch.nonzero(rows.retained_mask[0], as_tuple=False).flatten()
            prob[0, retained] = 0.1
            first = int(retained[0].item())
            prob[0, first] = 0.5 + 1e-12
            steps[0, first] = 2.0
            return rows._replace(probability=prob, steps=steps)

        def biased_score(mod, adb):
            out = orig_score_from_features(mod, adb)
            raw = out.raw + 0.5
            return score_mod.FeatureScore(raw, raw.clamp(0.0, 100.0))

        with (patch.object(waveform, "_precursors", scalar_side),
              patch.object(batch, "_batch_precursors", batch_side),
              patch.object(batch, "score_from_features", biased_score)):
            problems, frames, _, excluded = compare(ref, est)
        self.assertGreater(frames, 0)
        self.assertFalse(excluded)
        self.assertIn("raw_unexplained", [p[0] for p in problems])

    def test_explained_boundary_flip_is_accepted_and_reported(self):
        # Positive control: a genuine 0.5 boundary flip with matching precursors
        # and exact flip attribution is excluded and reported cleanly.
        ref, est = self._boundary_fixture()
        orig_scalar_pre = waveform._precursors
        orig_batch_pre = batch._batch_precursors

        def scalar_side(r, e, **kw):
            rows = orig_scalar_pre(r, e, **kw)
            prob = rows.probability.clone()
            steps = rows.steps.clone()
            # Force frame 0 to straddle 0.5 and remaining frames below 0.5 so
            # the single flip shifts ADBB (and raw score) unambiguously.
            prob.fill_(0.1)
            prob[0] = 0.5 - 1e-12
            steps[0] = 2.0
            return rows._replace(probability=prob, steps=steps)

        def batch_side(r, e, **kw):
            rows = orig_batch_pre(r, e, **kw)
            prob = rows.probability.clone()
            steps = rows.steps.clone()
            retained = torch.nonzero(rows.retained_mask[0], as_tuple=False).flatten()
            prob[0, retained] = 0.1
            first = int(retained[0].item())
            prob[0, first] = 0.5 + 1e-12
            steps[0, first] = 2.0
            return rows._replace(probability=prob, steps=steps)

        with (patch.object(waveform, "_precursors", scalar_side),
              patch.object(batch, "_batch_precursors", batch_side)):
            problems, frames, _, excluded = compare(ref, est)
        self.assertGreater(frames, 0)
        self.assertEqual(problems, [])
        self.assertTrue(excluded)

    def test_comparison_detects_precursor_discrepancy_when_scores_agree(self):
        # Negative control: corrupting a non-detected retained frame's steps leaves
        # raw scores identical, so only direct precursor comparison catches it.
        ref, est = self._boundary_fixture()
        orig_scalar_pre = waveform._precursors
        orig_batch_pre = batch._batch_precursors

        def scalar_side(r, e, **kw):
            rows = orig_scalar_pre(r, e, **kw)
            prob = rows.probability.clone()
            prob[0] = 0.1
            return rows._replace(probability=prob)

        def batch_side(r, e, **kw):
            rows = orig_batch_pre(r, e, **kw)
            prob = rows.probability.clone()
            steps = rows.steps.clone()
            first = int(torch.nonzero(rows.retained_mask[0], as_tuple=False)[0].item())
            prob[0, first] = 0.1
            steps[0, first] = steps[0, first] + 1e-3
            return rows._replace(probability=prob, steps=steps)

        with (patch.object(waveform, "_precursors", scalar_side),
              patch.object(batch, "_batch_precursors", batch_side)):
            problems, frames, _, excluded = compare(ref, est)
        self.assertGreater(frames, 0)
        self.assertFalse(excluded)
        self.assertIn("precursor", [p[0] for p in problems])

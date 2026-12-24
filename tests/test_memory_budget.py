"""Pin saved-for-backward storage per channel-second in CPU CI with a negative control.

Tracks https://github.com/turian/torch2fmodel/issues/372 (and duplicate
https://github.com/turian/torch2fmodel/issues/374): neither CPU CI nor the
CUDA-only peak-memory check previously caught regressions in training memory.
"""

import json
import unittest
from unittest.mock import patch
import weakref

import torch

from _bitwise import same_bits
import torch2fmodel as twof
from torch2fmodel import batch, excitation, modulation
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.modulation import ModulationState
from torch2fmodel.reducers import MODULATION_DELAY_FRAMES

RATE = 48_000
BATCH_SIZE = 2
CHANNELS = 2
SECONDS = 2
CHUNK_FRAMES = 16
CHANNEL_SECONDS = float(BATCH_SIZE * CHANNELS * SECONDS)
MIB = float(2**20)

# Upper bound on live deduplicated saved-for-backward storage per channel-second
# (weak-ref live count at end of forward, excluding caller input storages).
#
# MEASURED at base 18064ed (post-PR #350) on this test's 8-channel-second stereo
# fixture (batch=2, channels=2, seconds=2, noise=0.05, chunk_frames=16),
# byte-identical on Torch 2.13.0+cpu and Torch 2.15.0+cpu:
# - live training path: 175,137,265 bytes (20.878 MiB/ch-s)
# - stacked-reference negative control: 346,461,559 bytes (41.301 MiB/ch-s, 1.978x)
#
# A 25.0 MiB/ch-s ceiling leaves 19.7% headroom (34,577,935 bytes, 4.122 MiB/ch-s)
# above the 20.878 MiB/ch-s baseline for minor Torch autograd shifts, while failing
# any increase above 19.7%, including a +33% PR #348-style step (~27.8 MiB/ch-s)
# and the stacked-reference control (41.301 MiB/ch-s).
#
# Historical context from the PR #367 review
# (https://github.com/turian/torch2fmodel/pull/367#issuecomment-7789710563):
# 22.06 MiB/ch-s at 68fbb83, 31.41 MiB/ch-s at 2dc7b1b, and 42.56 MiB/ch-s at
# ea1238f used a plain-dict counting rule (counting storages freed before return),
# an 8 s / 32-channel-second fixture with 0.01 noise, and commits before PR #350.
MAX_SAVED_MIB_PER_CHANNEL_SECOND = 25.0


def _stereo_fixture():
    """Build a deterministic multi-chunk stereo fixture with interior scores."""
    g = torch.Generator().manual_seed(328)
    samples = SECONDS * RATE
    raw_target = 0.1 * torch.randn((BATCH_SIZE, CHANNELS, samples), generator=g, dtype=torch.float64)
    target = (raw_target * 32768).round().clamp(-32768, 32767) / 32768
    noise = 0.05 * torch.randn(target.shape, generator=g, dtype=torch.float64)
    preds = (target + noise).clamp(-1, 1)
    return preds, target


def _measure_saved_storage(fn, *, exclude_tensors=()):
    """Return (saved_bytes, output) for tensors retained for backward by fn().

    We deduplicate live saved tensors by untyped_storage().data_ptr() so views of
    the same storage are counted once, and exclude caller input storages.
    """
    exclude_ptrs = {t.detach().untyped_storage().data_ptr() for t in exclude_tensors}
    live = weakref.WeakValueDictionary()

    def pack(tensor):
        saved = tensor.detach()
        live[id(saved)] = saved
        return saved

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = fn()

    stores = {}
    for tensor in live.values():
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in exclude_ptrs and storage.nbytes() > 0:
            stores[ptr] = storage.nbytes()
    return sum(stores.values()), out


def _stacked_reference_precursors(reference, test, *, sample_rate=48000, chunk_frames=16):
    """Pre-PR #341 stacked-reference path (ea1238f) used as a fail-closed negative control.

    Stacking reference and test into [2, B, C, T] before the ear model retains
    both streams in autograd, nearly doubling saved-for-backward storage while
    producing the same scores.
    """
    plans = tuple(mcgill_read_plan(clip) for clip in reference.cpu())
    stop = max((p.retained.stop for p in plans if p.retained), default=0)
    device = test.device
    frame = torch.arange(stop, device=device)
    starts = torch.tensor([p.retained.start for p in plans], dtype=torch.long, device=device)
    stops = torch.tensor([p.retained.stop for p in plans], dtype=torch.long, device=device)
    retained = (starts[:, None] <= frame) & (frame < stops[:, None])
    eligible = retained & (frame >= MODULATION_DELAY_FRAMES)

    needed = (stop - 1) * 1024 + 2048
    signals = torch.stack((reference, test)).to(torch.float64)
    if needed > signals.size(-1):
        signals = torch.nn.functional.pad(signals, (0, needed - signals.size(-1)))
    elif needed < signals.size(-1):
        signals = signals[..., :needed]
    windows = signals.unfold(-1, 2048, 1024).transpose(2, 3)

    constants = batch._excitation_constants(device)
    window = batch._calibrated_window(device)
    temporal_retention = batch.mcgill_retention(constants.center, 0.030)
    modulation_retention = batch.mcgill_retention(constants.center, 0.050)
    noise_weight = 100 * constants.internal_noise.pow(0.3)
    filtered = signals.new_zeros((2, reference.size(0), reference.size(1), 109))
    state = ModulationState(filtered, filtered, filtered)

    mod_chunks, weight_chunks, prob_chunks, step_chunks = [], [], [], []
    for start in range(0, stop, chunk_frames):
        end = min(start + chunk_frames, stop)
        samples = windows[:, :, start:end]
        es = batch._excitation(batch._frame_power(samples, window), constants).unsmeared
        patterns, chunk_mod, chunk_weight = [], [], []
        for instant in es.unbind(2):
            temp = batch._temporal_spread(instant, filtered, temporal_retention)
            filtered = temp.filtered
            patterns.append(temp.pattern)
            mod = modulation._modulation(instant, state, modulation_retention, noise_weight)
            state = mod.state
            chunk_mod.append(mod.modulation)
            chunk_weight.append(mod.weight)
        ref_pat, tst_pat = torch.stack(patterns, dim=2).unbind(0)
        det = batch._detection(ref_pat, tst_pat)
        mod_chunks.append(torch.stack(chunk_mod, -1))
        weight_chunks.append(torch.stack(chunk_weight, -1))
        prob_chunks.append(det.pc)
        step_chunks.append(det.qc)

    return batch._BatchPrecursors(
        plans,
        retained,
        eligible,
        torch.cat(mod_chunks, -1),
        torch.cat(weight_chunks, -1),
        torch.cat(prob_chunks, -1),
        torch.cat(step_chunks, -1),
    )


class SavedBackwardStorageBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preds, cls.target = _stereo_fixture()

    def test_saved_backward_storage_within_budget_and_negative_control(self):
        ref_pcm = (self.target * 32768).round().clamp_max(32767).short()
        plans = [mcgill_read_plan(r) for r in ref_pcm]
        retained_frames = [len(p.retained) for p in plans]
        # The stacked-reference control runs every lane from frame 0 to one
        # shared stop, so it measures a fair second stream only if every lane
        # retains that same span.
        spans = [(p.retained.start, p.retained.stop) for p in plans]
        self.assertEqual(spans, [(0, spans[0][1])] * len(spans), "Lanes must retain equal spans from frame 0")
        self.assertTrue(
            all(n > 4 * CHUNK_FRAMES for n in retained_frames),
            f"Fixture must exercise multiple chunk_frames={CHUNK_FRAMES} chunks; got {retained_frames}",
        )

        # Live training path: must stay strictly within the per-channel-second ceiling
        # while still building a differentiable graph with finite nonzero gradients.
        x_live = self.preds.clone().requires_grad_()
        live_bytes, live_scores = _measure_saved_storage(
            lambda: twof.two_f_model(x_live, self.target, channel_dim=-2, chunk_frames=CHUNK_FRAMES),
            exclude_tensors=(x_live, self.target),
        )
        live_mib_per_ch_s = live_bytes / MIB / CHANNEL_SECONDS
        live_scores_detached = live_scores.detach().clone()

        grad, = torch.autograd.grad(live_scores.sum(), x_live)
        grad_finite = bool(torch.isfinite(grad).all())
        grad_max = grad.abs().max().item()
        del live_scores, grad

        # Fail-closed negative control: retaining the reference stream in autograd
        # (pre-PR #341 ea1238f) preserves scores yet exceeds the upper bound.
        x_control = self.preds.clone().requires_grad_()
        with patch.object(batch, "_batch_precursors", _stacked_reference_precursors):
            control_bytes, control_scores = _measure_saved_storage(
                lambda: twof.two_f_model(x_control, self.target, channel_dim=-2, chunk_frames=CHUNK_FRAMES),
                exclude_tensors=(x_control, self.target),
            )
        control_mib_per_ch_s = control_bytes / MIB / CHANNEL_SECONDS
        control_scores_detached = control_scores.detach().clone()
        del control_scores

        max_score_diff = (control_scores_detached - live_scores_detached).abs().max().item()
        ratio = control_bytes / live_bytes if live_bytes else float("inf")
        print(
            "MEMORY_BUDGET "
            + json.dumps(
                {
                    "torch": torch.__version__,
                    "channel_seconds": CHANNEL_SECONDS,
                    "chunk_frames": CHUNK_FRAMES,
                    "retained_frames": retained_frames,
                    "live_bytes": live_bytes,
                    "live_mib_per_ch_s": round(live_mib_per_ch_s, 4),
                    "control_bytes": control_bytes,
                    "control_mib_per_ch_s": round(control_mib_per_ch_s, 4),
                    "control_to_live_ratio": round(ratio, 4),
                    "budget_mib_per_ch_s": MAX_SAVED_MIB_PER_CHANNEL_SECOND,
                    "scores": [round(float(v), 6) for v in live_scores_detached.tolist()],
                    "max_score_diff": max_score_diff,
                },
                sort_keys=True,
            ),
            flush=True,
        )

        self.assertTrue(torch.isfinite(live_scores_detached).all())
        self.assertTrue(((live_scores_detached > 0) & (live_scores_detached < 100)).all(), live_scores_detached)
        self.assertTrue(grad_finite)
        self.assertGreater(grad_max, 0.0)
        self.assertGreater(live_bytes, 0)
        self.assertLessEqual(
            live_mib_per_ch_s,
            MAX_SAVED_MIB_PER_CHANNEL_SECOND,
            f"Saved-for-backward storage ({live_mib_per_ch_s:.2f} MiB/ch-s) exceeded "
            f"{MAX_SAVED_MIB_PER_CHANNEL_SECOND:.2f} MiB/ch-s budget",
        )
        torch.testing.assert_close(control_scores_detached, live_scores_detached, rtol=0, atol=4e-8)
        self.assertGreater(
            control_mib_per_ch_s,
            MAX_SAVED_MIB_PER_CHANNEL_SECOND,
            f"Stacked-reference negative control ({control_mib_per_ch_s:.2f} MiB/ch-s) "
            f"did not exceed {MAX_SAVED_MIB_PER_CHANNEL_SECOND:.2f} MiB/ch-s budget",
        )
        # The ceiling alone sits only about 1.2x above the live baseline, so a
        # control could cross it without keeping the reference stream. 1.5x
        # (31.3 MiB/ch-s at the baseline above, against 1.978x measured) requires
        # a substantial second stream.
        self.assertGreater(
            control_mib_per_ch_s,
            1.5 * live_mib_per_ch_s,
            f"Expected stacked-reference negative control ({control_mib_per_ch_s:.2f} MiB/ch-s) "
            f"to substantially exceed live storage ({live_mib_per_ch_s:.2f} MiB/ch-s)",
        )

    def test_no_grad_saves_zero_bytes(self):
        x = self.preds.clone().requires_grad_()
        with torch.no_grad():
            no_grad_bytes, scores_no_grad = _measure_saved_storage(
                lambda: twof.two_f_model(x, self.target, channel_dim=-2, chunk_frames=CHUNK_FRAMES),
                exclude_tensors=(x, self.target),
            )
        self.assertEqual(no_grad_bytes, 0)
        self.assertFalse(scores_no_grad.requires_grad)

        x_detached = self.preds.clone().requires_grad_(False)
        detached_bytes, scores_detached = _measure_saved_storage(
            lambda: twof.two_f_model(x_detached, self.target, channel_dim=-2, chunk_frames=CHUNK_FRAMES),
            exclude_tensors=(x_detached, self.target),
        )
        self.assertEqual(detached_bytes, 0)
        self.assertFalse(scores_detached.requires_grad)
        self.assertTrue(torch.equal(scores_no_grad, scores_detached))

    def test_threads_leave_saved_storage_and_bits_unchanged(self):
        """One mono clip saves the same bytes and returns the same bits at 1, 8 and 64 threads."""
        target = self.target[:1, :1, :RATE]

        def measure(threads):
            torch.set_num_threads(threads)
            x = self.preds[:1, :1, :RATE].clone().requires_grad_()
            saved, score = _measure_saved_storage(
                lambda: twof.two_f_model(x, target, channel_dim=-2), exclude_tensors=(x, target))
            grad, = torch.autograd.grad(score.sum(), x)
            return saved, score.detach(), grad

        previous = torch.get_num_threads()
        try:
            saved_1, score_1, grad_1 = measure(1)
            for threads in (8, 64):
                with self.subTest(threads=threads):
                    saved, score, grad = measure(threads)
                    self.assertLess(saved, 1.01 * saved_1)
                    self.assertTrue(same_bits(score, score_1))
                    self.assertTrue(same_bits(grad, grad_1))
                    # Negative control: padding every tile to the thread count must fail.
                    with patch.object(excitation, "_aligned_band_groups", return_value=None):
                        self.assertGreater(measure(threads)[0], 1.05 * saved_1)
        finally:
            torch.set_num_threads(previous)


if __name__ == "__main__":
    unittest.main()

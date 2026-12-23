"""Experimental evaluation of the same aligned audio under two fixed schedules.

Use full_clip_details for a whole dataset or compare_profiles for an audit.
Neither call estimates audibility on isolated bands. The April 2020 mapping
is held fixed to measure the effect of changing the frame schedule.
"""
from typing import NamedTuple

import torch

from .batch import _score_details_batch
from .functional import TwoFModelDetails, _AnalysisCoverage, _prepare_normalized, two_f_model_details
from .reducers import _cuda_device_guard
from .score import _compiler_disable


class FullClipDetails(NamedTuple):
    """Experimental full-clip scores. Retention here is independent of activity."""

    raw: torch.Tensor
    clipped: torch.Tensor
    avg_mod_diff_1b: torch.Tensor
    adb_b: torch.Tensor
    retained_frames: torch.Tensor
    profile: str


class ProfileComparison(NamedTuple):
    """Per-pair observations in input order. We never pool profiles or items."""

    historical: TwoFModelDetails
    coverage: _AnalysisCoverage
    full_clip: FullClipDetails
    residual_mse: torch.Tensor
    historical_profile: str = "mcgill_v1r0_audiolabs2020"


@_compiler_disable
@torch.no_grad()
def full_clip_details(
    *,
    reference: torch.Tensor,
    degraded: torch.Tensor,
    fs: int = 48_000,
    channel_dim: int | None = None,
    chunk_frames: int = 16,
) -> FullClipDetails:
    """Score the full aligned clip, including silence, without activity trimming.

    We implement the boundary choice described by Torcoli et al.
    (WASPAA 2021, §2.1), with the April 2020 AudioLabs mapping held fixed.
    That mapping was not fitted to this schedule, so the score is uncalibrated.
    Inputs follow two_f_model_details and must span at least 1024 samples.
    The profile retains floor(samples / 1024) frames from frame zero even on
    silence. This count says nothing about audibility or feature sensitivity.
    Use one profile for the whole dataset. Historical scores can differ.
    """
    ref, est, shape, device = _prepare_normalized(
        degraded, reference, fs=fs, channel_dim=channel_dim, chunk_frames=chunk_frames,
        preds_name="degraded", target_name="reference",
    )
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        scores, feats, rows = _score_details_batch(
            ref, est, sample_rate=fs, chunk_frames=chunk_frames, full_clip=True,
        )
        return FullClipDetails(
            raw=scores.raw.reshape(shape),
            clipped=scores.clipped.reshape(shape),
            avg_mod_diff_1b=feats.avg_mod_diff_1b.reshape(shape),
            adb_b=feats.adb_b.reshape(shape),
            retained_frames=rows.retained_mask.sum(-1).reshape(shape),
            profile="full_clip_audiolabs2020",
        )


@_compiler_disable
@torch.no_grad()
def compare_profiles(
    *,
    reference: torch.Tensor,
    degraded: torch.Tensor,
    fs: int = 48_000,
    channel_dim: int | None = None,
    chunk_frames: int = 16,
) -> ProfileComparison:
    """Evaluate both schedules and the aligned residual, without a combined score.

    The residual is the mean squared difference of the original normalized
    samples over time and any joint channels, before rounding or clipping.
    A nonzero residual does not establish audibility. An empty historical
    result cannot support an all-pairs average, even if its score is 100.
    """
    inputs = dict(reference=reference, degraded=degraded, fs=fs,
                  channel_dim=channel_dim, chunk_frames=chunk_frames)
    full = full_clip_details(**inputs)
    historical, coverage = two_f_model_details(**inputs, return_coverage=True)
    dims = (-1,) if channel_dim is None else (channel_dim, -1)
    residual_mse = (degraded.double() - reference.double()).square().mean(dim=dims)
    return ProfileComparison(historical, coverage, full, residual_mse)

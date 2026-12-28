"""Options outside the compatibility policy. Any release can change or remove them."""

import torch

from .functional import TwoFModelDetails, _details
from .reducers import _outside_functionalize
from .score import _compiler_disable

__all__ = ["two_f_model_details_straight_through"]


@_compiler_disable
@_outside_functionalize
def two_f_model_details_straight_through(
    *,
    reference: torch.Tensor,
    degraded: torch.Tensor,
    fs: int = 48_000,
    channel_dim: int | None = None,
    chunk_frames: int = 16,
) -> TwoFModelDetails:
    """Return the ``two_f_model_details`` scores with a surrogate gradient.

    The scores and features are the released ones. Only the backward pass
    differs. 2f truncates each level difference to a whole dB, which has zero
    derivative. Here the difference passes through as if it were not truncated.
    The result is the derivative of the score with every truncation error held
    fixed, for first and second derivatives. It is **not** the derivative of the
    score, so finite differences disagree with it. The other scoring functions
    still return the derivative of the score. Samples above 32767/32768 get zero
    gradient from both kinds of function. Differentiate ``raw``, because ``clipped`` is flat
    outside ``[0, 100]``. Where a band differs by less than 1 dB, the truncated
    level is zero and nothing passes through.

    **Evidence.** We found no useful advantage over the released gradient. We ran
    Adam on 400 held-out FSD50K recordings, half of the damage from MP3, AAC and
    Opus. Ranges are 98.75% intervals.

    - It raised waveform SNR by 0.16 dB more than the released gradient (0.11 to
      0.19). On codecs alone it did worse by 0.06 dB (0.004 to 0.14).
    - It reduced band error by 0.37 dB more (0.21 to 0.52). On codecs the
      difference was inconclusive.
    - Adding it to a multi-resolution STFT loss was not shown to help.
    - In 17% of its runs the 2f score rose while SNR fell, against 9% with the
      released gradient.
    - We ran no listening test and did not train a model.

    Methods and limits:
    https://github.com/turian/torchzimtohrli/blob/main/experiments/real-audio/fsd50k.md

    Arguments, ``torch.func`` and ``torch.compile`` support match
    ``two_f_model_details``.
    """
    return _details(
        reference, degraded, fs=fs, channel_dim=channel_dim, chunk_frames=chunk_frames, straight_through=True,
    )

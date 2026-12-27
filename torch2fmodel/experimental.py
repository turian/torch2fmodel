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
    """Return the ``two_f_model_details`` scores with a surrogate gradient for training.

    The scores and features are the released ones. Only the backward pass
    differs. 2f truncates each level difference to a whole dB, which has zero
    derivative. Here the difference passes through as if it were not truncated.
    The result is the derivative of the score with every truncation error held
    fixed, for first and second derivatives. It is **not** the derivative of the
    score, so finite differences disagree with it. The other scoring functions
    still return the derivative of the score. Samples above 32767/32768 get zero
    gradient from both kinds of function. The experiment below ran before that rule and gave them the slope at 32767/32768, so its
    gradient differs from this one wherever the input has such samples.
    Differentiate ``raw``, because ``clipped`` is flat
    outside ``[0, 100]``. Where a band differs by less than 1 dB, the truncated
    level is zero and nothing passes through.

    **Evidence.** We ran Adam on excerpts of 15 held-out ODAQ originals from 13
    families, with ODAQ damage (coding artifacts and dialogue separation) and
    three synthetic kinds. Ranges are 95% intervals.

    - It raised waveform SNR by 0.40 dB more than the released gradient (0.20 to
      0.57) and reduced band error by 1.03 dB more (0.88 to 1.21).
    - The SNR advantage showed only on synthetic damage. On ODAQ damage alone,
      the difference was inconclusive (-0.90 to 0.34 dB).
    - Larger steps may explain some or all of the advantage. We tuned the two
      gradients separately. This one chose 3e-4, the largest rate we tried, and
      the released one 1e-4.
    - Averaged over all damage, it did not improve on a plain multi-resolution
      STFT loss, alone or combined with it.
    - In 16% of runs the 2f score rose while SNR fell.
    - We ran no listening test and did not train a model.

    Methods and limits:
    https://github.com/turian/torchzimtohrli/blob/main/experiments/real-audio/README.md

    Arguments, ``torch.func`` and ``torch.compile`` support match
    ``two_f_model_details``.
    """
    return _details(
        reference, degraded, fs=fs, channel_dim=channel_dim, chunk_frames=chunk_frames, straight_through=True,
    )

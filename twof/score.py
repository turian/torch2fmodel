"""April 2020 AudioLabs calibration for McGill PEAQ Basic features."""

from typing import NamedTuple

import torch


class FeatureScore(NamedTuple):
    raw: torch.Tensor
    clipped: torch.Tensor


def score_from_features(avg_mod_diff_1b: torch.Tensor, adb_b: torch.Tensor) -> FeatureScore:
    """Score paired AvgModDiff1B and ADBB values, in that order.

    Inputs are CPU float64 tensors of the same shape, including scalars.
    Both outputs preserve that shape. Only the final score is clipped to [0, 100].
    """
    for name, feature in (("AvgModDiff1B", avg_mod_diff_1b), ("ADBB", adb_b)):
        if not isinstance(feature, torch.Tensor) or feature.dtype != torch.float64:
            raise TypeError(f"{name} must be a float64 tensor")
        if feature.device.type != "cpu":
            raise ValueError(f"{name} must be on CPU")
    if avg_mod_diff_1b.shape != adb_b.shape:
        raise ValueError("AvgModDiff1B and ADBB must have the same shape")

    modulation = -0.0282 * avg_mod_diff_1b - 0.8628
    raw = 56.1345 / (1.0 + modulation.square()) - 27.1451 * adb_b + 86.3515
    return FeatureScore(raw, raw.clamp(0.0, 100.0))

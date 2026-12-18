"""April 2020 AudioLabs calibration for McGill PEAQ Basic features."""

from typing import NamedTuple
import warnings

import torch

from .reducers import _cuda_device_guard


_COMPILE_DISABLE_REASON = (
    "torch2fmodel executes eagerly to preserve its exact float64 reference profile "
    "and data-dependent frame selection"
)


def _compiler_disable(fn):
    """Apply torch.compiler.disable without leaking import-time warnings.filters changes."""
    with warnings.catch_warnings():
        return torch.compiler.disable(fn, reason=_COMPILE_DISABLE_REASON)


class FeatureScore(NamedTuple):
    raw: torch.Tensor
    clipped: torch.Tensor


def score_from_features(avg_mod_diff_1b: torch.Tensor, adb_b: torch.Tensor) -> FeatureScore:
    """Score paired AvgModDiff1B and ADBB values, in that order.

    Inputs are finite CPU or CUDA float64 tensors of the same shape, including scalars
    and empty batches. ADBB may be negative.
    Both outputs preserve that shape. Only the final score is clipped to [0, 100].

    Raises TypeError if either feature is not a float64 tensor. Raises
    ValueError if either feature is not on CPU or CUDA, contains non-finite
    values, differs in device or shape, or overflows the intermediate
    modulation denominator or raw score in float64.
    """
    for name, feature in (("AvgModDiff1B", avg_mod_diff_1b), ("ADBB", adb_b)):
        if (not isinstance(feature, torch.Tensor) or feature.layout != torch.strided
                or feature.is_nested or feature.dtype != torch.float64):
            raise TypeError(f"{name} must be a dense float64 tensor")
        if feature.device.type not in ("cpu", "cuda"):
            raise ValueError(f"{name} must be on CPU or CUDA")
    if avg_mod_diff_1b.device != adb_b.device:
        raise ValueError("AvgModDiff1B and ADBB must share a device")
    if avg_mod_diff_1b.shape != adb_b.shape:
        raise ValueError("AvgModDiff1B and ADBB must have the same shape")

    device = avg_mod_diff_1b.device
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        for name, feature in (("AvgModDiff1B", avg_mod_diff_1b), ("ADBB", adb_b)):
            if not torch.isfinite(feature).all():
                raise ValueError(f"{name} must be finite")

        modulation = -0.0282 * avg_mod_diff_1b - 0.8628
        denominator = 1.0 + modulation.square()
        raw = 56.1345 / denominator - 27.1451 * adb_b + 86.3515
        if not (torch.isfinite(denominator).all() and torch.isfinite(raw).all()):
            raise ValueError("Feature values overflow the raw 2f score")
        return FeatureScore(raw, raw.clamp(0.0, 100.0))

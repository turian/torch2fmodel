"""April 2020 AudioLabs calibration for McGill PEAQ Basic features."""

from typing import NamedTuple

import torch

from ._compile import _compiler_disable
from .reducers import _check_supported_device, _cuda_device_guard


class FeatureScore(NamedTuple):
    raw: torch.Tensor
    clipped: torch.Tensor


@_compiler_disable
def score_from_features(avg_mod_diff_1b: torch.Tensor, adb_b: torch.Tensor) -> FeatureScore:
    """Score paired AvgModDiff1B and ADBB values, in that order.

    Inputs are finite CPU or CUDA float64 tensors of the same shape, including scalars
    and empty batches. ADBB may be negative.
    Both outputs preserve that shape. Only the final score is clipped to [0, 100].
    Under torch.compile, scoring executes eagerly across a clean graph break.

    Raises TypeError if either feature is not a float64 tensor. Raises
    ValueError if either feature is not on CPU or CUDA, contains non-finite
    values, differs in device or shape, or overflows the intermediate
    modulation denominator or raw score in float64.
    """
    for name, feature in (("AvgModDiff1B", avg_mod_diff_1b), ("ADBB", adb_b)):
        if (not isinstance(feature, torch.Tensor) or feature.layout != torch.strided
                or feature.is_nested):
            raise TypeError(f"{name} must be a dense float64 tensor")
        _check_supported_device(feature.device)
        if feature.dtype != torch.float64:
            raise TypeError(f"{name} must be a dense float64 tensor")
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
        # Autograd differentiates the quotient through products of 1 / denominator,
        # which underflow while the derivative is still representable. Huge entries
        # differentiate 56.1345 / modulation**2 through 1 / modulation instead. The
        # added term is zero in the forward pass.
        huge = modulation.abs() > 2.0 ** 64
        reciprocal = torch.where(huge, modulation, 1.0).reciprocal()
        tail = 56.1345 * reciprocal * reciprocal
        term = 56.1345 / torch.where(huge, denominator.detach(), denominator)
        raw = term + (tail - tail.detach()) - 27.1451 * adb_b + 86.3515
        if not (torch.isfinite(denominator).all() and torch.isfinite(raw).all()):
            raise ValueError("Feature values overflow the raw 2f score")
        return FeatureScore(raw, raw.clamp(0.0, 100.0))

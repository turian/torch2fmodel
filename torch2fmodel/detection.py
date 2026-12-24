"""McGill Basic probability of detection from time-spread excitation (Ehs)."""
from typing import NamedTuple

import torch

from .excitation import _cpu_pow
from .reducers import _SafeLog10Mean


class PooledDetection(NamedTuple):
    pc: torch.Tensor
    qc: torch.Tensor


class Detection(NamedTuple):
    signed_db: torch.Tensor
    level: torch.Tensor
    sensitivity: torch.Tensor
    trunc_db: torch.Tensor
    probability: torch.Tensor
    steps: torch.Tensor
    pc: torch.Tensor
    qc: torch.Tensor


def _check_band_pair(a, b):
    for x in (a, b):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
            raise TypeError("Detection requires float64 tensors")
        if x.device.type != "cpu":
            raise ValueError("Detection requires CPU tensors")
    if a.shape != b.shape or a.ndim < 2 or a.shape[-2:] not in ((1, 109), (2, 109)):
        raise ValueError("Expected matching tensors ending in [1 or 2 channels, 109 bands]")


def pool_detection(probability: torch.Tensor, steps: torch.Tensor) -> PooledDetection:
    """Collapse the channel axis independently for p and q, then scan bands in order."""
    _check_band_pair(probability, steps)
    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Band probabilities must be in [0, 1]")
    if not (torch.isfinite(steps) & (steps >= 0)).all():
        raise ValueError("Band steps must be finite and nonnegative")
    pooled = _pool_detection(probability, steps)
    if not torch.isfinite(pooled.qc).all():
        raise ValueError("Summed detection steps exceed the float64 range")
    return pooled


def _pool_detection(probability, steps):
    p = probability.amax(dim=-2)
    q = steps.amax(dim=-2)
    # McGill rounds the complement before the reducer's strict Pc > 0.5 test.
    pc = 1 - (1 - p).cumprod(dim=-1)[..., -1]
    qc = q.cumsum(dim=-1)[..., -1]
    return PooledDetection(pc, qc)


def mcgill_detection(reference: torch.Tensor, test: torch.Tensor) -> Detection:
    """Compute per-band detection and pooled Pc/Qc on matching positive Ehs inputs.

    The two final dimensions enumerate one or two physical channels and the
    109 Basic bands. Any leading dimensions enumerate independent frames.
    Band diagnostics retain the input shape. Pc and Qc have the leading shape.
    """
    _check_band_pair(reference, test)
    for x in (reference, test):
        if not (torch.isfinite(x) & (x > 0)).all():
            raise ValueError("Time-spread excitation must be finite and positive")

    # Below this bound the ordinary second derivatives can overflow to NaN. The scorer
    # supplies at least about 1, so it never takes the scaled path.
    tiny = bool(torch.minimum(reference, test).lt(2.0**-500).any())
    return _detection(reference, test, pool_detection, tiny=tiny)


def _detection(reference, test, pool=_pool_detection, *, straight_through=False, tiny=False):
    if tiny:
        # Same values, but the derivatives with respect to the scaled levels stay finite.
        unit = 2.0**-60
        ref_unit, test_unit = (10 * unit * _SafeLog10Mean.apply(x, x.detach()) for x in (reference, test))
        signed_unit = ref_unit - test_unit
        ref_db, test_db, signed_db = (x / unit for x in (ref_unit, test_unit, signed_unit))
    else:
        ref_db = 10 * torch.log10(reference)
        test_db = 10 * torch.log10(test)
        signed_db = ref_db - test_db
    ref_louder = signed_db > 0
    level = torch.where(ref_louder, 0.3 * ref_db + 0.7 * test_db, test_db)
    # Give the inactive power expression a positive operand for autograd.
    positive = level > 0
    x = torch.where(positive, level, 1.0)
    polynomial = 0.0550197 + x * (-0.00102438 + x * (5.05622e-6 + x * 9.01033e-11))
    sensitivity = torch.where(positive, 5.95072 * _cpu_pow(6.39468 / x, 1.71332)
                              + (-0.198719) + x * polynomial, 1e30)
    exponent = torch.where(ref_louder, 4, 6)
    ratio = signed_unit / (sensitivity * unit) if tiny else signed_db / sensitivity
    # The exponents are even, so the sign does not matter to the value. PyTorch's reverse over
    # forward mode takes the logarithm of the base, which must therefore be positive.
    different = signed_db != 0
    exponent_arg = torch.where(different, _cpu_pow(torch.where(different, ratio.abs(), 1.0), exponent), 0.0)
    if tiny:
        # 0.5**x is 0 here, and so are its derivatives. Do not multiply that 0 by an overflow.
        exponent_arg = torch.where(exponent_arg > 1100, exponent_arg.detach(), exponent_arg)
    raw_prob = 1 - _cpu_pow(0.5, exponent_arg)
    # Non-RNE libm/FMA rounding can push 0.5**x a few ULPs above 1.0 for tiny
    # x >= 0 (e.g. raw_prob == -2^-52). Guard strictly on small negative roundoff
    # in [-4*eps, 0) (never clamping raw_prob == 0.0 or masking grossly wrong
    # negative values) so RNE forward, 1st-order VJP, and 2nd-order HVP remain
    # bit-identical while preventing negative roundoff from reaching pool_detection.
    min_roundoff = -4.0 * torch.finfo(raw_prob.dtype).eps
    negative_roundoff = (
        (raw_prob < 0)
        & (raw_prob >= min_roundoff)
        & (exponent_arg >= 0)
        & torch.isfinite(exponent_arg)
    )
    probability = torch.where(negative_roundoff, raw_prob.new_zeros(()), raw_prob)
    trunc_db = torch.trunc(signed_db)
    if straight_through:
        # Same magnitude, but backward sees the identity instead of zero.
        trunc_db = signed_db + (trunc_db - signed_db).detach()
    steps = trunc_db.abs() / sensitivity
    pooled = pool(probability, steps)
    return Detection(signed_db, level, sensitivity, trunc_db, probability, steps,
                     pooled.pc, pooled.qc)

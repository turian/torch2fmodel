"""McGill Basic probability of detection from time-spread excitation (Ehs)."""
from typing import NamedTuple

import torch

from .excitation import _cpu_pow
from .temporal import _TIED, _tied_maximum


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


def _product_with_zero(factors):
    """Multiply along the last axis in pairs, without a division in any derivative."""
    while factors.size(-1) > 1:
        if factors.size(-1) % 2:
            factors = torch.cat((factors, torch.ones_like(factors[..., :1])), -1)
        factors = factors[..., 0::2] * factors[..., 1::2]
    return factors[..., 0]


def _pool_detection(probability, steps):
    if probability.size(-2) == 1:
        p, q = probability[..., 0, :], steps[..., 0, :]
    else:
        # A probability is 1 minus a power, so its rounding error is a fraction of 1.
        p = _tied_maximum(*probability.unbind(-2), torch.ones_like(probability[..., 0, :]))
        q = _tied_maximum(*steps.unbind(-2))
    # McGill rounds the complement before the reducer's strict Pc > 0.5 test.
    factors = 1 - p
    # PyTorch's forward rule for cumprod divides by each factor, so a probability of exactly 1
    # makes reverse over forward mode NaN. Such a row's product is exactly 0 either way.
    zero = (factors == 0).any(-1)
    ordered = torch.where(zero[..., None], 1.0, factors).cumprod(dim=-1)[..., -1]
    pc = 1 - torch.where(zero, _product_with_zero(factors), ordered)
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

    return _detection(reference, test, pool_detection)


def _detection(reference, test, pool=_pool_detection, *, straight_through=False):
    ref_db = 10 * torch.log10(reference)
    test_db = 10 * torch.log10(test)
    signed_db = ref_db - test_db
    # Rounding decides the sign of a smaller difference, so devices can disagree about it. Such
    # a band has zero probability and zero steps either way, so this changes no feature.
    signed_db = torch.where(signed_db.abs() > 10 * _TIED, signed_db, 0.0)
    ref_louder = signed_db > 0
    level = torch.where(ref_louder, 0.3 * ref_db + 0.7 * test_db, test_db)
    # Give the inactive power expression a positive operand for autograd.
    positive = level > 0
    x = torch.where(positive, level, 1.0)
    polynomial = 0.0550197 + x * (-0.00102438 + x * (5.05622e-6 + x * 9.01033e-11))
    sensitivity = torch.where(positive, 5.95072 * _cpu_pow(6.39468 / x, 1.71332)
                              + (-0.198719) + x * polynomial, 1e30)
    exponent = torch.where(ref_louder, 4, 6)
    ratio = signed_db / sensitivity
    # The exponents are even, so the sign does not matter to the value. PyTorch's reverse over
    # forward mode takes the logarithm of the base, which must therefore be positive.
    different = signed_db != 0
    exponent_arg = torch.where(different, _cpu_pow(torch.where(different, ratio.abs(), 1.0), exponent), 0.0)
    # 0.5**x is 0 from 1100 on, and so are its derivatives. The limit also zeroes them, so that
    # a tiny excitation cannot give 0 times an overflow.
    exponent_arg = exponent_arg.clamp_max(1100)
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

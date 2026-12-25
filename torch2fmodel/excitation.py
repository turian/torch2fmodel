"""Critical-band processing for the 48 kHz McGill Basic FFT ear model."""
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.autograd import forward_ad
from torch.nn.functional import pad

from ._basic_bands import BANDS_HZ
from ._compile import _compiler_disable
from .reducers import _building_table, _exit_inference, _CudaTableCache, _is_functorch_wrapped, _normalize_device, _uncached_under_transforms


class Excitation(NamedTuple):
    weighted_power: torch.Tensor
    band_power: torch.Tensor
    pitch_pattern: torch.Tensor
    unsmeared: torch.Tensor


# PyTorch CPU pow (ATen v2.13.0 and v2.15.0) dispatches full SIMD steps via
# vectorized_loop (aten/src/ATen/native/cpu/Loops.h, stepping by 2 * Vec::size():
# 8 float64 lanes on AVX2, 16 on AVX-512) to SLEEF and each OpenMP worker's
# trailing remainder to scalar libm via basic_loop, which can differ by 1 ULP.
# invoke_parallel (aten/src/ATen/ParallelOpenMP.h) with GRAIN_SIZE = 32,768
# (aten/src/ATen/Parallel.h) assigns w = min(threads, divup(n, GRAIN_SIZE))
# workers of chunk = divup(n, w). Padding contiguous heads to a multiple of
# 16 * w preserves full OpenMP parallelism with zero intermediate scalar tails
# while evaluating the exact final n % 16 elements once so results match
# single-thread execution bit-for-bit in forward, backward, and double backward.
_ATEN_GRAIN_SIZE = 32768
_ATEN_VEC_STEP = 16
_NONCONTIG_ROW_BUDGET = 16384


def _aligned_parallel_len(length: int, threads: int) -> int:
    w_min = min(threads, (length + _ATEN_GRAIN_SIZE - 1) // _ATEN_GRAIN_SIZE)
    for w in range(w_min, threads + 1):
        lo = length if w <= 1 else max(length, (w - 1) * _ATEN_GRAIN_SIZE + 1)
        step = _ATEN_VEC_STEP * w
        padded = ((lo + step - 1) // step) * step
        if w == threads or padded <= w * _ATEN_GRAIN_SIZE:
            return padded
    raise AssertionError(f"Unreachable: length={length}, threads={threads}")


def _aligned_parallel_rows(rows: int, row_size: int, threads: int) -> int:
    w_min = min(threads, (rows * row_size + _ATEN_GRAIN_SIZE - 1) // _ATEN_GRAIN_SIZE)
    for w in range(w_min, threads + 1):
        min_elems = (w - 1) * _ATEN_GRAIN_SIZE + 1 if w > 1 else 1
        lo = max(rows, (min_elems + row_size - 1) // row_size)
        padded_rows = ((lo + w - 1) // w) * w
        if w == threads or padded_rows * row_size <= w * _ATEN_GRAIN_SIZE:
            return padded_rows
    raise AssertionError(f"Unreachable: rows={rows}, row_size={row_size}, threads={threads}")


def _aligned_band_groups(rows: int, bands: int, row_size: int, threads: int) -> list[int] | None:
    """Split bands into at most four groups that each need no padding rows, or return None."""
    groups: list[int] = []
    while bands and len(groups) < 4:
        for size in range(bands, 0, -1):
            if _aligned_parallel_rows(rows * size, row_size, threads) == rows * size:
                break
        else:
            return None
        groups.append(size)
        bands -= size
    return None if bands else groups


def _split_noncontig_pow(base, exponent) -> torch.Tensor:
    if isinstance(base, torch.Tensor):
        if isinstance(exponent, torch.Tensor):
            if base.numel() <= _NONCONTIG_ROW_BUDGET or base.ndim <= 1:
                return base.pow(exponent)
            row_numel = base.numel() // base.size(0)
            if row_numel <= _NONCONTIG_ROW_BUDGET:
                rows = max(1, _NONCONTIG_ROW_BUDGET // row_numel)
                return torch.cat(
                    [b.pow(e) for b, e in zip(base.split(rows, dim=0), exponent.split(rows, dim=0), strict=True)],
                    dim=0,
                )
            return torch.stack(
                [_split_noncontig_pow(b, e) for b, e in zip(base.unbind(0), exponent.unbind(0), strict=True)],
                dim=0,
            )
        if base.numel() <= _NONCONTIG_ROW_BUDGET or base.ndim <= 1:
            return base.pow(exponent)
        row_numel = base.numel() // base.size(0)
        if row_numel <= _NONCONTIG_ROW_BUDGET:
            rows = max(1, _NONCONTIG_ROW_BUDGET // row_numel)
            return torch.cat([chunk.pow(exponent) for chunk in base.split(rows, dim=0)], dim=0)
        return torch.stack([_split_noncontig_pow(sub, exponent) for sub in base.unbind(0)], dim=0)
    if exponent.numel() <= _NONCONTIG_ROW_BUDGET or exponent.ndim <= 1:
        return base ** exponent
    row_numel = exponent.numel() // exponent.size(0)
    if row_numel <= _NONCONTIG_ROW_BUDGET:
        rows = max(1, _NONCONTIG_ROW_BUDGET // row_numel)
        return torch.cat([base ** chunk for chunk in exponent.split(rows, dim=0)], dim=0)
    return torch.stack([_split_noncontig_pow(base, sub) for sub in exponent.unbind(0)], dim=0)


def _cpu_pow(base, exponent) -> torch.Tensor:
    if isinstance(base, torch.Tensor):
        if isinstance(exponent, torch.Tensor):
            if exponent.shape != base.shape:
                raise ValueError(f"Expected matching tensor shapes for _cpu_pow, got {base.shape} and {exponent.shape}")
            threads = torch.get_num_threads()
            if base.device.type != "cpu" or threads <= 1 or base.numel() <= _ATEN_GRAIN_SIZE:
                return base.pow(exponent)
            if not (base.is_contiguous() and exponent.is_contiguous()):
                return _split_noncontig_pow(base, exponent)
            n = base.numel()
            rem = n % _ATEN_VEC_STEP
            head_n = n - rem
            padded_n = _aligned_parallel_len(head_n, threads)
            if rem == 0 and padded_n == n:
                return base.pow(exponent)
            flat_b = base.reshape(-1)
            flat_e = exponent.reshape(-1)
            head_b = flat_b[:head_n]
            head_e = flat_e[:head_n]
            pad_len = padded_n - head_n
            if pad_len:
                head_b = pad(head_b, (0, pad_len), value=1.0)
                head_e = pad(head_e, (0, pad_len), value=1)
            head_out = head_b.pow(head_e)[:head_n]
            if rem == 0:
                return head_out.reshape(base.shape)
            tail_out = flat_b[head_n:].clone().pow(flat_e[head_n:].clone())
            return torch.cat((head_out, tail_out)).reshape(base.shape)

        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
            raise TypeError(f"Expected scalar or same-shape tensor exponent, got {type(exponent).__name__}")
        threads = torch.get_num_threads()
        if base.device.type != "cpu" or threads <= 1 or base.numel() <= _ATEN_GRAIN_SIZE:
            return base.pow(exponent)
        if not base.is_contiguous():
            return _split_noncontig_pow(base, exponent)
        n = base.numel()
        rem = n % _ATEN_VEC_STEP
        head_n = n - rem
        padded_n = _aligned_parallel_len(head_n, threads)
        if rem == 0 and padded_n == n:
            return base.pow(exponent)
        flat = base.reshape(-1)
        head = flat[:head_n]
        pad_len = padded_n - head_n
        if pad_len:
            head = pad(head, (0, pad_len), value=1.0)
        head_out = head.pow(exponent)[:head_n]
        if rem == 0:
            return head_out.reshape(base.shape)
        tail_out = flat[head_n:].clone().pow(exponent)
        return torch.cat((head_out, tail_out)).reshape(base.shape)

    if isinstance(base, bool) or not isinstance(base, (int, float)) or not isinstance(exponent, torch.Tensor):
        raise TypeError("Expected scalar base with tensor exponent")
    threads = torch.get_num_threads()
    if exponent.device.type != "cpu" or threads <= 1 or exponent.numel() <= _ATEN_GRAIN_SIZE:
        return base ** exponent
    if not exponent.is_contiguous():
        return _split_noncontig_pow(base, exponent)
    n = exponent.numel()
    rem = n % _ATEN_VEC_STEP
    head_n = n - rem
    padded_n = _aligned_parallel_len(head_n, threads)
    if rem == 0 and padded_n == n:
        return base ** exponent
    flat = exponent.reshape(-1)
    head = flat[:head_n]
    pad_len = padded_n - head_n
    if pad_len:
        head = pad(head, (0, pad_len), value=1.0)
    head_out = (base ** head)[:head_n]
    if rem == 0:
        return head_out.reshape(exponent.shape)
    tail_out = base ** flat[head_n:].clone()
    return torch.cat((head_out, tail_out)).reshape(exponent.shape)


def _cpu_row_pow(base: torch.Tensor, exponent: torch.Tensor, *, unsqueeze_last: bool = False) -> torch.Tensor:
    """Align leading rows of broadcast row-wise pow so OpenMP workers never split a band row."""
    threads = torch.get_num_threads()
    row_size = exponent.numel()
    if base.device.type != "cpu" or threads <= 1 or base.numel() == 0:
        return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)
    rows = base.numel() // base.size(-1)
    if rows * row_size <= _ATEN_GRAIN_SIZE:
        return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)
    padded_rows = _aligned_parallel_rows(rows, row_size, threads)
    if padded_rows == rows:
        return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)
    # Padding needs up to three rows per thread, and autograd keeps them for every
    # chunk. On small tiles, raise groups of source bands separately instead.
    if unsqueeze_last:
        groups = _aligned_band_groups(rows, base.size(-1), exponent.size(-1), threads)
        if groups:
            return torch.cat([b.unsqueeze(-1).pow(e) for b, e in
                              zip(base.split(groups, -1), exponent.split(groups), strict=True)], dim=-2)
    padded = pad(base.reshape(rows, base.size(-1)), (0, 0, 0, padded_rows - rows), value=1.0)
    out = (padded.unsqueeze(-1) if unsqueeze_last else padded).pow(exponent)[:rows]
    out_shape = (*base.shape, exponent.size(-1)) if unsqueeze_last else base.shape
    return out.reshape(out_shape)


class _SpreadLowerConstants(NamedTuple):
    remaining: torch.Tensor
    pos_mask: torch.Tensor
    pos_distance: torch.Tensor
    lower_sum: torch.Tensor
    lower_transfer: torch.Tensor


@_uncached_under_transforms
@lru_cache(maxsize=4)
def _spread_lower_cpu(n: int) -> _SpreadLowerConstants:
    with _exit_inference(), _building_table():
        bands = torch.arange(n, dtype=torch.int64, device="cpu")
        distance = bands.unsqueeze(0) - bands.unsqueeze(1)
        lower = 10 ** (-2.7 / 4)
        lower_sum = (1 - lower ** (1 + bands.to(torch.float64))) / (1 - lower)
        lower_transfer = lower ** (-distance).clamp_min(0).to(torch.float64)
        return _SpreadLowerConstants(
            n - bands,
            distance > 0,
            distance.clamp_min(0),
            lower_sum,
            lower_transfer,
        )


_spread_lower_cuda = _CudaTableCache(_spread_lower_cpu, maxsize=16)


def _spread_lower(n: int, device) -> _SpreadLowerConstants:
    target = _normalize_device(device)
    if target.type == "cpu":
        return _spread_lower_cpu(n)
    if target.type == "cuda":
        return _spread_lower_cuda(n, target)
    return _SpreadLowerConstants(*(t.to(device=target) for t in _spread_lower_cpu(n)))


@_uncached_under_transforms
@lru_cache(maxsize=1)
def _basic_upper_base_cpu() -> torch.Tensor:
    with _exit_inference(), _building_table():
        center = torch.tensor(BANDS_HZ, dtype=torch.float64, device="cpu")[:, 1]
        return 10 ** ((-2.4 - 23 / center) / 4)


_basic_upper_base_cuda = _CudaTableCache(_basic_upper_base_cpu, maxsize=16)


def _basic_upper_base(device) -> torch.Tensor:
    target = _normalize_device(device)
    if target.type == "cpu":
        return _basic_upper_base_cpu()
    if target.type == "cuda":
        return _basic_upper_base_cuda(target)
    return _basic_upper_base_cpu().to(device=target)


# Untracked single-thread CPU spreading works on 16 rows at a time, so large
# batches stay in cache, and raises only the powers that _spread keeps. Both
# preserve bits: 16 * 109 elements per row is a multiple of the SIMD step, so
# every element keeps its vector or scalar tail lane, and so does every entry of
# the 16-column transfer blocks (the last block holds the remaining 13 targets).
_SPREAD_TILE_ROWS = 16


def _use_spread_tiles(pitch, center) -> bool:
    return (
        pitch.device.type == "cpu"
        and pitch.dtype == center.dtype == torch.float64
        and pitch.ndim > 1
        # A permuted layout would move the scalar tail when reshaped into rows.
        and pitch.is_contiguous()
        and pitch.numel() >= _SPREAD_TILE_ROWS * center.numel()
        and torch.get_num_threads() == 1
        and not (torch.is_grad_enabled() and (pitch.requires_grad or center.requires_grad))
        and not any(
            _is_functorch_wrapped(t)
            or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
            for t in (pitch, center)
        )
    )


def _upper_transfer(upper, tables):
    """Equal torch.where(pos_mask, upper ** distance, lower_transfer) with fewer powers."""
    n = upper.size(-1)
    transfer = upper.new_empty((*upper.shape, n))
    last = n // _SPREAD_TILE_ROWS * _SPREAD_TILE_ROWS
    for start in range(0, n, _SPREAD_TILE_ROWS):
        stop = start + _SPREAD_TILE_ROWS if start < last else n
        cols = slice(start, stop)
        # Only sources below a target take a power; later rows are constants.
        rows = slice(None, min(stop, n))
        power = upper[..., rows].unsqueeze(-1).pow(tables.pos_distance[rows, cols])
        transfer[..., rows, cols] = torch.where(
            tables.pos_mask[rows, cols], power, tables.lower_transfer[rows, cols]
        )
        transfer[..., stop:, cols] = tables.lower_transfer[stop:, cols]
    return transfer


def _spread_tiled(pitch, tables, upper_base):
    """_spread for untracked float64 CPU input on one thread, with the same bits."""
    tiles = []
    for tile in pitch.reshape(-1, pitch.size(-1)).split(_SPREAD_TILE_ROWS):
        upper = upper_base * tile.pow(0.2 / 4)
        upper_sum = (1 - upper.pow(tables.remaining)) / (1 - upper)
        normalized = tile / (tables.lower_sum + upper_sum - 1)
        transfer = _upper_transfer(upper, tables)
        spread = (normalized.unsqueeze(-1) * transfer).pow(0.4).cumsum(dim=-2)[..., -1, :]
        tiles.append(spread.pow(1 / 0.4))
    return torch.cat(tiles).reshape(pitch.shape)


def _ascending_sum(x: torch.Tensor, dim: int) -> torch.Tensor:
    # One unused trailing slot keeps each row apart in memory, as in a cumsum
    # view. A contiguous result would move elements between pow's SIMD and
    # scalar tail kernels and change score bits.
    return pad(x.cumsum(dim).select(dim, -1), (0, 1))[..., :-1]


class _OrderedSum(torch.autograd.Function):
    """``x.cumsum(dim).select(dim, -1)`` in its own storage, with a sum's backward.

    The forward and tangent keep the ascending summation order. The native
    cumsum view keeps every partial sum alive for later ops that save it, and
    its backward runs a second cumsum over a mostly zero tensor. The adjoint of
    a sum is just its cotangent repeated along dim.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x: torch.Tensor, dim: int) -> torch.Tensor:
        return _ascending_sum(x, dim)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, dim = inputs
        ctx.shape, ctx.dim = x.shape, dim

    @staticmethod
    def jvp(ctx, dx, _):
        # As in reducers, keep the tangents of an enclosing forward-mode transform.
        with forward_ad._set_fwd_grad_enabled(True):
            return _ascending_sum(dx, ctx.dim)

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad_out):
        grad = grad_out.unsqueeze(ctx.dim)
        if not torch.is_grad_enabled():
            return grad.expand(ctx.shape), None
        # Higher derivatives need cumsum's own backward, so that they too add
        # in ascending order. A broadcast would differentiate into a plain sum.
        full = pad(grad, (0, 0) * (-ctx.dim - 1) + (ctx.shape[ctx.dim] - 1, 0))
        return full.flip(ctx.dim).cumsum(ctx.dim).flip(ctx.dim), None


def _spread(pitch, center, *, _upper_base=None):
    # Each matrix entry transfers a source band's power to a target band.
    # The target index is the last dimension, the source index the penultimate.
    n = center.numel()
    tables = _spread_lower(n, center.device)
    if _upper_base is None:
        if (
            center.device.type == "cuda"
            and not center.requires_grad
            and torch.autograd.forward_ad.unpack_dual(center).tangent is None
            and not _is_functorch_wrapped(center)
        ):
            if center is _excitation_constants(center.device).center:
                _upper_base = _basic_upper_base(center.device)
            else:
                with torch.amp.autocast(device_type="cpu", enabled=False):
                    _upper_base = (10 ** ((-2.4 - 23 / center.detach().cpu()) / 4)).to(device=center.device)
        else:
            _upper_base = 10 ** ((-2.4 - 23 / center) / 4)
    if _use_spread_tiles(pitch, center):
        return _spread_tiled(pitch, tables, _upper_base)
    upper = _upper_base * _cpu_pow(pitch, 0.2 / 4)

    lower_sum = tables.lower_sum if center.dtype == torch.float64 else tables.lower_sum.to(center.dtype)
    lower_transfer = (
        tables.lower_transfer if center.dtype == torch.float64 else tables.lower_transfer.to(center.dtype)
    )
    upper_sum = (1 - _cpu_row_pow(upper, tables.remaining)) / (1 - upper)
    normalized = pitch / (lower_sum + upper_sum - 1)
    transfer = torch.where(tables.pos_mask,
                           _cpu_row_pow(upper, tables.pos_distance, unsqueeze_last=True),
                           lower_transfer)
    # Sum source bands in ascending order so reduction does not vary with batch shape.
    spread = _OrderedSum.apply(_cpu_pow(normalized.unsqueeze(-1) * transfer, 0.4), -2)
    return _cpu_pow(spread, 1 / 0.4)


def _overlap_weights(hz, low, high):
    # Partial edge bins contribute by the fraction of their width in the band.
    bin_width = 48000 / 2048
    overlap = (torch.minimum(high[:, None], hz + bin_width / 2)
               - torch.maximum(low[:, None], hz - bin_width / 2)).clamp_min(0)
    return (overlap / bin_width).T


def _grouping_table(overlap):
    # Pack each band's contiguous nonzero bins in ascending frequency order.
    # Zero-weight trailing slots preserve exact left-to-right summation across
    # batch sizes, chunk sizes, row orders and BLAS implementations.
    by_band = overlap.T
    positive = by_band > 0
    counts = positive.sum(dim=-1)
    width = int(counts.max().item()) if counts.numel() else 0
    if width == 0:
        empty = by_band.new_empty((by_band.size(0), 0))
        return empty.to(torch.long), empty
    first = positive.to(torch.int64).argmax(dim=-1)
    offsets = torch.arange(width, dtype=torch.long, device=overlap.device)
    indices = (first[:, None] + offsets).clamp_max(overlap.size(0) - 1)
    weights = torch.where(offsets < counts[:, None], by_band.gather(-1, indices), 0.0)
    return indices, weights


def _group_power(weighted, hz, low, high):
    return _apply_grouping(weighted, *_grouping_table(_overlap_weights(hz, low, high)))


def _apply_grouping(weighted, indices, weights):
    if weights.size(-1) == 0:
        return weighted.new_full((*weighted.shape[:-1], weights.size(0)), 1e-12)
    gathered = weighted.gather(-1, indices.reshape(-1).expand(*weighted.shape[:-1], -1))
    terms = gathered.unflatten(-1, weights.shape) * weights
    return _OrderedSum.apply(terms, -1).clamp_min(1e-12)


def _internal_noise(center):
    return 10 ** (0.1456 * (center / 1000).pow(-0.8))


def mcgill_excitation(power: torch.Tensor) -> Excitation:
    """Process calibrated CPU float64 power, one nonnegative spectrum per row.

    Leading dimensions enumerate independent frames or channels. The final
    axis is the 1,025 one-sided bins of a 2,048-point transform at 48 kHz.
    The sum of the one-sided powers in each spectrum must be at most 2**35.
    This budget admits calibrated PCM16 frames and bounds the geometric
    spreading coefficient below one (see the excitation experiment README).
    """
    if not isinstance(power, torch.Tensor) or power.dtype != torch.float64:
        raise TypeError("Excitation requires float64 calibrated spectral power")
    if power.device.type != "cpu" or power.ndim == 0 or power.shape[-1] != 1025:
        raise ValueError("Expected CPU spectra ending in 1025 bins")
    if not torch.isfinite(power).all() or (power < 0).any():
        raise ValueError("Power must be finite and nonnegative")
    if (power.sum(dim=-1) > 2**35).any():
        raise ValueError("Total calibrated power per spectrum must be at most 2**35")

    return _excitation(power, _excitation_constants(power.device))


class _ExcitationConstants(NamedTuple):
    center: torch.Tensor
    gain: torch.Tensor
    band_bins: torch.Tensor
    band_weights: torch.Tensor
    internal_noise: torch.Tensor
    normalization: torch.Tensor


@_uncached_under_transforms
@lru_cache(maxsize=1)
def _excitation_constants_cpu() -> _ExcitationConstants:
    with _exit_inference(), _building_table():
        hz = torch.arange(1025, dtype=torch.float64, device="cpu") * (48000 / 2048)
        khz = hz / 1000
        gain_db = -2.184 * khz.pow(-0.8) + 6.5 * torch.exp(-0.6 * (khz - 3.3).square()) - 0.001 * khz.pow(3.6)
        low, center, high = hz.new_tensor(BANDS_HZ).unbind(dim=-1)
        band_bins, band_weights = _grouping_table(_overlap_weights(hz, low, high))
        return _ExcitationConstants(
            center,
            10 ** (gain_db / 10),
            band_bins,
            band_weights,
            _internal_noise(center),
            _spread(torch.ones_like(center), center, _upper_base=_basic_upper_base_cpu()),
        )


_excitation_constants_cuda = _CudaTableCache(_excitation_constants_cpu, maxsize=16)


def _excitation_constants(device) -> _ExcitationConstants:
    target = _normalize_device(device)
    if target.type == "cpu":
        return _excitation_constants_cpu()
    if target.type == "cuda":
        return _excitation_constants_cuda(target)
    return _ExcitationConstants(*(t.to(device=target) for t in _excitation_constants_cpu()))


def _excitation(power, constants):
    weighted = power * constants.gain
    grouped = _apply_grouping(weighted, constants.band_bins, constants.band_weights)
    pitch = grouped + constants.internal_noise
    upper_base = (
        _basic_upper_base(constants.center.device)
        if constants.center is _excitation_constants(constants.center.device).center
        else None
    )
    unsmeared = _spread(pitch, constants.center, _upper_base=upper_base) / constants.normalization
    return Excitation(weighted, grouped, pitch, unsmeared)

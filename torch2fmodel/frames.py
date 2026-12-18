"""Reference data boundaries for the default McGill PQevalAudio v1r0 Basic profile."""
from typing import NamedTuple

import torch

from .reducers import _check_supported_device


class McGillFrames(NamedTuple):
    bounds: tuple[int, int]
    frames: torch.Tensor


def _endpoint(reference: torch.Tensor, *, from_end: bool) -> int | None:
    length = reference.shape[1]
    for offset in range(0, length, 2044):
        width = min(2048, length - offset)
        start = length - offset - width if from_end else offset
        # Widen before abs so signed PCM16 minimum has magnitude 32768.
        block = reference[:, start:start + width].to(torch.int32).abs()
        window = min(5, width)
        hits = block.unfold(1, window, 1).sum(dim=-1) > 200
        if not hits.any():
            continue
        # The original takes the later of the per-channel answers within
        # the first active block, in BOTH directions. -1 marks a silent channel.
        positions = torch.arange(hits.shape[1], device=reference.device)
        if from_end:
            last = torch.where(hits, positions, -1).amax()
            return start + int(last) + window - 1
        first = torch.where(hits, positions, width).amin(dim=1)
        return start + int(first[first < width].max())
    return None


def _frame_range(reference: torch.Tensor) -> tuple[tuple[int, int], range]:
    if not isinstance(reference, torch.Tensor) or reference.layout != torch.strided or reference.is_nested:
        raise TypeError("Expected a dense channel-first decoded PCM16 reference tensor")
    if reference.dtype != torch.int16:
        raise ValueError("expected decoded CPU int16 PCM")
    if reference.device.type != "cpu":
        _check_supported_device(reference.device, cpu_only=True)
    if reference.ndim != 2 or reference.shape[0] not in (1, 2):
        raise ValueError("expected [channels, samples] with one or two channels")
    low = _endpoint(reference, from_end=False)
    high = _endpoint(reference, from_end=True)
    if low is None and high is None:
        low = high = 0
    if low is None or high is None or low > high:
        raise ValueError("inconsistent McGill sample endpoints")
    first = low // 1024
    stop = (high + 1) // 1024
    return (low, high), range(first, max(first, stop))


def mcgill_frames(reference: torch.Tensor) -> McGillFrames:
    """Select frames from channel-first 48 kHz decoded CPU PCM16, with file origin zero.

    Return inclusive zero-based sample endpoints and ordered absolute frame
    indices under the default boundary gate and 1024-sample minimum end length.
    McGill encodes no activity as (0, 0), which yields an empty frame list.
    """
    bounds, retained = _frame_range(reference)
    return McGillFrames(bounds, torch.arange(retained.start, retained.stop,
                                            dtype=torch.int64, device=reference.device))

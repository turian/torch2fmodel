"""Ordered FFT reads for the file-origin, 48 kHz McGill Basic driver."""
from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch.nn.functional import pad

from .frames import _frame_range
from .reducers import MODULATION_DELAY_FRAMES


def _check_sample_rate(sample_rate: int, *, name: str = "sample_rate") -> None:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError(f"{name} must be an integer sample rate in Hz")
    if sample_rate != 48_000:
        raise ValueError(f"{name} must be 48000 Hz")


class McGillRead(NamedTuple):
    absolute_frame: int
    sample_start: int
    retained_relative: int  # Negative during preroll; zero is the first stored frame.
    physical_samples: int  # The remaining samples of the 2,048-sample window are zeros.
    modulation_eligible: bool
    samples: torch.Tensor


class McGillReadPlan(NamedTuple):
    bounds: tuple[int, int]
    waveform_shape: torch.Size
    retained: range  # Absolute frames with stored precursors, in source order.

    @property
    def warmup_frames(self) -> int:
        """McGill's Nwup argument to the temporal MOV reducers."""
        return self.retained.start

    def reads(self, signal: torch.Tensor) -> Iterator[McGillRead]:
        """Yield all ear-model updates, starting at file frame zero.

        Apply this plan to both aligned streams. Supply channel-first CPU PCM16
        or float64 PCM-count amplitudes. Floating slices preserve autograd.
        Each emitted window has 2,048 samples, including any right-side zeros.
        """
        if not isinstance(signal, torch.Tensor) or signal.dtype not in (torch.int16, torch.float64):
            raise TypeError("Expected int16 or float64 samples in PCM-count units")
        if signal.layout != torch.strided or signal.is_nested:
            raise ValueError("Expected a dense strided waveform")
        if signal.device.type != "cpu" or signal.shape != self.waveform_shape:
            raise ValueError("Expected CPU waveform aligned to the reference channels and samples")
        if signal.dtype == torch.float64 and not ((signal >= -32768) & (signal <= 32767)).all():
            raise ValueError("Samples must be finite and in the PCM-count range [-32768, 32767]")
        return self._iter_reads(signal)

    def _iter_reads(self, signal: torch.Tensor) -> Iterator[McGillRead]:
        if not self.retained:
            return
        first_average = max(self.warmup_frames, MODULATION_DELAY_FRAMES)
        for i in range(self.retained.stop):
            start = i * 1024
            window = signal[:, start:start + 2048]
            count = window.shape[1]
            if count < 2048:
                window = pad(window, (0, 2048 - count))
            yield McGillRead(i, start, i - self.warmup_frames, count, i >= first_average, window)


def mcgill_read_plan(reference: torch.Tensor, *, sample_rate: int = 48000) -> McGillReadPlan:
    """Schedule aligned file-origin signals using the reference's decoded PCM16 samples.

    Ear-model state advances on every read. Store precursors when retained_relative
    is nonnegative. The modulation reducer applies its own delay; ADB detection
    depends on the pooled per-frame probability.
    """
    _check_sample_rate(sample_rate)
    if isinstance(reference, torch.Tensor) and (reference.layout != torch.strided or reference.is_nested):
        raise ValueError("Expected a dense strided decoded PCM16 reference")
    bounds, retained = _frame_range(reference)
    return McGillReadPlan(bounds, reference.shape, retained)

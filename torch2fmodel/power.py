"""McGill Basic calibrated spectral power at 48 kHz."""
from contextlib import nullcontext
from functools import lru_cache
import math

import torch


def _normalize_device(device) -> torch.device:
    target = torch.get_default_device() if device is None else torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    if target.type == "cpu" and target.index is not None:
        return torch.device("cpu")
    return target


def _calibration_gain() -> float:
    n = 2048
    width = n - 1
    tone_bin = 1019.5 * n / 48000
    offset = abs(tone_bin - round(tone_bin)) * width / n
    peak = math.sin(math.pi * offset) / (math.pi * offset * (1 - offset**2))
    return 10**(92 / 20) / (peak * (32768 / 4) * width)


def mcgill_frame_power(frame: torch.Tensor) -> torch.Tensor:
    """Return 1,025 power bins for each 2,048-sample frame in PCM-count units.

    The input is a CPU float64 tensor. Leading dimensions enumerate independent
    frames or channels. Sample values may vary continuously for autograd.

    Raises TypeError if frame is not a float64 tensor. Raises ValueError if
    frame is not a CPU tensor with trailing length 2048, contains non-finite
    samples, or produces power values that overflow float64.
    """
    if not isinstance(frame, torch.Tensor) or frame.dtype != torch.float64:
        raise TypeError("Power requires float64 samples in PCM-count units")
    if frame.device.type != "cpu" or frame.ndim == 0 or frame.shape[-1] != 2048:
        raise ValueError("Expected CPU frames ending in 2048 samples")
    if not torch.isfinite(frame).all():
        raise ValueError("Frame samples must be finite")
    if frame.numel() == 0:
        return frame[..., :1025].square()
    power = _frame_power(frame, _calibrated_window(frame.device))
    if not torch.isfinite(power).all():
        raise ValueError("Frame power exceeds the float64 range")
    return power


@lru_cache(maxsize=1)
def _calibrated_window_cpu() -> torch.Tensor:
    exit_inference = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with exit_inference, torch.no_grad(), torch.amp.autocast(device_type="cpu", enabled=False):
        return torch.hann_window(2048, periodic=False, dtype=torch.float64, device="cpu") * _calibration_gain()


@lru_cache(maxsize=16)
def _calibrated_window_cuda(device: torch.device) -> torch.Tensor:
    exit_inference = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with exit_inference, torch.no_grad(), torch.cuda.device(device):
        stream = torch.cuda.default_stream(device)
        with torch.cuda.stream(stream):
            window = _calibrated_window_cpu().to(device=device)
        stream.synchronize()
        return window


def _calibrated_window(device):
    target = _normalize_device(device)
    if target.type == "cpu":
        return _calibrated_window_cpu()
    if target.type == "cuda":
        with torch.cuda.device(target):
            if not torch.cuda.is_current_stream_capturing():
                return _calibrated_window_cuda(target)
            return _calibrated_window_cpu().to(device=target)
    return _calibrated_window_cpu().to(device=target)


def _frame_power(frame, window):
    spectrum = torch.fft.rfft(frame * window, dim=-1, norm="backward")
    return spectrum.real.square() + spectrum.imag.square()

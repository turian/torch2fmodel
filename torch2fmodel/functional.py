"""Prediction-first scoring for normalized PyTorch waveforms."""

from math import prod

import torch

from .batch import _check_chunk_frames, score_batch
from .read_plan import _check_sample_rate
from .reducers import _check_supported_device, _cuda_device_guard
from .score import _compiler_disable


def _check_fs(fs: int) -> None:
    _check_sample_rate(fs, name="fs")


@_compiler_disable
def two_f_model(preds: torch.Tensor, target: torch.Tensor, fs: int = 48000, *,
                channel_dim: int | None = None, chunk_frames: int = 16) -> torch.Tensor:
    """Return clipped 2f quality per example for aligned normalized audio at 48 kHz.

    fs describes the actual samples. Resample the aligned pair together
    before calling if needed. Both inputs have shape (..., time), dtype
    float32 or float64, and values in [-1, 1]. Each leading index denotes
    a separate mono example unless channel_dim identifies a joint mono/stereo
    axis. For (B, C, T) use channel_dim=-2 to produce (B,). Other leading
    axes preserve their order.

    We scale by 32768 in float64, saturate the positive endpoint at 32767,
    and round the fixed target to nearest-even PCM16. Predictions retain
    fractional counts and local gradients through the selected branches,
    passing the one-sided inward derivative for samples in (32767/32768, 1].
    We support torch.func.grad, vjp, jacrev and hessian, and reject
    torch.func.vmap; pass batched waveforms directly to two_f_model or
    score_batch instead. Under torch.compile, scoring executes eagerly across
    a clean graph break (fullgraph=True raises an unsupported graph-break error).
    """
    _check_fs(fs)
    _check_chunk_frames(chunk_frames)
    for name, value in (("preds", preds), ("target", target)):
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_nested
                or value.dtype not in (torch.float32, torch.float64)):
            raise TypeError(f"{name} must be a dense float32 or float64 waveform")
    if preds.shape != target.shape or preds.ndim == 0 or preds.numel() == 0:
        raise ValueError("Expected matching nonempty (..., time) waveforms")
    _check_supported_device(preds.device)
    _check_supported_device(target.device)
    if preds.device != target.device:
        raise ValueError("Both inputs must share a CPU or CUDA device")
    for tensor in (preds, target):
        current = tensor
        while torch._C._functorch.is_functorch_wrapped_tensor(current):
            if torch._C._functorch.is_batchedtensor(current):
                raise RuntimeError(
                    "torch2fmodel does not support torch.func.vmap because scoring uses "
                    "data-dependent frame selection and detection thresholds; pass batched "
                    "waveforms directly to two_f_model or score_batch instead"
                )
            current = torch._C._functorch.get_unwrapped(current)
    if channel_dim is None:
        preds, target = preds.unsqueeze(-2), target.unsqueeze(-2)
    else:
        if (type(channel_dim) is not int or not -preds.ndim <= channel_dim < preds.ndim
                or channel_dim % preds.ndim == preds.ndim - 1
                or preds.size(channel_dim) not in (1, 2)):
            raise ValueError("channel_dim must select one or two channels before the time axis")
        preds, target = preds.movedim(channel_dim, -2), target.movedim(channel_dim, -2)

    device = preds.device
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        if not ((preds.abs() <= 1).all() & (target.abs() <= 1).all()):
            raise ValueError("Normalized samples must be finite and in [-1, 1]")

        shape = preds.shape[:-2]
        batch = (prod(shape), *preds.shape[-2:])
        reference = (target.detach().reshape(batch).double() * 32768).round().clamp_max(32767).short()
        scaled = preds.reshape(batch).double() * 32768
        estimate = scaled + (scaled.clamp_max(32767) - scaled).detach()
        scores = score_batch(reference, estimate, sample_rate=fs, chunk_frames=chunk_frames)
        return scores.clipped.reshape(shape)

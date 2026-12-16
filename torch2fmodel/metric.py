"""A running mean using the TorchMetrics Audio calling convention."""

import torch
import torch.distributed as dist

from .batch import _check_chunk_frames
from .functional import _check_fs, two_f_model


class TwoFModel(torch.nn.Module):
    """Report mean 2f quality for normalized predictions and a fixed target.

    We require audio already at 48000 Hz. Every supplied pair contributes,
    including references with no retained frames. Filter those before calling
    to exclude their historical score of 100 from both means.

    Calling the module returns the current batch mean and updates the running
    mean without retaining its computation graph. Use update for accumulation
    alone, sync to sum local totals and counts across a torch.distributed
    process group, compute for the example-weighted mean, and reset between
    runs. Move the module to the input device before use. The running sum stays
    in float64 and the example count stays in int64 across module dtype
    conversions, including casts, .type(...) calls and combined device/dtype
    moves on a parent. Keep TwoFModel outside DistributedDataParallel (or use
    broadcast_buffers=False) so rank 0 does not overwrite other ranks' totals.
    If the buffers were created in inference mode, use inference mode for
    forward, update, sync and reset as well.
    """

    higher_is_better = True

    def __init__(self, fs: int = 48000, *, channel_dim: int | None = None,
                 chunk_frames: int = 16) -> None:
        super().__init__()
        _check_fs(fs)
        _check_chunk_frames(chunk_frames)
        self.fs = fs
        self.channel_dim = channel_dim
        self.chunk_frames = chunk_frames
        self.register_buffer("_total", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("_count", torch.zeros((), dtype=torch.long), persistent=False)

    def _apply(self, fn, recurse=True):
        # Parent modules also use _apply for casts, .type(...) and device moves.
        # Preserve float64 sum and int64 count while honoring device placement.
        total, count = self._total, self._count

        def convert(tensor):
            converted = fn(tensor)
            if tensor is total or tensor is count:
                expected_dtype = torch.float64 if tensor is total else torch.int64
                if converted.dtype != expected_dtype:
                    return tensor.to(device=converted.device, dtype=expected_dtype)
            return converted

        result = super()._apply(convert, recurse=recurse)
        # A combined same-device copy and float cast (e.g. .to("cpu:0", dtype=torch.float16))
        # copies _count via fn while _total.to(device=cpu) can alias the original tensor.
        if torch.is_inference(self._total) != torch.is_inference(self._count):
            mode = torch.is_inference_mode_enabled()
            if torch.is_inference(self._total) != mode:
                self._total = self._total.to(device=self._total.device, copy=True)
            if torch.is_inference(self._count) != mode:
                self._count = self._count.to(device=self._count.device, copy=True)
        return result

    def _check_writable(self) -> None:
        # PyTorch can raise after an in-place write has already changed the total.
        if not torch.is_inference_mode_enabled() and (
            torch.is_inference(self._total) or torch.is_inference(self._count)
        ):
            raise RuntimeError("Use torch.inference_mode() to modify TwoFModel inference buffers")

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the differentiable current mean and accumulate each example once."""
        if isinstance(preds, torch.Tensor) and preds.device != self._total.device:
            raise ValueError("Move TwoFModel to the prediction device with .to(preds.device)")
        self._check_writable()
        scores = two_f_model(preds, target, self.fs, channel_dim=self.channel_dim,
                             chunk_frames=self.chunk_frames)
        self._total.add_(scores.detach().sum())
        self._count.add_(scores.numel())
        return scores.mean()

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate examples without constructing a backward graph."""
        self.forward(preds, target)

    def sync(self, group=None) -> None:
        """Sum local totals and example counts across a torch.distributed process group.

        When torch.distributed is unavailable or uninitialized, this is a no-op
        for group=None and raises RuntimeError if a process group is supplied.
        Call on every rank in group once after accumulation and before compute(),
        then call reset() before accumulating another run.
        """
        if not (dist.is_available() and dist.is_initialized()):
            if group is not None:
                raise RuntimeError("torch.distributed is not initialized")
            return
        self._check_writable()
        with torch.inference_mode(False), torch.no_grad():
            total = self._total.clone()
            count = self._count.clone()
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
            dist.all_reduce(count, op=dist.ReduceOp.SUM, group=group)
        self._total.copy_(total)
        self._count.copy_(count)

    def compute(self) -> torch.Tensor:
        """Return the mean over examples accumulated since the last reset."""
        if not self._count.item():
            raise RuntimeError("Call TwoFModel or update it before compute()")
        return self._total / self._count

    def reset(self) -> None:
        """Clear the running mean."""
        self._check_writable()
        self._total.zero_()
        self._count.zero_()

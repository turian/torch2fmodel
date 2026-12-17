"""A local streaming mean using the TorchMetrics Audio calling convention."""

import torch

from .batch import _check_chunk_frames
from .functional import _check_fs, two_f_model


class TwoFModel(torch.nn.Module):
    """Report mean 2f quality for normalized predictions and a fixed target.

    We require audio already at 48000 Hz. Every supplied pair contributes,
    including references with no retained frames. Filter those before calling
    to exclude their historical score of 100 from both means.

    Calling the module returns the current batch mean and updates the running
    mean without retaining its computation graph. Use update for accumulation
    alone, compute for the local example-weighted mean, and reset between runs.
    Move the module to the input device before use. The process-local sum stays
    in float64 across module dtype conversions, including casts on a parent.
    If the buffers were created in inference mode, use inference mode for
    forward, update and reset as well.
    """

    higher_is_better = True

    def __init__(self, fs: int = 48000, *, channel_dim: int | None = None,
                 chunk_frames: int = 16) -> None:
        super().__init__()
        _check_fs(fs)
        if channel_dim is not None and (type(channel_dim) is not int or channel_dim == -1):
            raise ValueError("channel_dim must be None or an integer axis other than -1")
        _check_chunk_frames(chunk_frames)
        self.fs = fs
        self.channel_dim = channel_dim
        self.chunk_frames = chunk_frames
        self.register_buffer("_total", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("_count", torch.zeros((), dtype=torch.long), persistent=False)

    def _apply(self, fn, recurse=True):
        # Parent modules also use _apply for casts and device moves. Preserve
        # the original accumulator values directly when a cast would narrow them.
        def convert(tensor):
            converted = fn(tensor)
            if (tensor is self._total or tensor is self._count) and converted.dtype != tensor.dtype:
                return tensor.to(device=converted.device)
            return converted

        return super()._apply(convert, recurse=recurse)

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
        recomputing = torch._C._current_graph_task_id() != -1
        if not recomputing:
            self._check_writable()
        scores = two_f_model(preds, target, self.fs, channel_dim=self.channel_dim,
                             chunk_frames=self.chunk_frames)
        if not recomputing:
            self._total.add_(scores.detach().sum())
            self._count.add_(scores.numel())
        return scores.mean()

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate examples without constructing a backward graph."""
        self.forward(preds, target)

    def compute(self) -> torch.Tensor:
        """Return the local mean over examples since the last reset."""
        if not self._count.item():
            raise RuntimeError("Call TwoFModel or update it before compute()")
        return self._total / self._count

    def reset(self) -> None:
        """Clear the local running mean."""
        self._check_writable()
        self._total.zero_()
        self._count.zero_()

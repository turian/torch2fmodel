"""A local streaming mean using the TorchMetrics Audio calling convention."""

import torch

from .functional import two_f_model


class TwoFModel(torch.nn.Module):
    """Report mean 2f quality for normalized predictions and a fixed target.

    Calling the module returns the current batch mean and updates the running
    mean without retaining its computation graph. Use update for accumulation
    alone, compute for the local example-weighted mean, and reset between runs.
    Move the module to the input device before use. State is process-local.
    """

    higher_is_better = True

    def __init__(self, fs: int = 48000, *, channel_dim: int | None = None,
                 chunk_frames: int = 16) -> None:
        super().__init__()
        self.fs = fs
        self.channel_dim = channel_dim
        self.chunk_frames = chunk_frames
        self.register_buffer("_total", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("_count", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the differentiable current mean and accumulate each example once."""
        if isinstance(preds, torch.Tensor) and preds.device != self._total.device:
            raise ValueError("Move TwoFModel to the prediction device with .to(preds.device)")
        scores = two_f_model(preds, target, self.fs, channel_dim=self.channel_dim,
                             chunk_frames=self.chunk_frames)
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
        self._total.zero_()
        self._count.zero_()

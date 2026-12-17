"""Stateful 2f quality metric built on TorchMetrics."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from typing import Any

import torch
from torch import Tensor

try:
    from torchmetrics import Metric
except ModuleNotFoundError as exc:
    if exc.name == "torchmetrics" or (exc.name or "").startswith("torchmetrics."):
        raise ModuleNotFoundError(
            "TwoFModel requires the optional 'metrics' extra: pip install 'torch2fmodel[metrics]'",
            name="torchmetrics",
        ) from exc
    raise

from .batch import _check_chunk_frames
from .functional import _check_fs, two_f_model


def _exit_inference() -> AbstractContextManager[None]:
    """Leave inference mode only when active so non-inference calls avoid the C++ guard."""
    return torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()


def _in_autograd_backward() -> bool:
    """Return True while the autograd engine is executing a backward graph task.

    PyTorch activation checkpointing (both ``use_reentrant=True`` and
    ``use_reentrant=False``) recomputes the checkpointed region inside an active
    backward graph task without exposing a public recomputation predicate.
    Trade-off: calling ``TwoFModel`` from a backward hook or a custom
    ``torch.autograd.Function.backward`` also sees an active graph task and
    skips persistent state accumulation while ``forward`` still returns the
    batch mean. Only ``forward`` and ``update`` are guarded; ``merge_state``,
    ``reset`` and ``load_state_dict`` inside a checkpointed region still run on
    recomputation, and reading a saved tensor outside backward triggers a
    recomputation that this check does not catch.
    """
    return torch._C._current_graph_task_id() != -1


def _is_functorch_wrapped(value: Any) -> bool:
    if not isinstance(value, Tensor):
        return False
    check = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", None)
    return bool(check(value)) if check is not None else False


class _RestoreOnError:
    """Restore local metric state and grad mode on exception or requested rollback."""

    __slots__ = ("_metric", "_previous", "_grad_enabled", "_always_restore")

    def __init__(self, metric: "TwoFModel", *, always_restore: bool = False) -> None:
        self._metric = metric
        self._previous: dict[str, Any] = {}
        self._grad_enabled = True
        self._always_restore = always_restore

    def __enter__(self) -> None:
        # TorchMetrics 1.9 temporarily resets state and changes these flags
        # during forward. Step synchronization can also update the global
        # totals in place before scoring the batch a second time.
        metric = self._metric
        self._grad_enabled = torch.is_grad_enabled()
        previous = metric._copy_state_dict()
        for name in (
            "_update_count", "_computed", "_forward_cache", "_enable_grad",
            "_to_sync", "_should_unsync", "_is_synced", "_cache", "compute_on_cpu",
        ):
            previous[name] = getattr(metric, name)
        self._previous = previous

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # An interrupt on entry to __exit__ abandons this context instead of
        # restoring; because restoration runs only here, later garbage
        # collection never writes the old snapshot over newer state.
        if exc_type is not None or self._always_restore:
            self._metric.__dict__.update(self._previous)
            torch.set_grad_enabled(self._grad_enabled)


class TwoFModel(Metric):
    """Report mean 2f quality for normalized predictions and a fixed target.

    We require audio already at 48000 Hz. Every supplied pair contributes,
    including references with no retained frames. Filter those before calling
    to exclude their historical score of 100 from both means.

    Calling the module returns the differentiable current batch mean and
    accumulates each example once without retaining the computation graph on
    the metric. Use update for accumulation alone, compute for the
    example-weighted mean (NaN when no examples have been observed), and reset
    between runs. Move the metric to the input device before use. Running
    totals stay in float64 (sum_score) and int64 (total) across module dtype
    conversions, including casts, .type(...), set_dtype(...) and combined
    device/dtype moves on a parent. Distributed synchronization uses
    TorchMetrics' native sum reductions on sum_score and total. Backward
    recomputation under activation checkpointing skips persistent state
    accumulation in forward and update so each example is counted once.
    """

    full_state_update = False
    higher_is_better = True
    is_differentiable = True
    sum_score: Tensor
    total: Tensor

    def __init__(
        self,
        fs: int = 48_000,
        *,
        channel_dim: int | None = None,
        chunk_frames: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        _check_fs(fs)
        if channel_dim is not None and (type(channel_dim) is not int or channel_dim == -1):
            raise ValueError("channel_dim must be None or an integer axis other than -1")
        _check_chunk_frames(chunk_frames)
        self.fs = fs
        self.channel_dim = channel_dim
        self.chunk_frames = chunk_frames
        # Keep full-precision accumulation even under reduced default or model dtypes,
        # and keep state tensors outside inference mode even if constructed inside it.
        with _exit_inference():
            self.add_state("sum_score", default=torch.tensor(0.0, dtype=torch.float64), dist_reduce_fx="sum")
            self.add_state("total", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self._dtype = torch.float64

    def _apply(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        # Preserve float64 sum_score and int64 total across direct, parent,
        # .to(dtype=...), .type(...) and set_dtype(...) casts while honoring
        # device moves and keeping inference-tensor status aligned.
        def convert(tensor: Tensor) -> Tensor:
            converted = fn(tensor)
            if converted.dtype != tensor.dtype:
                return tensor if converted.device == tensor.device else tensor.to(device=converted.device)
            return converted

        out = super()._apply(convert, *args, **kwargs)
        out._dtype = out.sum_score.dtype
        if torch.is_inference(out.sum_score) != torch.is_inference(out.total):
            mode = torch.is_inference_mode_enabled()
            if torch.is_inference(out.sum_score) != mode:
                out.sum_score = out.sum_score.to(device=out.sum_score.device, copy=True)
                out._defaults["sum_score"] = out._defaults["sum_score"].to(
                    device=out.sum_score.device, copy=True
                )
            if torch.is_inference(out.total) != mode:
                out.total = out.total.to(device=out.total.device, copy=True)
                out._defaults["total"] = out._defaults["total"].to(
                    device=out.total.device, copy=True
                )
        return out

    def _copy_state_dict(self) -> dict[str, Any]:
        with _exit_inference():
            return super()._copy_state_dict()

    def _detach_state(self) -> None:
        with _exit_inference():
            self.sum_score = self.sum_score.detach().clone()
            self.total = self.total.detach().clone()

    def reset(self) -> None:
        with _exit_inference():
            super().reset()

    def _check_call_inputs(self, preds: Tensor, target: Tensor) -> None:
        if _is_functorch_wrapped(preds) or _is_functorch_wrapped(target):
            raise RuntimeError("Use functional two_f_model() inside torch.func transforms")
        # Leave non-tensors and mismatched pairs to the functional validator.
        if (
            isinstance(preds, Tensor)
            and isinstance(target, Tensor)
            and preds.device == target.device
            and preds.device != self.sum_score.device
        ):
            raise RuntimeError(
                f"TwoFModel is on {self.sum_score.device}, but preds and target "
                f"are on {preds.device}. Move TwoFModel with .to(preds.device)"
            )

    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """Return the differentiable current batch mean and accumulate each example once."""
        self._check_call_inputs(preds, target)
        recomputing = _in_autograd_backward()
        guard = _RestoreOnError(self, always_restore=True) if recomputing else self._restore_on_error()
        with guard:
            value = super().forward(preds, target)
            if not recomputing:
                # Detach the cached batch output and persistent state so dropping the
                # returned tensor frees its backward graph, deepcopy/clone succeed, and
                # forward-mode AD tangents never leak into sum_score or _forward_cache.
                if isinstance(self._forward_cache, Tensor):
                    self._forward_cache = self._forward_cache.detach()
                self._detach_state()
            return value

    def _restore_on_error(self) -> _RestoreOnError:
        return _RestoreOnError(self)

    # TorchMetrics 1.9 changes the totals on load and merge without
    # invalidating compute(). Nested modules also load through this hook.
    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._computed = None
        super()._load_from_state_dict(*args, **kwargs)

    def merge_state(self, incoming_state: dict[str, Any] | Metric) -> None:
        # Copy incoming scalar totals onto the receiver's device so aggregating
        # cross-device metrics (e.g. CUDA -> CPU) keeps state on the receiver's
        # device without mutating the source. Refuse dataless meta transfers and
        # non-int64 counts before delegating to TorchMetrics _reduce_states.
        if isinstance(incoming_state, Metric):
            source = {
                attr: getattr(incoming_state, attr)
                for attr in self._defaults
                if hasattr(incoming_state, attr)
            }
        elif isinstance(incoming_state, dict):
            source = incoming_state
        else:
            source = None

        expected_device = self.sum_score.device
        merged_input: dict[str, Any] | Metric = incoming_state
        if source is not None:
            copied: dict[str, Any] = {}
            moved = False
            for key, value in source.items():
                if key in self._defaults and isinstance(value, Tensor):
                    if key == "total" and value.dtype != torch.int64:
                        raise TypeError(
                            f"Expected incoming 'total' state to have dtype torch.int64, got {value.dtype}"
                        )
                    if value.device != expected_device:
                        if value.is_meta or self.sum_score.is_meta:
                            raise RuntimeError(
                                f"Cannot merge state across dataless meta device "
                                f"({expected_device} <- {value.device})"
                            )
                        value = value.detach().to(device=expected_device)
                        moved = True
                copied[key] = value
            if moved:
                merged_input = copied

        # TorchMetrics adds one state at a time, so a missing state or an
        # interrupt could otherwise leave a partial merge.
        with self._restore_on_error():
            self._computed = None
            super().merge_state(merged_input)
            self._detach_state()

    def _wrap_compute(self, compute: Callable) -> Callable:
        synced = super()._wrap_compute(compute)

        @wraps(compute)
        def checked(*args: Any, **kwargs: Any) -> Tensor:
            if self._computed is not None or not self._to_sync:
                return synced(*args, **kwargs)
            with self._restore_on_error():
                return synced(*args, **kwargs)

        return checked

    def _wrap_update(self, update: Callable) -> Callable:
        # TorchMetrics 1.9 counts calls before executing update, including
        # rejected inputs. Restore all state on any error.
        counted = super()._wrap_update(update)

        @wraps(update)
        def checked(*args: Any, **kwargs: Any) -> None:
            if not self._enable_grad and _in_autograd_backward():
                return
            with self._restore_on_error():
                counted(*args, **kwargs)

        return checked

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate examples without retaining the individual scores."""
        self._check_call_inputs(preds, target)
        scores = two_f_model(
            preds,
            target,
            self.fs,
            channel_dim=self.channel_dim,
            chunk_frames=self.chunk_frames,
        )
        batch_sum = scores.sum(dtype=self.sum_score.dtype)
        count = scores.numel()
        if self._enable_grad:
            # Forward call: preserve reverse/forward AD for batch compute() only.
            new_sum = (self.sum_score + batch_sum).to(self.sum_score)
            self.sum_score, self.total = new_sum, self.total + count
        else:
            # Strip reverse/forward AD and inference mode from persistent state.
            # Compute both replacements before changing either running total.
            # Enter inference_mode(False) only when inference mode is active:
            # inside TorchMetrics' set_grad_enabled(False) wrapper, an orphaned
            # _InferenceMode guard's destructor would otherwise restore grad=False
            # after _RestoreOnError restores the caller's grad=True.
            with _exit_inference():
                new_sum = (self.sum_score.detach() + batch_sum.detach()).to(self.sum_score).clone()
                new_total = (self.total.detach() + count).clone()
            self.sum_score, self.total = new_sum, new_total

    def compute(self) -> Tensor:
        """Return the example-weighted mean, or NaN when no examples have been observed."""
        return self.sum_score / self.total

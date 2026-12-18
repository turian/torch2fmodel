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
from .reducers import _autocast_disabled, _check_supported_device, _cuda_device_guard
from .score import _compiler_disable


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


_INTEGER_STATE_DTYPES = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    *(dtype for name in ("uint16", "uint32") if (dtype := getattr(torch, name, None)) is not None),
)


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
            "_dtype", "_device",
        ):
            previous[name] = getattr(metric, name)
        previous["_defaults"] = dict(metric._defaults)
        self._previous = previous

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # An interrupt on entry to __exit__ abandons this context instead of
        # restoring; because restoration runs only here, later garbage
        # collection never writes the old snapshot over newer state.
        if exc_type is not None or self._always_restore:
            self._metric.__dict__.update(self._previous)
            torch.set_grad_enabled(self._grad_enabled)


@_compiler_disable
def _run_wrapped_compute(
    metric: "TwoFModel", synced: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Tensor:
    with _cuda_device_guard(metric.sum_score.device):
        if metric._computed is not None or not metric._to_sync:
            return synced(*args, **kwargs)
        with metric._restore_on_error():
            return synced(*args, **kwargs)


@_compiler_disable
def _run_wrapped_update(
    metric: "TwoFModel", counted: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    if not metric._enable_grad and _in_autograd_backward():
        return
    with _cuda_device_guard(metric.sum_score.device), metric._restore_on_error():
        counted(*args, **kwargs)


class TwoFModel(Metric):
    """Report mean 2f full-reference perceptual quality for ``(preds, target)``.

    Follows the TorchMetrics ``(preds, target)`` argument order (predicted or
    degraded audio first, clean reference second) with
    ``higher_is_better = True`` on the ``[0, 100]`` scale.

    We require audio already at 48,000 Hz. Every supplied pair contributes,
    including references with zero retained frames (which score ``100.0`` under
    the historical ``mcgill_v1r0_audiolabs2020`` profile). To exclude silent or
    inactive references before averaging, call
    ``two_f_model_details(reference=target, degraded=preds, fs=self.fs,
    channel_dim=self.channel_dim)`` and filter both tensors on
    ``details.has_active_reference`` (or inspect ``details.active_frames``)
    before calling ``update`` or ``forward``.

    Calling the module returns the differentiable current batch mean and
    accumulates each example once without retaining the computation graph on
    the metric. Use ``update`` for accumulation alone, ``compute`` for the
    example-weighted mean (``NaN`` when no examples have been observed), and
    ``reset`` between runs. Move the metric to the input device before use.
    Running totals stay in ``float64`` (``sum_score``) and ``int64``
    (``total``) across module dtype conversions, including casts,
    ``.type(...)``, ``set_dtype(...)``, combined device/dtype moves on a
    parent, and ``state_dict`` loads. Distributed synchronization uses
    TorchMetrics' native sum reductions on ``sum_score`` and ``total``.
    Backward recomputation under activation checkpointing skips persistent
    state accumulation in ``forward`` and ``update`` so each example is counted
    once.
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
        self._device = self.sum_score.device

    def _apply(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        # Preserve float64 sum_score and int64 total across direct, parent,
        # .to(dtype=...), .type(...) and set_dtype(...) casts while honoring
        # device moves and keeping inference-tensor status aligned.
        def convert(tensor: Tensor) -> Tensor:
            try:
                converted = fn(tensor)
            except TypeError as exc:
                if "MPS" in str(exc) and "float64" in str(exc):
                    raise ValueError(
                        "torch2fmodel requires float64 on CPU or CUDA (MPS does not support float64); "
                        "keep TwoFModel on CPU and move inputs with .cpu() before scoring"
                    ) from exc
                raise
            if converted.device.type == "mps":
                raise ValueError(
                    "torch2fmodel requires float64 on CPU or CUDA (MPS does not support float64); "
                    "keep TwoFModel on CPU and move inputs with .cpu() before scoring"
                )
            if converted.dtype != tensor.dtype:
                return tensor if converted.device == tensor.device else tensor.to(device=converted.device)
            return converted

        out = super()._apply(convert, *args, **kwargs)
        out._dtype = out.sum_score.dtype
        out._device = out.sum_score.device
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
        with _exit_inference(), _cuda_device_guard(self.sum_score.device):
            return super()._copy_state_dict()

    def _detach_state(self) -> None:
        with _exit_inference(), _cuda_device_guard(self.sum_score.device):
            self.sum_score = self.sum_score.detach().clone()
            self.total = self.total.detach().clone()

    def reset(self) -> None:
        with _exit_inference(), _cuda_device_guard(self.sum_score.device):
            super().reset()

    def _check_call_inputs(self, preds: Tensor, target: Tensor) -> None:
        if _is_functorch_wrapped(preds) or _is_functorch_wrapped(target):
            raise RuntimeError("Use functional two_f_model() inside torch.func transforms")
        for tensor in (preds, target):
            if isinstance(tensor, Tensor) and tensor.device.type not in ("cpu", "cuda"):
                _check_supported_device(tensor.device)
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

    @_compiler_disable
    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """Return the differentiable current batch mean and accumulate each example once."""
        self._check_call_inputs(preds, target)
        recomputing = _in_autograd_backward()
        guard = _RestoreOnError(self, always_restore=True) if recomputing else self._restore_on_error()
        with _cuda_device_guard(self.sum_score.device), _autocast_disabled(self.sum_score.device), guard:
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

    def _canonicalize_loaded_state(self, key: str, value: Any, *, assign: bool) -> Any:
        if key not in ("sum_score", "total"):
            return value
        if not isinstance(value, Tensor):
            raise TypeError(
                f"Expected loaded {key!r} state to be a torch.Tensor, got {type(value).__name__}"
            )
        if _is_functorch_wrapped(value):
            raise RuntimeError(f"Cannot load functorch-wrapped tensor into {key!r} state")
        if value.layout != torch.strided:
            raise TypeError(
                f"Expected loaded {key!r} state to have torch.strided layout, got {value.layout}"
            )
        if value.shape != ():
            raise ValueError(
                f"Expected loaded {key!r} state to be a 0-D scalar tensor, got shape {tuple(value.shape)}"
            )

        if key == "sum_score":
            if not value.is_floating_point():
                raise TypeError(
                    f"Expected loaded 'sum_score' state to have a floating-point dtype, got {value.dtype}"
                )
            expected_dtype = torch.float64
        else:
            if value.dtype not in _INTEGER_STATE_DTYPES:
                raise TypeError(
                    f"Expected loaded 'total' state to have an int64-compatible integer dtype, got {value.dtype}"
                )
            expected_dtype = torch.int64

        current = getattr(self, key)
        if not assign and value.is_meta != current.is_meta:
            raise RuntimeError(
                f"Cannot load {key!r} state across dataless meta device "
                f"({current.device} <- {value.device}); pass assign=True to replace meta state"
            )
        target_device = value.device if assign else current.device

        with _exit_inference():
            if target_device.type == "meta":
                canonical = torch.empty((), dtype=expected_dtype, device="meta")
            else:
                primal = torch.autograd.forward_ad.unpack_dual(value).primal
                canonical = primal.detach().to(device=target_device, dtype=expected_dtype, copy=True)

        if not canonical.is_meta:
            if key == "sum_score":
                if not torch.isfinite(canonical).item():
                    raise ValueError(
                        f"Expected finite loaded 'sum_score' state, got {canonical.item()}"
                    )
            elif canonical.item() < 0:
                raise ValueError(
                    f"Expected non-negative loaded 'total' state, got {canonical.item()}"
                )
        return canonical

    # TorchMetrics 1.9 replaces state attributes directly with checkpoint tensors
    # without preserving float64/int64 dtypes, device placement, or invalidating
    # compute(). Nested modules also load through this hook.
    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any] | None,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        assign = bool((local_metadata or {}).get("assign_to_params_buffers", False))
        # Validate and promote all present metric states before mutating
        # state_dict or self so invalid checkpoints fail atomically.
        canonical: dict[str, Any] = {}
        for key in self._defaults:
            name = prefix + key
            if name in state_dict:
                canonical[name] = self._canonicalize_loaded_state(
                    key, state_dict[name], assign=assign
                )

        next_sum = canonical.get(prefix + "sum_score", self.sum_score)
        next_total = canonical.get(prefix + "total", self.total)
        if next_sum.device != next_total.device:
            raise RuntimeError(
                f"Loaded state_dict leaves 'sum_score' on {next_sum.device} and "
                f"'total' on {next_total.device}"
            )

        with self._restore_on_error():
            self._computed = None
            state_dict.update(canonical)
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata if local_metadata is not None else {},
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
            target_device = self.sum_score.device
            self._dtype = self.sum_score.dtype
            self._device = target_device
            if (
                self._defaults["sum_score"].device != target_device
                or self._defaults["total"].device != target_device
            ):
                with _exit_inference():
                    self._defaults["sum_score"] = torch.zeros(
                        (), dtype=torch.float64, device=target_device
                    )
                    self._defaults["total"] = torch.zeros(
                        (), dtype=torch.int64, device=target_device
                    )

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
        with _cuda_device_guard(expected_device), self._restore_on_error():
            self._computed = None
            super().merge_state(merged_input)
            self._detach_state()

    def _wrap_compute(self, compute: Callable) -> Callable:
        synced = super()._wrap_compute(compute)

        @wraps(compute)
        def checked(*args: Any, **kwargs: Any) -> Tensor:
            return _run_wrapped_compute(self, synced, args, kwargs)

        return checked

    def _wrap_update(self, update: Callable) -> Callable:
        # TorchMetrics 1.9 counts calls before executing update, including
        # rejected inputs. Restore all state on any error.
        counted = super()._wrap_update(update)

        @wraps(update)
        def checked(*args: Any, **kwargs: Any) -> None:
            _run_wrapped_update(self, counted, args, kwargs)

        return checked

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate examples without retaining the individual scores."""
        self._check_call_inputs(preds, target)
        with _cuda_device_guard(self.sum_score.device), _autocast_disabled(self.sum_score.device):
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
        with _cuda_device_guard(self.sum_score.device), _autocast_disabled(self.sum_score.device):
            return self.sum_score / self.total

"""Stateful 2f quality metric built on TorchMetrics."""

from collections import OrderedDict
from collections.abc import Callable, KeysView, Mapping
from contextlib import AbstractContextManager, nullcontext
import copy
from functools import wraps
import math
from typing import Any

import torch
from torch import Tensor
import torch.distributed as dist
from torch.utils import checkpoint as torch_checkpoint
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

try:
    from torchmetrics import Metric
    from torchmetrics.utilities.distributed import gather_all_tensors
    from torchmetrics.utilities.exceptions import TorchMetricsUserError
except ModuleNotFoundError as exc:
    if exc.name == "torchmetrics" or (exc.name or "").startswith("torchmetrics."):
        raise ModuleNotFoundError(
            "TwoFModel requires the optional 'metrics' extra: pip install 'torch2fmodel[metrics]'",
            name="torchmetrics",
        ) from exc
    raise

from .batch import _check_chunk_frames
from .functional import _check_fs, two_f_model
from .reducers import (
    _autocast_disabled,
    _cannot_suspend_transforms,
    _check_supported_device,
    _cuda_device_guard,
    _exit_inference,
    _get_unwrapped,
    _inside_functionalize,
    _is_functorch_wrapped,
    _outside_dispatch_modes,
    _outside_func_transforms,
)
from .score import _compiler_disable


# The modes of the public factory, so that no private class name is needed.
_SELECTIVE_CHECKPOINT_MODES = tuple(map(type, torch_checkpoint.create_selective_checkpoint_contexts([])))


def _outside_selective_checkpoint() -> AbstractContextManager[Any]:
    """Hide operations from selective activation checkpointing, when it is active.

    It hands saved results to operations by their order, so work that differs between
    the forward pass and its recomputation must stay out of its sight. We leave every
    other dispatch mode alone: export needs its own to run its fake tensors.
    """
    if any(isinstance(mode, _SELECTIVE_CHECKPOINT_MODES) for mode in _get_current_dispatch_mode_stack()):
        return _outside_dispatch_modes()
    return nullcontext()


# If a release drops this private helper, assume that a transform is active.
_transforms_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: True)


def _unwrapped(value: Any) -> Any:
    while isinstance(value, Tensor) and _is_functorch_wrapped(value):
        inner = _get_unwrapped(value)
        if inner is None:  # A release without the unwrapper keeps the tensor.
            break
        value = inner
    return value


def _isolated(method: Callable) -> Callable:
    @wraps(method)
    def isolated(*args: Any, **kwargs: Any) -> Any:
        with _outside_func_transforms():
            return method(*args, **kwargs)

    return isolated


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


_INTEGER_STATE_DTYPES = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    *(dtype for name in ("uint16", "uint32") if (dtype := getattr(torch, name, None)) is not None),
)
_INT64_MAX = (1 << 63) - 1
# Clipped scores are at most 100. A bfloat16 checkpoint can round a sum up by 2^-8.
_MAX_PER_EXAMPLE = 100
_MAX_SUM_PER_EXAMPLE = _MAX_PER_EXAMPLE * (1 + 2**-8)


def _scalar_float(value: Tensor) -> float:
    return float(torch.autograd.forward_ad.unpack_dual(value).primal.detach().item())


def _scalar_int(value: Tensor) -> int:
    return int(value.detach().item())


def _distributed_sync_active(metric: "TwoFModel") -> bool:
    return metric._to_sync and _distributed_available(metric)


def _distributed_available(metric: "TwoFModel") -> bool:
    dist_available = getattr(metric, "distributed_available_fn", None)
    if callable(dist_available):
        return bool(dist_available())
    return dist.is_available() and dist.is_initialized()


def _validate_state_pair(sum_score: Tensor, total: Tensor, *, context: str) -> None:
    if sum_score.device != total.device:
        raise RuntimeError(
            f"{context.capitalize()} state leaves 'sum_score' on {sum_score.device} and "
            f"'total' on {total.device}"
        )
    if sum_score.is_meta or total.is_meta:
        return
    sum_val = _scalar_float(sum_score)
    total_val = _scalar_int(total)
    if not math.isfinite(sum_val) or sum_val < 0.0:
        raise ValueError(
            f"Expected finite non-negative {context} 'sum_score' state, got {sum_val}"
        )
    if total_val < 0:
        raise ValueError(f"Expected non-negative {context} 'total' state, got {total_val}")
    if total_val == 0 and sum_val > 0.0:
        raise ValueError(
            f"Inconsistent {context} state: 'sum_score' ({sum_val}) must be 0 when 'total' is 0"
        )
    if sum_val > _MAX_SUM_PER_EXAMPLE * total_val:
        raise ValueError(
            f"Inconsistent {context} state: 'sum_score' ({sum_val}) must be at most "
            f"{_MAX_PER_EXAMPLE} per example, but 'total' is {total_val}"
        )


def _check_state_addition(
    cur_sum: Tensor,
    cur_total: Tensor,
    add_sum: Tensor,
    add_total: int | Tensor,
    *,
    operation: str,
) -> None:
    if cur_sum.is_meta or cur_total.is_meta or add_sum.is_meta:
        return
    if isinstance(add_total, Tensor):
        if add_total.is_meta:
            return
        inc_total = _scalar_int(add_total)
    else:
        inc_total = int(add_total)
    cur_total_val = _scalar_int(cur_total)
    if cur_total_val < 0 or inc_total < 0:
        raise ValueError(
            f"Expected non-negative 'total' counts for {operation}, got {cur_total_val} and {inc_total}"
        )
    if cur_total_val > _INT64_MAX - inc_total:
        raise OverflowError(
            f"Accumulated 'total' overflows int64 during {operation} "
            f"({cur_total_val} + {inc_total} > {_INT64_MAX})"
        )
    cur_sum_val = _scalar_float(cur_sum)
    inc_sum_val = _scalar_float(add_sum)
    if not math.isfinite(cur_sum_val) or cur_sum_val < 0.0:
        raise ValueError(
            f"Expected finite non-negative existing 'sum_score' during {operation}, got {cur_sum_val}"
        )
    if not math.isfinite(inc_sum_val) or inc_sum_val < 0.0:
        raise ValueError(
            f"Expected finite non-negative incoming 'sum_score' during {operation}, got {inc_sum_val}"
        )
    if not math.isfinite(cur_sum_val + inc_sum_val):
        raise OverflowError(
            f"Accumulated 'sum_score' overflows float64 during {operation} "
            f"({cur_sum_val} + {inc_sum_val})"
        )


class _ScopedKeysView(KeysView[str]):
    """KeysView that matches another KeysView only when metric semantics match."""

    __slots__ = ("_scope",)

    def __init__(self, mapping: "_ScopedDefaults", scope: tuple[Any, ...]) -> None:
        super().__init__(mapping)
        self._scope = scope

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _ScopedKeysView):
            return self._scope == other._scope and super().__eq__(other)
        if isinstance(other, KeysView):
            return False
        return super().__eq__(other)


class _ScopedDefaults(dict[str, Any]):
    """State-default dict that prevents MetricCollection from grouping mismatched semantics."""

    __slots__ = ("_scope",)

    def __init__(self, scope: tuple[Any, ...], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._scope = scope

    def keys(self) -> _ScopedKeysView:  # type: ignore[override]
        return _ScopedKeysView(self, self._scope)

    def copy(self) -> "_ScopedDefaults":
        return _ScopedDefaults(self._scope, self)

    @_compiler_disable  # Traced code cannot see that it runs inside functionalize.
    def __deepcopy__(self, memo: dict[int, Any]) -> "_ScopedDefaults":
        # _CopiedOutsideTransforms suspends the transforms before it copies us. A subclass that
        # returns a state of its own bypasses it, and PyTorch would copy the totals beside us to
        # arbitrary values.
        if _inside_functionalize():
            raise RuntimeError(
                "torch2fmodel cannot copy this metric inside torch.func.functionalize, because its class "
                "replaces the state that TwoFModel.__reduce_ex__ returns, and PyTorch would copy the "
                "totals to arbitrary values; edit that state in place, or copy the metric outside functionalize"
            )
        copied = _ScopedDefaults(self._scope)
        memo[id(self)] = copied
        for key, value in self.items():
            copied[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return copied

    def __reduce__(self) -> tuple[Any, ...]:
        return (_ScopedDefaults, (self._scope, dict(self)))


class _CopiedOutsideTransforms(dict[str, Any]):
    """Metric state that ``copy.deepcopy`` copies outside every ``torch.func`` transform.

    Inside ``torch.func.functionalize`` PyTorch copies a tensor to arbitrary values. We wrap the
    state because ``__deepcopy__`` on the metric would also run for ``torch.compile(metric)``,
    which forwards it, and would bypass a subclass's own ``__reduce__``.
    """

    __slots__ = ("_state",)

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__(state)
        self._state = state

    @_isolated
    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        state = self._state
        pairs = zip(self.items(), state.items())
        if len(self) == len(state) and all(a is b and x is y for (a, x), (b, y) in pairs):
            return copy.deepcopy(state, memo)
        # A subclass edited our items in place, so we copy those. We leave the state alone,
        # because it may be the metric's own __dict__, and take only its type.
        if id(state) in memo:
            return memo[id(state)]
        empty = copy.copy(state)
        empty.clear()
        result = memo[id(state)] = copy.deepcopy(empty, memo)
        for key, value in self.items():
            result[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return result

    def __reduce__(self) -> tuple[Any, ...]:
        return OrderedDict, (dict(self),)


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
        previous["_defaults"] = metric._defaults.copy()
        self._previous = previous

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # An interrupt on entry to __exit__ abandons this context instead of
        # restoring; because restoration runs only here, later garbage
        # collection never writes the old snapshot over newer state.
        if exc_type is not None or self._always_restore:
            self._metric.__dict__.update(self._previous)
            torch.set_grad_enabled(self._grad_enabled)


@_compiler_disable
@_isolated
def _run_wrapped_compute(
    metric: "TwoFModel", synced: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Tensor:
    # A cached value makes a recomputation skip these operations. The totals carry no
    # derivative outside forward(), so selective checkpointing need not see them.
    modes = nullcontext() if metric._inside_forward else _outside_selective_checkpoint()
    with _cuda_device_guard(metric.sum_score.device), modes:
        # After a manual sync() the totals are global. The cached local mean must not
        # answer for them, and the global mean must not be cached for the local totals.
        manual_sync = metric._is_synced
        dist_sync = manual_sync or _distributed_sync_active(metric)
        if not dist_sync and (metric._computed is not None or not metric._to_sync):
            return synced(*args, **kwargs)
        # When distributed synchronization is active, bypass and do not retain
        # a local _computed cache so every rank enters the collective even after
        # uneven per-rank updates without reset().
        with metric._restore_on_error():
            if dist_sync:
                metric._computed = None
            should_unsync = metric._should_unsync
            try:
                if manual_sync:
                    # TorchMetrics would unsync as compute() returns, so a second
                    # compute() would silently give the local mean.
                    metric._should_unsync = False
                result = synced(*args, **kwargs)
            finally:
                metric._should_unsync = should_unsync
            if dist_sync:
                metric._computed = None
            return result


def _refuse_while_synced(metric: "TwoFModel", call: str) -> None:
    # unsync() restores the earlier local totals, so it would silently drop this change.
    if metric._is_synced:
        raise TorchMetricsUserError(
            f"The Metric shouldn't be synced when performing ``{call}``. "
            "HINT: Did you forget to call ``unsync``?"
        )


@_compiler_disable
@_isolated
def _run_wrapped_update(
    metric: "TwoFModel", counted: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    if not metric._enable_grad and _in_autograd_backward():
        return
    _refuse_while_synced(metric, "update")
    # A recomputation skips a direct update, and selective checkpointing hands saved
    # results to operations by their order. It must not see this call in either pass.
    # The update that carries the derivative runs in both passes. With dist_sync_on_step=True,
    # forward() first makes another that only accumulates and is skipped on recomputation.
    modes = nullcontext() if metric._enable_grad else _outside_selective_checkpoint()
    with _cuda_device_guard(metric.sum_score.device), modes, metric._restore_on_error():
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
    TorchMetrics' native sum reductions on ``sum_score`` and ``total``; every
    ``compute()`` call is a collective when distributed sync is active, so call
    it on all ranks every time. Accumulation in ``update``, ``forward``, and
    ``merge_state`` checks ``int64`` count addition and ``float64`` sum
    finiteness (raising ``OverflowError`` on overflow and ``ValueError`` on
    non-finite or negative batch sums/states) before mutating state. Backward
    recomputation under activation checkpointing skips persistent state
    accumulation in ``forward`` and ``update`` so each example is counted once.
    """

    full_state_update = False
    higher_is_better = True
    is_differentiable = True
    sum_score: Tensor
    total: Tensor
    # forward() calls that ranks must share under dist_sync_on_step=True. TorchMetrics
    # calls reset() inside forward(), so reset() must leave these alone. They are class
    # defaults so that metrics pickled by earlier releases have them.
    _forward_calls = 0
    _inside_forward = False
    _out_of_step = False

    @_isolated
    def __init__(
        self,
        fs: int = 48_000,
        *,
        channel_dim: int | None = None,
        chunk_frames: int = 16,
        **kwargs: Any,
    ) -> None:
        if _cannot_suspend_transforms():
            raise RuntimeError(
                f"torch2fmodel cannot suspend torch.func transforms with PyTorch {torch.__version__}; "
                "create TwoFModel metrics outside torch.func transforms"
            )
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
        self._scope_defaults()
        self._dtype = torch.float64
        # Defensive: torchmetrics already takes metric.device from the default device
        # here, and moves it with the metric on every later .to() call.
        self._device = self.sum_score.device
        self._recomputing_forward = False

    @_isolated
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

    def _scope_defaults(self) -> None:
        # Metrics pickled by old releases can lack some of these settings.
        settings = ("fs", "channel_dim", "chunk_frames", "sync_on_compute", "dist_sync_on_step")
        scope = (type(self), *(getattr(self, name, None) for name in settings))
        self._defaults = _ScopedDefaults(scope, self._defaults)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        # A subclass that builds its own state gets copies tied to an active grad or jvp.
        for values in (self.__dict__, self._defaults, self.__dict__.get("_cache") or {}):
            for name in (*self._defaults, "_computed", "_forward_cache"):
                if name in values:
                    values[name] = _unwrapped(values[name])
        # Metrics pickled by 0.9.4 or earlier have plain defaults.
        self._scope_defaults()

    # Compiled code must not trace either copy: before PyTorch 2.12 it can then lose a gradient.
    @_compiler_disable
    def __reduce_ex__(self, protocol: Any) -> Any:
        # clone(), copy.deepcopy() and a parent's copy all take the state from here.
        reduced = super().__reduce_ex__(protocol)
        if not (_transforms_active() and isinstance(reduced, tuple) and len(reduced) > 2):
            return reduced
        state = reduced[2]
        if isinstance(state, dict):
            state = _CopiedOutsideTransforms(state)
        elif type(state) is tuple:  # A class with __slots__ can return (__dict__, slots).
            state = tuple(_CopiedOutsideTransforms(part) if isinstance(part, dict) else part for part in state)
        return (*reduced[:2], state, *reduced[3:])

    @_compiler_disable
    @_isolated
    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return super().state_dict(*args, **kwargs)

    def _copy_state_dict(self) -> dict[str, Any]:
        # A snapshot must hold the current totals. Selective checkpointing would
        # otherwise answer a recomputation's clone with the forward pass's copy.
        # PyTorch 2.4.0 to 2.9.0 cannot compile a load if the device guard comes first.
        with _outside_selective_checkpoint(), _exit_inference(), _cuda_device_guard(self.sum_score.device):
            return super()._copy_state_dict()

    def _detach_state(self) -> None:
        with _outside_selective_checkpoint(), _cuda_device_guard(self.sum_score.device), _exit_inference():
            primal_sum = torch.autograd.forward_ad.unpack_dual(self.sum_score).primal
            self.sum_score = primal_sum.detach().clone()
            self.total = self.total.detach().clone()

    @_compiler_disable
    @_isolated
    def reset(self) -> None:
        # An interrupted reset must not leave a zero sum beside the old count.
        with _cuda_device_guard(self.sum_score.device), _exit_inference(), self._restore_on_error():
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
    @_isolated
    def forward(self, preds: Tensor, target: Tensor) -> Tensor:
        """Return the differentiable current batch mean and accumulate each example once."""
        # Count before any check can reject the batch, outside what an error restores.
        if self.dist_sync_on_step and _distributed_available(self):
            self._forward_calls += 1
        self._check_call_inputs(preds, target)
        recomputing = _in_autograd_backward()
        guard = _RestoreOnError(self, always_restore=True) if recomputing else self._restore_on_error()
        prev_recomputing = getattr(self, "_recomputing_forward", False)
        with _cuda_device_guard(self.sum_score.device), _autocast_disabled(self.sum_score.device), guard:
            try:
                self._recomputing_forward = recomputing
                self._inside_forward = True
                value = super().forward(preds, target)
            finally:
                self._inside_forward = False
                self._recomputing_forward = prev_recomputing
            if not recomputing:
                # Skipped on recomputation, so selective checkpointing must not see it.
                with _outside_selective_checkpoint():
                    # Detach the cached batch output and persistent state so dropping the
                    # returned tensor frees its backward graph, deepcopy/clone succeed, and
                    # forward-mode AD tangents never leak into sum_score or _forward_cache.
                    if isinstance(self._forward_cache, Tensor):
                        self._forward_cache = self._forward_cache.detach()
                    self._detach_state()
            return value

    @_compiler_disable
    @_isolated
    def sync(
        self,
        dist_sync_fn: Callable | None = None,
        process_group: Any = None,
        should_sync: bool = True,
        distributed_available: Callable | None = None,
    ) -> None:
        """Reject overflowing rank reductions and restore the local state on failure."""
        gather = gather_all_tensors if dist_sync_fn is None else dist_sync_fn
        counts = None

        # A custom dist_sync_fn brings its own transport, which we cannot use.
        unchecked = self.dist_sync_on_step and gather is gather_all_tensors

        def collect(value: Tensor, group: Any = None) -> list[Tensor]:
            nonlocal counts, unchecked
            if unchecked:  # TorchMetrics is about to synchronize the first state.
                unchecked = False
                self._check_ranks_in_step(value.device, group)
            gathered = gather(value, group=group)
            if value.dtype == torch.int64:
                counts = gathered
            return gathered

        with _cuda_device_guard(self.sum_score.device), self._restore_on_error():
            super().sync(collect, process_group, should_sync, distributed_available)
            if counts is None:  # TorchMetrics skipped synchronization.
                return
            # Finish both collectives before checking. A wrapped sum can be
            # positive again with three ranks, so add the counts as Python ints.
            totals = torch.stack(counts).tolist()
            if any(count < 0 for count in totals):
                raise ValueError("Expected non-negative 'total' counts during sync")
            if sum(totals) > _INT64_MAX:
                raise OverflowError("Accumulated 'total' overflows int64 during sync")
            if not math.isfinite(_scalar_float(self.sum_score)):
                raise OverflowError("Accumulated 'sum_score' overflows float64 during sync")

    def _check_ranks_in_step(self, device: torch.device, group: Any) -> None:
        """Raise on every rank once their calls differ. This is a collective."""
        # The call count alone would miss a rank that rejected a batch and went on to
        # compute() while the others are still in that forward().
        call = 2 * self._forward_calls + self._inside_forward
        extremes = torch.tensor([call, -call, self._out_of_step], device=device)
        dist.all_reduce(extremes, op=dist.ReduceOp.MAX, group=group)
        highest, negated_lowest, refused = extremes.tolist()
        # The calls can match again while still paired wrongly, so we keep refusing.
        self._out_of_step = bool(refused) or highest != -negated_lowest
        if self._out_of_step:
            raise RuntimeError(
                "Ranks are out of step: with dist_sync_on_step=True their forward() and compute() "
                "calls stopped matching. A rank probably rejected or skipped a batch, so we refuse "
                "to synchronize this metric again, even after reset(). Stop the run"
            )

    @_compiler_disable
    @_isolated
    def unsync(self, should_unsync: bool = True) -> None:
        """Return to the local totals, or stay synced if interrupted."""
        with _cuda_device_guard(self.sum_score.device), self._restore_on_error():
            super().unsync(should_unsync)

    def _restore_on_error(self) -> _RestoreOnError:
        return _RestoreOnError(self)

    def _canonicalize_state_tensor(
        self,
        key: str,
        value: Any,
        *,
        allow_promotion: bool,
        allow_autograd: bool,
        assign: bool,
    ) -> Tensor:
        verb = "load" if allow_promotion else "merge"
        noun = "loaded" if allow_promotion else "incoming"
        if not isinstance(value, Tensor):
            raise TypeError(
                f"Expected {noun} {key!r} state to be a torch.Tensor, got {type(value).__name__}"
            )
        if _is_functorch_wrapped(value):
            raise RuntimeError(f"Cannot {verb} functorch-wrapped tensor into {key!r} state")
        if value.is_nested or value.layout != torch.strided:
            # A nested tensor can report the strided layout, so we name it.
            kind = "a nested tensor" if value.is_nested else value.layout
            raise TypeError(
                f"Expected {noun} {key!r} state to be a dense torch.strided tensor, got {kind}"
            )
        if not allow_autograd:
            if torch.autograd.forward_ad.unpack_dual(value).tangent is not None:
                raise RuntimeError(f"Cannot {verb} forward-AD dual tensor into {key!r} state")
            if value.requires_grad:
                raise RuntimeError(f"Cannot {verb} grad-tracking tensor into {key!r} state")
        if value.shape != ():
            raise ValueError(
                f"Expected {noun} {key!r} state to be a 0-D scalar tensor, got shape {tuple(value.shape)}"
            )

        if key == "sum_score":
            if allow_promotion:
                if not value.is_floating_point():
                    raise TypeError(
                        f"Expected loaded 'sum_score' state to have a floating-point dtype, got {value.dtype}"
                    )
            elif value.dtype != torch.float64:
                raise TypeError(
                    f"Expected incoming 'sum_score' state to have dtype torch.float64, got {value.dtype}"
                )
            expected_dtype = torch.float64
        else:
            if allow_promotion:
                if value.dtype not in _INTEGER_STATE_DTYPES:
                    raise TypeError(
                        f"Expected loaded 'total' state to have an int64-compatible integer dtype, got {value.dtype}"
                    )
            elif value.dtype != torch.int64:
                raise TypeError(
                    f"Expected incoming 'total' state to have dtype torch.int64, got {value.dtype}"
                )
            expected_dtype = torch.int64

        current = getattr(self, key)
        if not assign and value.is_meta != current.is_meta:
            if allow_promotion:
                raise RuntimeError(
                    f"Cannot load {key!r} state across dataless meta device "
                    f"({current.device} <- {value.device}); pass assign=True to replace meta state"
                )
            raise RuntimeError(
                f"Cannot merge state {key!r} on {value.device} into TwoFModel on "
                f"{current.device}: dataless meta tensors cannot be transferred "
                f"across devices"
            )
        target_device = value.device if assign else current.device
        if target_device.type != "meta":
            _check_supported_device(target_device)

        with _cuda_device_guard(target_device), _exit_inference():
            if target_device.type == "meta":
                canonical = torch.empty((), dtype=expected_dtype, device="meta")
            else:
                primal = torch.autograd.forward_ad.unpack_dual(value).primal
                canonical = primal.detach().to(device=target_device, dtype=expected_dtype, copy=True)

        if not canonical.is_meta:
            if key == "sum_score":
                val = _scalar_float(canonical)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"Expected finite non-negative {noun} 'sum_score' state, got {val}"
                    )
            else:
                val_int = _scalar_int(canonical)
                if val_int < 0:
                    raise ValueError(
                        f"Expected non-negative {noun} 'total' state, got {val_int}"
                    )
        return canonical

    def _canonicalize_loaded_state(self, key: str, value: Any, *, assign: bool) -> Any:
        if key not in ("sum_score", "total"):
            return value
        # Preserve the historical checkpoint upgrade policy: promote narrower
        # floating-point (float16/bfloat16/float32) and <=32-bit integer dtypes
        # losslessly into float64/int64 while stripping AD tangents and grad flags.
        return self._canonicalize_state_tensor(
            key,
            value,
            allow_promotion=True,
            allow_autograd=True,
            assign=assign,
        )

    @_isolated
    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Atomically load metric state, restoring prior totals and cache on any error.

        Direct ``metric.load_state_dict(..., strict=True)`` failures (including
        unexpected or missing keys alongside valid replacement totals) roll back
        atomically. A rejected checkpoint value raises ``RuntimeError``, as other
        ``nn.Module`` load errors do. When loaded through an outer parent ``nn.Module.load_state_dict``,
        invalid ``TwoFModel`` entries still fail before mutating the metric, while
        PyTorch provides no cross-submodule rollback if a sibling fails later.
        """
        with _cuda_device_guard(self.sum_score.device), self._restore_on_error():
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # TorchMetrics 1.9 replaces state attributes directly with checkpoint tensors
    # without preserving float64/int64 dtypes, device placement, or invalidating
    # compute(). Nested modules also load through this hook.
    @_isolated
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
        sum_name = prefix + "sum_score"
        total_name = prefix + "total"
        canonical: dict[str, Any] = {}
        # As PyTorch does, report a bad checkpoint through error_msgs: load_state_dict()
        # then raises RuntimeError after loading the other modules. This metric keeps its totals.
        try:
            for key in self._defaults:
                name = prefix + key
                if name in state_dict:
                    canonical[name] = self._canonicalize_loaded_state(
                        key, state_dict[name], assign=assign
                    )

            if canonical:
                _refuse_while_synced(self, "load_state_dict")
                next_sum = canonical.get(sum_name, self.sum_score)
                next_total = canonical.get(total_name, self.total)
                if next_sum.device != next_total.device:
                    raise RuntimeError(
                        f"Loaded state_dict leaves 'sum_score' on {next_sum.device} and "
                        f"'total' on {next_total.device}"
                    )
                present_paired = [name for name in (sum_name, total_name) if name in canonical]
                if len(present_paired) == 1:
                    missing = [name for name in (sum_name, total_name) if name not in canonical]
                    raise ValueError(
                        f"Cannot load partial TwoFModel state_dict; expected both {sum_name!r} and "
                        f"{total_name!r} or neither, missing {', '.join(repr(k) for k in missing)}"
                    )
                if len(present_paired) == 2:
                    _validate_state_pair(next_sum, next_total, context="loaded")
        except (RuntimeError, TypeError, ValueError) as error:
            kind = type(error).__name__
            error_msgs.append(f"While loading the TwoFModel state at {prefix!r}: {kind}: {error}")
            return

        with self._restore_on_error():
            if canonical:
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
            if not canonical:
                for key in self._defaults:
                    if self._persistent.get(key, False):
                        missing_keys.append(prefix + key)
            target_device = self.sum_score.device
            self._dtype = self.sum_score.dtype
            self._device = target_device
            if (
                self._defaults["sum_score"].device != target_device
                or self._defaults["total"].device != target_device
            ):
                with _cuda_device_guard(target_device), _exit_inference():
                    self._defaults["sum_score"] = torch.zeros(
                        (), dtype=torch.float64, device=target_device
                    )
                    self._defaults["total"] = torch.zeros(
                        (), dtype=torch.int64, device=target_device
                    )

    def _normalize_merge_state(
        self, incoming_state: dict[str, Any] | Metric
    ) -> dict[str, Any] | Metric:
        if isinstance(incoming_state, Metric):
            if not isinstance(incoming_state, self.__class__):
                return incoming_state
            raw_state = incoming_state.metric_state
        elif isinstance(incoming_state, dict):
            raw_state = incoming_state
        else:
            return incoming_state

        missing = [key for key in self._defaults if key not in raw_state]
        if missing:
            raise ValueError(
                f"Expected state variable {missing[0]} to be present in incoming state {raw_state}"
            )

        normalized: dict[str, Any] = dict(raw_state)
        # A subclass's own states keep their dtypes for TorchMetrics to reduce.
        for key in ("sum_score", "total"):
            normalized[key] = self._canonicalize_state_tensor(
                key,
                raw_state[key],
                allow_promotion=False,
                allow_autograd=False,
                assign=False,
            )
        _validate_state_pair(
            normalized["sum_score"],
            normalized["total"],
            context="incoming",
        )
        return normalized

    def _reduce_states(self, incoming_state: dict[str, Any]) -> None:
        if getattr(self, "_recomputing_forward", False):
            return
        missing = [attr for attr in self._defaults if attr not in incoming_state]
        if missing:
            raise ValueError(
                f"Expected state variable {missing[0]} to be present in incoming state {incoming_state}"
            )
        inc_sum = incoming_state["sum_score"]
        inc_total = incoming_state["total"]
        if not isinstance(inc_sum, Tensor):
            raise TypeError(
                f"Expected incoming 'sum_score' state to be a torch.Tensor, got {type(inc_sum).__name__}"
            )
        if not isinstance(inc_total, Tensor):
            raise TypeError(
                f"Expected incoming 'total' state to be a torch.Tensor, got {type(inc_total).__name__}"
            )
        with _outside_selective_checkpoint():
            _check_state_addition(
                self.sum_score,
                self.total,
                inc_sum,
                inc_total,
                operation="state reduction",
            )
            super()._reduce_states(incoming_state)

    @_compiler_disable
    @_isolated
    def merge_state(self, incoming_state: dict[str, Any] | Metric) -> None:
        """Merge incoming running totals onto this metric's device without mutating the source."""
        _refuse_while_synced(self, "merge_state")
        # Validate and copy incoming canonical scalar totals onto the receiver's
        # device inside _restore_on_error so invalid inputs, overflow, missing
        # keys, cross-meta errors, or interrupts roll back atomically.
        if self.full_state_update or self.full_state_update is None or self.dist_sync_on_step:
            raise RuntimeError(
                "``merge_state`` is not supported for metrics with ``full_state_update=True`` or "
                "``dist_sync_on_step=True``. Please overwrite the merge_state method in the metric class."
            )
        with _cuda_device_guard(self.sum_score.device), self._restore_on_error():
            normalized = self._normalize_merge_state(incoming_state)
            self._computed = None
            super().merge_state(normalized)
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
            # The totals differ between a forward pass and its recomputation, so we
            # keep their checks out of sight of selective checkpointing.
            with _outside_selective_checkpoint():
                _check_state_addition(
                    self.sum_score,
                    self.total,
                    batch_sum,
                    count,
                    operation="update",
                )
            if self._enable_grad:
                # Forward call: preserve reverse/forward AD for batch compute() only.
                new_sum = (self.sum_score + batch_sum).to(self.sum_score)
                self.sum_score, self.total = new_sum, self.total + count
            else:
                # Strip reverse/forward AD and inference mode from persistent state.
                # Compute both replacements before changing either running total.
                with _exit_inference():
                    primal_batch = torch.autograd.forward_ad.unpack_dual(batch_sum).primal.detach()
                    new_sum = (self.sum_score.detach() + primal_batch).to(self.sum_score).clone()
                    new_total = (self.total.detach() + count).clone()
                self.sum_score, self.total = new_sum, new_total

    def compute(self) -> Tensor:
        """Return the example-weighted mean, or NaN when no examples have been observed."""
        with _cuda_device_guard(self.sum_score.device), _autocast_disabled(self.sum_score.device):
            return self.sum_score / self.total

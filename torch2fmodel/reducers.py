"""McGill Basic temporal reductions on ordered, retained frame precursors."""
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial, wraps
import math
import threading
from typing import Any, NamedTuple

import torch
from torch.autograd import forward_ad
from torch.utils._python_dispatch import _disable_current_modes, _len_torch_dispatch_stack

from ._compile import _compiler_disable


MODULATION_DELAY_FRAMES = 24  # ceil(0.5 seconds × 48000 Hz / 1024 samples)
# Matches PyTorch's Log10Backward0 literal (0x1.26bb1bbb55515p+1) so normal
# first-order gradients remain bit-identical to torch.log10 on main and 0.9.2.
_LN10 = 2.3025850929940455
_MIN_NORMAL = torch.finfo(torch.float64).tiny
_SUBNORMAL_GUARD = _MIN_NORMAL * (2.0 ** 53)


def _normalize_device(device) -> torch.device:
    target = torch.get_default_device() if device is None else torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    if target.type == "cpu" and target.index is not None:
        return torch.device("cpu")
    return target


def _cuda_device_guard(device: torch.device):
    """Switch to device for CUDA operations without changing ambient current_device."""
    if device.type == "cuda":
        return torch.cuda.device(device)
    return nullcontext()


# is_grads_batched=True and vectorize=True run PyTorch's legacy vmap. Without this helper,
# batched second derivatives would be silently wrong, so we refuse to import.
try:
    _is_legacy_batched = torch._C._functorch.is_legacy_batchedtensor
except AttributeError as error:
    raise ImportError(
        "torch2fmodel needs torch._C._functorch.is_legacy_batchedtensor for correct batched second "
        f"derivatives, and PyTorch {torch.__version__} does not have it; use another PyTorch version"
    ) from error


def _legacy_level(x: torch.Tensor) -> int:
    """Return the innermost legacy vmap level that batches x, or 0."""
    level = 0
    while _is_legacy_batched(x):
        if level == 64:  # PyTorch's kVmapNumLevels. A torch.func wrapper hides the batch from us.
            raise RuntimeError(
                "torch2fmodel cannot differentiate this batched gradient inside a torch.func transform; "
                "compute its rows one at a time, without is_grads_batched=True or vectorize=True"
            )
        level += 1
        # A tensor without this level gains a dimension of the size we pass, here 0.
        inside = torch._remove_batch_dim(x, level, 0, 0)
        if inside.size(0):
            x = inside
    return level


def _apply(function: type[torch.autograd.Function], *args: Any) -> Any:
    """Call Function.apply inside a backward or jvp, keeping its graph under legacy vmap.

    Function.apply does not see legacy vmap. It attaches its graph to the batched
    wrapper, where the next operation loses it: the value is right, but the next
    derivative silently vanishes. We apply the Function to the tensors inside the
    wrappers instead, with the batch as their first dimension, and wrap the results.
    """
    if _inside_functionalize():  # We score with the transforms suspended, so this is a backward pass.
        raise RuntimeError(
            "torch2fmodel cannot run a backward pass inside torch.func.functionalize, because PyTorch has "
            "no rule there for custom gradients; score inside it if you like, but call backward outside it"
        )
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    level = max(map(_legacy_level, tensors))
    if level == 0:
        return function.apply(*args)
    size = max(torch._remove_batch_dim(t, level, 0, 0).size(0) for t in tensors)
    outputs = _apply(function, *(
        torch._remove_batch_dim(a, level, size, 0) if isinstance(a, torch.Tensor) else a for a in args
    ))
    if isinstance(outputs, tuple):
        return tuple(None if t is None else torch._add_batch_dim(t, 0, level) for t in outputs)
    return torch._add_batch_dim(outputs, 0, level)


def _autocast_disabled(device: torch.device):
    """Disable autocast for CPU/CUDA without touching unsupported device types like meta."""
    if device.type in ("cpu", "cuda"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _check_supported_device(device: torch.device, *, cpu_only: bool = False) -> None:
    """Raise an actionable ValueError when a tensor resides on an unsupported device."""
    if device.type == "mps":
        raise ValueError(
            "torch2fmodel requires float64 on CPU or CUDA (MPS does not support float64); "
            "move inputs to CPU with .cpu() before scoring"
        )
    allowed = ("cpu",) if cpu_only else ("cpu", "cuda")
    if device.type not in allowed:
        if cpu_only:
            raise ValueError(
                f"torch2fmodel requires float64 on CPU (got unsupported device {device!s}); "
                "move inputs to CPU with .cpu() before scoring"
            )
        raise ValueError(
            f"torch2fmodel requires float64 on CPU or CUDA (got unsupported device {device!s}); "
            "move inputs to CPU with .cpu() before scoring"
        )


# If a release drops one of these private helpers, ordinary scoring still runs.
# Without them, our vmap refusal can be lost. PyTorch then refuses instead, at the first
# check that depends on the mapped samples. A call without such a check returns its answer.
_wrapped_by_functorch = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", lambda _: False)
_is_batched = getattr(torch._C._functorch, "is_batchedtensor", lambda _: False)
_get_unwrapped = getattr(torch._C._functorch, "get_unwrapped", lambda _: None)


def _is_functorch_wrapped(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and _wrapped_by_functorch(value)


def _reject_vmap(*values: Any) -> None:
    """Refuse waveforms mapped by torch.func.vmap, including under other transforms."""
    for value in values:
        while _is_functorch_wrapped(value):
            if _is_batched(value):
                raise RuntimeError(
                    "torch2fmodel does not support torch.func.vmap because scoring uses "
                    "data-dependent frame selection and detection thresholds; pass batched "
                    "waveforms directly to two_f_model or two_f_model_details instead"
                )
            value = _get_unwrapped(value)


def _outside_func_transforms() -> AbstractContextManager[Any]:
    """Suspend active ``torch.func`` transforms while we make tensors that outlive them.

    A transform wraps every tensor created inside it, even from unrelated inputs. Kept in
    metric state, such a wrapper later breaks pickling, ``deepcopy`` and ``.numpy()``. Kept
    in a table that later calls reuse, it breaks every later transform in the process.
    """
    peek = getattr(torch._C._functorch, "peek_interpreter_stack", None)
    if peek is None or peek() is None:
        return nullcontext()
    try:
        from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack
    except ImportError:
        return nullcontext()
    return temporarily_clear_interpreter_stack()


_transform_levels = getattr(torch._C._functorch, "get_interpreter_stack", lambda: None)


def _inside_functionalize() -> bool:
    """Return True where ``torch.func.functionalize`` is one of the active transforms."""
    # The compiler cannot trace the next line. This answers True only in code that it traces, unlike
    # is_compiling(), which non-strict torch.export also sets while we run eagerly. So a compiled read
    # of score_or_nan with gradients raises PyTorch's error inside functionalize. A question that the
    # compiler can trace fixes that read. But inside grad of functionalize it refuses a read of
    # details that the caller edited or built, which is right today.
    if torch.compiler.is_dynamo_compiling():
        return False
    return any(level.key().name == "Functionalize" for level in _transform_levels() or ())


def _outside_functionalize(fn):
    """Give plain waveforms inside ``torch.func.functionalize`` the same score as outside it.

    PyTorch has no functionalize rule for our custom gradients. We change no input, so
    nothing needs functionalizing, and no transform follows a plain tensor, so we suspend
    them all. We refuse wrapped waveforms.
    """

    @wraps(fn)
    def outside(*args: Any, **kwargs: Any) -> Any:
        if not _inside_functionalize():
            return fn(*args, **kwargs)
        values = (*args, *kwargs.values())
        # Once we suspend the transforms, any operation on a mapped tensor fails inside PyTorch.
        _reject_vmap(*values)
        if any(map(_is_functorch_wrapped, values)):
            raise RuntimeError(
                "torch2fmodel cannot score a tensor that torch.func.functionalize, or a transform with it, "
                "wraps, such as an argument of the functionalized function; use waveforms made outside it, because "
                "one made inside may be wrapped too, or score outside functionalize"
            )
        with _outside_func_transforms():
            return fn(*args, **kwargs)

    return outside


def _cannot_suspend_transforms() -> bool:
    """Return True inside a ``torch.func`` transform that this PyTorch cannot suspend."""
    peek = getattr(torch._C._functorch, "peek_interpreter_stack", None)
    if peek is None or peek() is None:
        return False
    try:
        from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack  # noqa: F401
    except ImportError:
        return True
    return False


def _uncached_under_transforms(cached):
    """Rebuild, without caching, a table that would hold a transform's wrappers."""
    build = cached.__wrapped__

    @wraps(build)
    def table(*args: Any) -> Any:
        return build(*args) if _cannot_suspend_transforms() else cached(*args)

    table.cache_info, table.cache_clear = cached.cache_info, cached.cache_clear
    return table


def _outside_dispatch_modes() -> AbstractContextManager[Any]:
    """Suspend active dispatch modes while we make tensors that outlive them.

    ``torch.export.draft_export`` scores under a fake-tensor mode. A table built there is
    fake, so later scores that reuse it are fake too.
    """
    if not (_len_torch_dispatch_stack() or torch._ops._len_torch_dispatch_stack_pre_dispatch()):
        return nullcontext()
    return _disable_current_modes()


# Leaves inference mode for the duration of a ``with`` block. This is the C++ guard,
# built by a C callable so no Python frame ever holds it: releasing it restores the
# caller's modes, and an interrupt releases it as it unwinds. An interrupt inside a
# Python wrapper such as torch.inference_mode leaves the guard referenced by the
# traceback, which would switch the thread back into inference mode after the
# caller's own block had ended. Outside inference mode it only puts back the grad
# mode it found.
_exit_inference = partial(torch._C._InferenceMode, False)


@contextmanager
def _building_table():
    """Leave dispatch modes, torch.func transforms and CPU autocast.

    Callers enter ``_exit_inference()`` first, in their own ``with`` statement: an
    interrupted generator stays suspended in the traceback and would keep a guard
    entered here alive.
    """
    with _outside_dispatch_modes(), _outside_func_transforms():
        with torch.amp.autocast(device_type="cpu", enabled=False):
            yield


class _CudaCacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int
    currsize: int


def _pin_tree(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.contiguous().pin_memory()
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(t.contiguous().pin_memory() for t in value))
    raise TypeError(f"Unsupported constant table type: {type(value).__name__}")


def _to_device_tree(value: Any, device: torch.device, *, non_blocking: bool = False) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=non_blocking)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(t.to(device=device, non_blocking=non_blocking) for t in value))
    raise TypeError(f"Unsupported constant table type: {type(value).__name__}")


class _CudaTableCache:
    """Thread-safe per-device CUDA constant-table cache compatible with CUDA graph capture."""

    def __init__(self, cpu_fn, *, maxsize: int = 16) -> None:
        self._cpu_fn = cpu_fn
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._cache: dict[tuple[Any, ...], Any] = {}
        self._pinned: dict[tuple[Any, ...], Any] = {}
        self._hits = 0
        self._misses = 0

    def __call__(self, *args: Any) -> Any:
        device = args[-1]
        # Capture records raw addresses. An eager cache hit can be evicted
        # before replay, so even warm captures need graph-owned storage.
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return self.transfer_capturing(*args)
        with self._lock:
            val = self._cache.get(args)
            if val is not None:
                self._hits += 1
                return val
        cpu_args = args[:-1]
        if _cannot_suspend_transforms():
            return _to_device_tree(self._cpu_fn(*cpu_args), device)
        with _exit_inference(), _building_table(), torch.cuda.device(device):
            cpu_val = self._cpu_fn(*cpu_args)
            with self._lock:
                pinned = self._pinned.get(cpu_args)
            if pinned is None:
                pinned = _pin_tree(cpu_val)
                with self._lock:
                    self._pinned.setdefault(cpu_args, pinned)
            stream = torch.cuda.default_stream(device)
            with torch.cuda.stream(stream):
                gpu_val = _to_device_tree(pinned, device, non_blocking=True)
            stream.synchronize()
        with self._lock:
            existing = self._cache.get(args)
            if existing is not None:
                self._hits += 1
                return existing
            if len(self._cache) >= self._maxsize:
                self._cache.pop(next(iter(self._cache)))
            self._cache[args] = gpu_val
            self._misses += 1
            return gpu_val

    def transfer_capturing(self, *args: Any) -> Any:
        """Copy into graph-pool memory on both warm and cold GPU caches.

        Requires a prior non-capturing CUDA call in this process so a pinned CPU
        copy is already staged; first-ever use during capture raises an explicit
        RuntimeError instructing callers to warm up on CUDA before capture.
        """
        device = args[-1]
        cpu_args = args[:-1]
        with self._lock:
            pinned = self._pinned.get(cpu_args)
        if pinned is not None:
            return _to_device_tree(pinned, device, non_blocking=True)
        raise RuntimeError(
            "torch2fmodel CUDA constant tables cannot be staged for the first time during "
            "CUDA graph capture; run one eager warmup call on CUDA before capturing a graph"
        )

    def cache_clear(self) -> None:
        """Clear resident GPU entries while retaining staged pinned CPU copies.

        Graphs replay from the retained pinned copies into their own memory.
        Neither this operation nor FIFO eviction releases those source buffers.
        """
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def cache_info(self) -> _CudaCacheInfo:
        with self._lock:
            return _CudaCacheInfo(self._hits, self._misses, self._maxsize, len(self._cache))


def _safe_ldexp(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Evaluate torch.ldexp on the operands' CUDA device.

    PyTorch's CUDA ldexp kernel can launch on the ambient current CUDA device
    instead of the tensor's device, producing zeros or illegal memory accesses
    when operating on a non-current GPU.
    """
    device = x.device if x.device.type == "cuda" else exp.device
    with _cuda_device_guard(device):
        return torch.ldexp(x, exp)


def _scale_pow2(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Multiply by 2**exp via detached normal float64 factors for exact, version-portable autograd."""
    with torch.no_grad():
        one = torch.ones_like(exp, dtype=x.dtype)
        abs_exp = exp.abs()
        split2 = abs_exp > 1020
        split3 = abs_exp > 2040
        e1 = torch.where(
            split3,
            torch.div(exp, 3, rounding_mode="trunc"),
            torch.where(split2, torch.div(exp, 2, rounding_mode="trunc"), exp),
        )
        rem = exp - e1
        e2 = torch.where(split3, torch.div(rem, 2, rounding_mode="trunc"), rem)
        e3 = rem - e2
        f1 = _safe_ldexp(one, e1)
        f2 = _safe_ldexp(one, e2)
        f3 = _safe_ldexp(one, e3)
    return ((x * f1) * f2) * f3


def _scale_pow2_safe(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Multiply x by 2**exp via same-sign normal float64 chunks without 0*inf=NaN.

    Six fixed chunks in [-1000, 1000] cover |exp| <= 6000 without depending on
    x's exponent, so derivatives with respect to zero or saturated inputs keep
    the exact 2**exp scale across forward, reverse, jvp, vmap, and functional.hvp.
    """
    with torch.no_grad():
        one = torch.ones_like(exp, dtype=x.dtype)
        rem = exp
        factors = []
        for _ in range(6):
            chunk = rem.clamp(-1000, 1000)
            factors.append(_safe_ldexp(one, chunk))
            rem = rem - chunk
    y = x
    for factor in factors:
        y = y * factor
    return y


def _row_normalize_pow2(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale t by a row-wise power of two so finite nonzero rows have max abs in [0.5, 1)."""
    with torch.no_grad():
        amax = t.abs().amax(dim=-1, keepdim=True)
        finite_pos = torch.isfinite(amax) & (amax > 0)
        _, exp = torch.frexp(torch.where(finite_pos, amax, 1.0))
        exp = torch.where(finite_pos, exp, 0)
    return _scale_pow2(t, -exp), exp


def _frexp_exp(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        finite_nz = torch.isfinite(x) & (x != 0)
        _, exp = torch.frexp(torch.where(finite_nz, x, 1.0))
        return torch.where(finite_nz, exp, 0)


def _weight_shift(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        amax_w = w.amax(dim=-1, keepdim=True)
        positive_w = amax_w > 0
        _, ew = torch.frexp(torch.where(positive_w, amax_w, 1.0))
        return torch.where(positive_w, 1 - ew, 0)


def _anchor_active_ref(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (pos, x_ref) anchoring active (w > 0) entries at the smaller-magnitude endpoint."""
    with torch.no_grad():
        x_d = x.detach()
        pos = w.detach() > 0
        has_pos = pos.any(dim=-1, keepdim=True)
        inf = torch.full_like(x_d, math.inf)
        x_min_act = torch.where(pos, x_d, inf).amin(dim=-1, keepdim=True)
        x_max_act = torch.where(pos, x_d, -inf).amax(dim=-1, keepdim=True)
        x_ref = torch.where(
            has_pos & (x_min_act >= 0),
            x_min_act,
            torch.where(has_pos & (x_max_act <= 0), x_max_act, 0.0),
        )
    return pos, x_ref


def _keep_unweighted(r_u: torch.Tensor, er: torch.Tensor, r: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Put back entries of r with zero weight. They add nothing to a weighted sum, except its derivative by w."""
    rest = _scale_pow2(r, -er)
    return torch.where(pos | ~torch.isfinite(rest), r_u, rest)


def _weighted_mean_shifted(
    x: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
    w_total_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x_ref, r, mean_r) where r = x - x_ref and mean_r = weighted_mean(r, w).

    Anchoring at the smaller-magnitude active endpoint (or 0.0 if active values
    span zero) makes active residuals identically zero on single-observation and
    constant-modulation slices, eliminating spurious 1-ULP rounding errors in
    x - weighted_mean(x, w).
    """
    pos, x_ref = _anchor_active_ref(x, w)
    r = x - x_ref
    r_active = torch.where(pos, r, 0.0)
    r_u, er = _row_normalize_pow2(r_active)
    r_u = _keep_unweighted(r_u, er, r, pos)
    mean_r_u = (r_u * w_s).cumsum(-1)[..., -1:] / w_total_s
    mean_r = _scale_pow2(mean_r_u, er)
    return x_ref, r, mean_r


def _weighted_mean_delta(
    x: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
    w_total_s: torch.Tensor,
) -> torch.Tensor:
    """Compute x - weighted_mean(x, w) without constant-slice rounding residuals."""
    _, r, mean_r = _weighted_mean_shifted(x, w, w_s, w_total_s)
    return r - mean_r


def _scaled_sum_pow2(
    a_m: torch.Tensor,
    a_e: torch.Tensor,
    b_m: torch.Tensor,
    b_e: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_m, common_e) representing a_m * 2**a_e + b_m * 2**b_e without premature overflow."""
    ea_m = _frexp_exp(a_m)
    eb_m = _frexp_exp(b_m)
    a_u = _scale_pow2(a_m, -ea_m)
    b_u = _scale_pow2(b_m, -eb_m)
    with torch.no_grad():
        ae = a_e + ea_m
        be = b_e + eb_m
        a_fin = torch.isfinite(a_u)
        b_fin = torch.isfinite(b_u)
        a_nz = a_fin & (a_u != 0)
        b_nz = b_fin & (b_u != 0)
        common_e = torch.where(
            a_nz & b_nz,
            torch.maximum(ae, be),
            torch.where(a_nz, ae, torch.where(b_nz, be, 0)),
        )
        # A zero term keeps its scale, because its derivative may not be zero.
        shift_a = torch.where(a_fin, (ae - common_e).clamp(-1100, 6000), 0)
        shift_b = torch.where(b_fin, (be - common_e).clamp(-1100, 6000), 0)
    a_scaled = torch.where(a_fin, _scale_pow2_safe(a_u, shift_a), a_u)
    b_scaled = torch.where(b_fin, _scale_pow2_safe(b_u, shift_b), b_u)
    return a_scaled + b_scaled, common_e


def _scaled_dot_pair(
    a: torch.Tensor,
    b_m: torch.Tensor,
    b_e: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (dot_u, e_dot) with dot_u * 2**e_dot == sum(a * b_m * 2**b_e, dim=-1, keepdim=True).

    Normalizes each product term before aligning to the row's maximum nonzero
    exponent so opposing large terms cancel cleanly before power-of-two rescaling
    and huge zero-multiplied entries never underflow active terms.
    """
    ea = _frexp_exp(a)
    eb = _frexp_exp(b_m)
    a_u = _scale_pow2(a, -ea)
    b_u = _scale_pow2(b_m, -eb)
    prod_u = a_u * b_u
    with torch.no_grad():
        e_term = ea + eb + b_e
        finite_prod = torch.isfinite(prod_u)
        nz = finite_prod & (prod_u != 0)
        has_nz = nz.any(dim=-1, keepdim=True)
        sentinel = torch.full_like(e_term, -100000)
        e_max = torch.where(has_nz, torch.where(nz, e_term, sentinel).amax(dim=-1, keepdim=True), 0)
        # A zero product keeps its scale, because its derivative may not be zero.
        rel_exp = torch.where(finite_prod, (e_term - e_max).clamp(-1100, 6000), 0)
    terms = torch.where(finite_prod, _scale_pow2_safe(prod_u, rel_exp), prod_u)
    dot_u = terms.cumsum(-1)[..., -1:]
    return dot_u, e_max


def _project_x_tangent(
    x: torch.Tensor,
    w: torch.Tensor,
    w_s_u: torch.Tensor,
    w_total_u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (num_m, num_e) representing w_total_u * r - sum(w_s_u * r) on anchored r = x - x_ref.

    Preserves exact zeros on constant active slices. Bitwise symmetry with
    _project_weight_tangent applies to one-hot basis directions with a linear
    upstream cotangent (dg is None) in the normal range.
    """
    pos, x_ref = _anchor_active_ref(x, w)
    r = x - x_ref
    r_active = torch.where(pos, r, 0.0)
    r_u, er = _row_normalize_pow2(r_active)
    r_u = _keep_unweighted(r_u, er, r, pos)
    sum_wr_u = (r_u * w_s_u).cumsum(-1)[..., -1:]
    er_el = _frexp_exp(r)
    r_el_u = _scale_pow2(r, -er_el)
    return _scaled_sum_pow2(w_total_u * r_el_u, er_el, -sum_wr_u, er)


def _project_weight_tangent(
    w_s_u: torch.Tensor,
    w_total_u: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (sum_v_u, ev, perp_m, perp_e) for weight tangent v.

    perp_m * 2**perp_e == w_total_u * v - w_s_u * sum(v), which vanishes
    identically whenever v is an exact power-of-two common-mode scaling of w.
    """
    v_u, ev = _row_normalize_pow2(v)
    sum_v_u = v_u.cumsum(-1)[..., -1:]
    ev_el = _frexp_exp(v)
    v_el_u = _scale_pow2(v, -ev_el)
    perp_m, perp_e = _scaled_sum_pow2(w_total_u * v_el_u, ev_el, -(w_s_u * sum_v_u), ev)
    return sum_v_u, ev, perp_m, perp_e


def _weighted_mean_jvp_dw(
    x: torch.Tensor,
    w: torch.Tensor,
    shift_w: torch.Tensor,
    w_s: torch.Tensor,
    w_total_s: torch.Tensor,
    dw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (dw_m, dw_e) representing the weight-tangent JVP contribution before final scaling."""
    w_total_u, ewt = _row_normalize_pow2(w_total_s)
    w_s_u = _scale_pow2(w_s, -ewt)
    eff_shift = shift_w - ewt
    delta = _weighted_mean_delta(x, w, w_s, w_total_s)
    _, _, perp_m, perp_e = _project_weight_tangent(w_s_u, w_total_u, dw)
    dot_u, e_dot = _scaled_dot_pair(delta, perp_m, perp_e)
    return (dot_u / w_total_u) / w_total_u, eff_shift + e_dot


def _keep_outer_forward_mode():
    """Turn forward mode back on inside a custom jvp.

    PyTorch turns it off while it calls the method. The operations inside would then
    silently lose the tangents of an enclosing torch.func.jvp or jacfwd. Pass the saved
    tensors through _primals too: we get their tangents of the current level as arguments.
    """
    return forward_ad._set_fwd_grad_enabled(True)


def _primals(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(forward_ad.unpack_dual(t).primal for t in tensors)


class _WeightedChannelMean(torch.autograd.Function):
    """Weighted mean over the last dimension for finite nonnegative weights ``w >= 0``.

    Preserves bit-exact unscaled ``(x * w).cumsum(-1) / w.cumsum(-1)`` forward
    values outside the underflowed regime, while using anchored residuals and
    normalized power-of-two scaling in forward-underflow, VJP, JVP, and HVP
    paths so subnormal weights and constant-modulation slices remain exact.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        with _cuda_device_guard(x.device):
            weighted = x * w
            weighted_totals = weighted.cumsum(-1)[..., -1]
            weight_totals = w.cumsum(-1)[..., -1]
            amax_w = w.amax(dim=-1, keepdim=True)
            positive_w = amax_w > 0
            _, ew = torch.frexp(torch.where(positive_w, amax_w, 1.0))
            shift_w = torch.where(positive_w, 1 - ew, 0)

            means = weighted_totals / weight_totals
            underflowed = (
                positive_w.squeeze(-1)
                & (amax_w.squeeze(-1) < 1.0)
                & (
                    (weight_totals < _MIN_NORMAL)
                    | (
                        (weighted_totals < _SUBNORMAL_GUARD)
                        & ((x > 0) & (w > 0) & (weighted < _MIN_NORMAL)).any(dim=-1)
                    )
                )
            )
            w_s = _scale_pow2(w, shift_w)
            w_total_s = w_s.cumsum(-1)[..., -1:]
            x_ref, _, mean_r = _weighted_mean_shifted(x, w, w_s, w_total_s)
            scaled_means = (x_ref + mean_r).squeeze(-1)
            return torch.where(underflowed, scaled_means, means)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, w = inputs
        with _cuda_device_guard(w.device):
            shift_w = _weight_shift(w)
        # Under vmap, PyTorch assumes that both lists hold the same tensors.
        ctx.save_for_backward(x, w, output, shift_w)
        ctx.save_for_forward(x, w, output, shift_w)

    @staticmethod
    def jvp(ctx, dx, dw):
        x, w, means, shift_w = ctx.saved_for_forward
        with _cuda_device_guard(x.device), _keep_outer_forward_mode():
            x, w = _primals(x, w)
            w_s = _scale_pow2(w, shift_w)
            w_total_s = w_s.cumsum(-1)[..., -1:]
            tangent = None
            if dx is not None:
                # A zero weight drops only a nonfinite dx. The product with a finite dx is zero,
                # but its derivative by that weight is not.
                dx_term = torch.where(
                    (w > 0) | (w_total_s == 0) | dx.isfinite(),
                    (w_s / w_total_s) * dx,
                    0.0,
                ).cumsum(-1)[..., -1]
                tangent = dx_term
            if dw is not None:
                dw_m, dw_e = _weighted_mean_jvp_dw(x, w, shift_w, w_s, w_total_s, dw)
                if tangent is None:
                    tangent = _scale_pow2_safe(dw_m, dw_e).squeeze(-1) + 0.0
                else:
                    dx_col = tangent.unsqueeze(-1)
                    edx = _frexp_exp(dx_col)
                    sum_m, sum_e = _scaled_sum_pow2(_scale_pow2(dx_col, -edx), edx, dw_m, dw_e)
                    tangent = _scale_pow2_safe(sum_m, sum_e).squeeze(-1) + 0.0
            return torch.zeros_like(means) if tangent is None else tangent

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad_out: torch.Tensor):
        x, w, _, shift_w = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad
        if not need_x and not need_w:
            return None, None
        with _cuda_device_guard(x.device):
            if not need_w:
                w_s = _scale_pow2(w, shift_w)
                w_total_s = w_s.cumsum(-1)[..., -1:]
                return grad_out.unsqueeze(-1) * (w_s / w_total_s), None
            return _apply(_WeightedChannelMeanBackward, grad_out, x, w, shift_w, need_x)


def _weighted_mean_bwd_jvp(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    shift_w: torch.Tensor,
    dg: torch.Tensor | None,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    need_x: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    w_s = _scale_pow2(w, shift_w)
    w_total_s = w_s.cumsum(-1)[..., -1:]
    w_total_u, ewt = _row_normalize_pow2(w_total_s)
    w_s_u = _scale_pow2(w_s, -ewt)
    eff_shift = shift_w - ewt
    p = w_s / w_total_s
    g_col = grad_out.unsqueeze(-1)
    g_u, eg = _row_normalize_pow2(g_col)
    delta = _weighted_mean_delta(x, w, w_s, w_total_s)
    ed = _frexp_exp(delta)
    delta_u = _scale_pow2(delta, -ed)

    dx_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    dw_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    if dg is not None:
        dg_col = dg.unsqueeze(-1)
        dg_u, edg = _row_normalize_pow2(dg_col)
        if need_x:
            dx_pair = (dg_u * p, edg)
        dw_pair = (dg_u * (delta_u / w_total_u), eff_shift + edg + ed)

    if dx is not None:
        xm_num, xm_exp = _project_x_tangent(dx, w, w_s_u, w_total_u)
        xm = g_u * ((xm_num / w_total_u) / w_total_u)
        xe = eff_shift + eg + xm_exp
        dw_pair = (xm, xe) if dw_pair is None else _scaled_sum_pow2(dw_pair[0], dw_pair[1], xm, xe)

    if dw is not None:
        sum_dw_u, edw, perp_m, perp_e = _project_weight_tangent(w_s_u, w_total_u, dw)
        if need_x:
            gxm = g_u * ((perp_m / w_total_u) / w_total_u)
            gxe = eff_shift + eg + perp_e
            dx_pair = (gxm, gxe) if dx_pair is None else _scaled_sum_pow2(dx_pair[0], dx_pair[1], gxm, gxe)

        edw_el = _frexp_exp(dw)
        dw_el_u = _scale_pow2(dw, -edw_el)
        dot_u, e_dot = _scaled_dot_pair(delta, dw_el_u, edw_el)
        num_m, num_e = _scaled_sum_pow2(
            dot_u,
            e_dot,
            delta_u * sum_dw_u,
            ed + edw,
        )
        wm = (-g_u) * (num_m / (w_total_u * w_total_u))
        we = 2 * eff_shift + eg + num_e
        dw_pair = (wm, we) if dw_pair is None else _scaled_sum_pow2(dw_pair[0], dw_pair[1], wm, we)

    dgrad_x = (
        (_scale_pow2_safe(dx_pair[0], dx_pair[1]) + 0.0 if dx_pair is not None else torch.zeros_like(x))
        if need_x
        else None
    )
    dgrad_w = _scale_pow2_safe(dw_pair[0], dw_pair[1]) + 0.0 if dw_pair is not None else torch.zeros_like(w)
    return dgrad_x, dgrad_w


def _weighted_mean_bwd_vjp(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    shift_w: torch.Tensor,
    gg_x: torch.Tensor | None,
    gg_w: torch.Tensor | None,
    need_g: bool,
    need_x: bool,
    need_w: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    w_s = _scale_pow2(w, shift_w)
    w_total_s = w_s.cumsum(-1)[..., -1:]
    w_total_u, ewt = _row_normalize_pow2(w_total_s)
    w_s_u = _scale_pow2(w_s, -ewt)
    eff_shift = shift_w - ewt
    g_col = grad_out.unsqueeze(-1)
    g_u, eg = _row_normalize_pow2(g_col)
    delta = _weighted_mean_delta(x, w, w_s, w_total_s)
    ed = _frexp_exp(delta)
    delta_u = _scale_pow2(delta, -ed)

    dg_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    d_x = None
    dw_pair: tuple[torch.Tensor, torch.Tensor] | None = None

    if gg_x is not None:
        if need_g:
            a_ref, _, mean_ra = _weighted_mean_shifted(gg_x, w, w_s, w_total_s)
            mean_a = a_ref + mean_ra
            ema = _frexp_exp(mean_a)
            dg_pair = (_scale_pow2(mean_a, -ema), ema)
        if need_w:
            xm_num, xm_exp = _project_x_tangent(gg_x, w, w_s_u, w_total_u)
            dw_pair = (g_u * ((xm_num / w_total_u) / w_total_u), eff_shift + eg + xm_exp)

    if gg_w is not None:
        sum_b_u, eb, perp_m, perp_e = _project_weight_tangent(w_s_u, w_total_u, gg_w)
        if need_g:
            dot_perp_u, e_dot_perp = _scaled_dot_pair(delta, perp_m, perp_e)
            dgm = (dot_perp_u / w_total_u) / w_total_u
            dge = eff_shift + e_dot_perp
            dg_pair = (dgm, dge) if dg_pair is None else _scaled_sum_pow2(dg_pair[0], dg_pair[1], dgm, dge)
        if need_x:
            d_x = _scale_pow2_safe(
                g_u * ((perp_m / w_total_u) / w_total_u),
                eff_shift + eg + perp_e,
            ) + 0.0
        if need_w:
            eb_el = _frexp_exp(gg_w)
            b_el_u = _scale_pow2(gg_w, -eb_el)
            dot_u, e_dot = _scaled_dot_pair(delta, b_el_u, eb_el)
            num_m, num_e = _scaled_sum_pow2(
                dot_u,
                e_dot,
                delta_u * sum_b_u,
                ed + eb,
            )
            wm = (-g_u) * (num_m / (w_total_u * w_total_u))
            we = 2 * eff_shift + eg + num_e
            dw_pair = (wm, we) if dw_pair is None else _scaled_sum_pow2(dw_pair[0], dw_pair[1], wm, we)

    d_grad_out = _scale_pow2_safe(dg_pair[0], dg_pair[1]).squeeze(-1) + 0.0 if dg_pair is not None else None
    d_w = _scale_pow2_safe(dw_pair[0], dw_pair[1]) + 0.0 if dw_pair is not None else None
    return d_grad_out, d_x, d_w


def _weighted_mean_vjp_vjp(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    shift_w: torch.Tensor,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    v_g: torch.Tensor | None,
    c: torch.Tensor | None,
    d: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the gradient by (grad_out, x, w) of v_g * first + grad_out * second.

    first is the derivative of the mean m along (a, b), and second its second derivative
    along (a, b) and (c, d), for steps in (x, w). A third derivative needs this. Both follow
    from differentiating m * sum(w) = sum(x * w).
    """
    def total(t):
        return t.cumsum(-1)[..., -1:]

    a, b, c, d = (torch.zeros_like(x) if t is None else t for t in (a, b, c, d))
    b, d, w_s = (_scale_pow2(t, shift_w) for t in (b, d, w))  # The mean ignores the scale of w.
    g = grad_out.unsqueeze(-1)
    v = torch.zeros_like(g) if v_g is None else v_g.unsqueeze(-1)
    w_total, b_total, d_total = total(w_s), total(b), total(d)
    p = w_s / w_total
    slope = _weighted_mean_delta(x, w, w_s, w_total) / w_total  # The derivative of m by w.
    first_ab, first_cd = total(a * p) + total(b * slope), total(c * p) + total(d * slope)
    second = (total(a * d + c * b) - first_ab * d_total - first_cd * b_total) / w_total
    # The derivatives of first_ab and first_cd by x, then by w.
    ab_x, cd_x = (b - p * b_total) / w_total, (d - p * d_total) / w_total
    ab_w = (a - first_ab - slope * b_total) / w_total
    cd_w = (c - first_cd - slope * d_total) / w_total
    by_x = v * ab_x - g * (ab_x * d_total + cd_x * b_total) / w_total
    by_w = v * ab_w - g * (second + ab_w * d_total + cd_w * b_total) / w_total
    return second.squeeze(-1), by_x, _scale_pow2(by_w, shift_w)


class _WeightedChannelMeanVjp(torch.autograd.Function):
    """Linear second-backward map of _WeightedChannelMean with normalized adjoint.

    Differentiates with respect to (gg_x, gg_w) via the exact JVP transpose so
    torch.autograd.functional.hvp normalizes cotangents before power-of-two
    rescaling and avoids (+inf)-(+inf)=NaN on subnormal weights.
    """

    @staticmethod
    def forward(
        gg_x: torch.Tensor | None,
        gg_w: torch.Tensor | None,
        grad_out: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        shift_w: torch.Tensor,
        need_g: bool,
        need_x: bool,
        need_w: bool,
    ):
        with _cuda_device_guard(x.device):
            return _weighted_mean_bwd_vjp(
                grad_out, x, w, shift_w, gg_x, gg_w, need_g, need_x, need_w
            )

    @staticmethod
    def setup_context(ctx, inputs, output):
        gg_x, gg_w, grad_out, x, w, shift_w, *_ = inputs
        ctx.has_gg_x = gg_x is not None
        ctx.has_gg_w = gg_w is not None
        ctx.save_for_backward(grad_out, x, w, shift_w, gg_x, gg_w)

    @staticmethod
    def vmap(info, in_dims, gg_x, gg_w, grad_out, x, w, shift_w, need_g, need_x, need_w):
        b = info.batch_size

        def _align(t, d):
            if t is None:
                return None
            aligned = t.unsqueeze(0) if d is None else t.movedim(d, 0)
            return aligned.expand(b, *aligned.shape[1:])

        dg, dx, dw = _WeightedChannelMeanVjp.apply(
            _align(gg_x, in_dims[0]),
            _align(gg_w, in_dims[1]),
            _align(grad_out, in_dims[2]),
            _align(x, in_dims[3]),
            _align(w, in_dims[4]),
            _align(shift_w, in_dims[5]),
            need_g,
            need_x,
            need_w,
        )
        return (dg, dx, dw), (0 if need_g else None, 0 if need_x else None, 0 if need_w else None)

    @staticmethod
    @_compiler_disable
    def backward(ctx, v_g: torch.Tensor | None, v_x: torch.Tensor | None, v_w: torch.Tensor | None):
        grad_out, x, w, shift_w, gg_x, gg_w = ctx.saved_tensors
        need_gg_x = ctx.has_gg_x and ctx.needs_input_grad[0]
        need_gg_w = ctx.has_gg_w and ctx.needs_input_grad[1]
        need_points = ctx.needs_input_grad[2:5]
        d_gg_x = d_gg_w = None
        d_points = [None, None, None]
        with _cuda_device_guard(x.device):
            if need_gg_x or need_gg_w:
                d_gg_x, d_gg_w = _weighted_mean_bwd_jvp(
                    grad_out, x, w, shift_w, v_g, v_x, v_w, need_x=need_gg_x
                )
            if any(need_points):
                points = _weighted_mean_vjp_vjp(grad_out, x, w, shift_w, gg_x, gg_w, v_g, v_x, v_w)
                d_points = [d if need else None for d, need in zip(points, need_points, strict=True)]
        return (
            d_gg_x if need_gg_x else None,
            d_gg_w if need_gg_w else None,
            *d_points,
            None,
            None,
            None,
            None,
        )


class _WeightedChannelMeanBackward(torch.autograd.Function):
    """Differentiable backward of _WeightedChannelMean without 2^shift_w cotangent overflow."""

    @staticmethod
    def forward(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        shift_w: torch.Tensor,
        need_x: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        with _cuda_device_guard(x.device):
            w_s = _scale_pow2(w, shift_w)
            w_total_s = w_s.cumsum(-1)[..., -1:]
            w_total_u, ewt = _row_normalize_pow2(w_total_s)
            eff_shift = shift_w - ewt
            grad_col = grad_out.unsqueeze(-1)
            grad_x = grad_col * (w_s / w_total_s) if need_x else None
            g_u, eg = _row_normalize_pow2(grad_col)
            delta = _weighted_mean_delta(x, w, w_s, w_total_s)
            ed = _frexp_exp(delta)
            delta_u = _scale_pow2(delta, -ed)
            grad_w = _scale_pow2_safe(g_u * (delta_u / w_total_u), eff_shift + eg + ed) + 0.0
            return grad_x, grad_w

    @staticmethod
    def setup_context(ctx, inputs, output):
        grad_out, x, w, shift_w, need_x = inputs
        ctx.need_x = need_x
        ctx.save_for_backward(grad_out, x, w, shift_w)
        ctx.save_for_forward(grad_out, x, w, shift_w)

    @staticmethod
    def vmap(info, in_dims, grad_out, x, w, shift_w, need_x=True):
        b = info.batch_size

        def _align(t, d):
            aligned = t.unsqueeze(0) if d is None else t.movedim(d, 0)
            return aligned.expand(b, *aligned.shape[1:])

        g = _align(grad_out, in_dims[0])
        xb = _align(x, in_dims[1])
        wb = _align(w, in_dims[2])
        sb = _align(shift_w, in_dims[3])
        gx, gw = _WeightedChannelMeanBackward.apply(g, xb, wb, sb, need_x)
        return (gx, gw), (0 if need_x else None, 0)

    @staticmethod
    def jvp(ctx, dg, dx, dw, dshift, dneed_x):
        grad_out, x, w, shift_w = ctx.saved_for_forward
        with _cuda_device_guard(x.device), _keep_outer_forward_mode():
            grad_out, x, w = _primals(grad_out, x, w)
            return _weighted_mean_bwd_jvp(
                grad_out, x, w, shift_w, dg, dx, dw, need_x=ctx.need_x
            )

    @staticmethod
    @_compiler_disable
    def backward(ctx, gg_x: torch.Tensor | None, gg_w: torch.Tensor | None):
        grad_out, x, w, shift_w = ctx.saved_tensors
        need_g, need_x, need_w = ctx.needs_input_grad[:3]
        with _cuda_device_guard(x.device):
            d_grad_out, d_x, d_w = _apply(
                _WeightedChannelMeanVjp, gg_x, gg_w, grad_out, x, w, shift_w, need_g, need_x, need_w
            )
        return d_grad_out, d_x, d_w, None, None


def _check(x: torch.Tensor, name: str, rank: int) -> None:
    if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.is_nested or x.dtype != torch.float64:
        raise TypeError(f"{name} must be a dense float64 tensor")
    if x.device.type != "cpu" or x.ndim != rank:
        raise ValueError(f"{name} must be a rank-{rank} CPU tensor")
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError(f"{name} must contain finite nonnegative values")


def avg_mod_diff_1b(modulation: torch.Tensor, weights: torch.Tensor, *,
                    warmup_frames: int) -> torch.Tensor:
    """Reduce Mt1B and Wt of shape [1 or 2 channels, retained frames].

    warmup_frames is McGill's Nwup argument, measured in 1024-sample hops at
    48 kHz. Frame zero here is the first retained frame. An empty eligible
    interval gives zero; a channel with eligible frames but zero total weight
    yields NaN, as in the historical routine.

    Each eligible product, each channel's sums in chronological order and the
    sum of the two channel means, taken before the arithmetic mean halves it,
    must fit in float64. A ValueError for overflow in either channel takes
    precedence over the NaN of a zero-weight channel.
    """
    _check(modulation, "modulation", 2)
    _check(weights, "weights", 2)
    if weights.shape != modulation.shape or modulation.size(0) not in (1, 2):
        raise ValueError("Expected matching mono or stereo channel-by-frame tensors")
    if type(warmup_frames) is not int or warmup_frames < 0:
        raise ValueError("warmup_frames must be a nonnegative integer")
    with torch.amp.autocast(device_type="cpu", enabled=False):
        delay = max(0, MODULATION_DELAY_FRAMES - warmup_frames)
        x = modulation[:, delay:]
        w = weights[:, delay:]
        if x.size(1) == 0:
            return (x * w).sum()
        # The terms are nonnegative, so a product or prefix overflow persists
        # in its final sum. Check both totals before they can hide one another.
        with torch.no_grad():
            weighted_totals = (x * w).cumsum(1)[:, -1]
            weight_totals = w.cumsum(1)[:, -1]
        if not (torch.isfinite(weighted_totals) & torch.isfinite(weight_totals)).all():
            raise ValueError("Weighted modulation or accumulated weight exceeds the float64 range")
        channel_means = _WeightedChannelMean.apply(x, w)
        average = channel_means.mean()
        if channel_means.isinf().any() or average.isinf():
            raise ValueError("Modulation mean exceeds the float64 range")
        return average


def _scaled_log10_d1(a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Evaluate a / (t * ln(10)) for finite t > 0 without intermediate overflow or 0*inf=NaN."""
    ea = _frexp_exp(a)
    et = _frexp_exp(t)
    a_u = _scale_pow2(a, -ea)
    t_u = _scale_pow2(t, -et)
    return _scale_pow2_safe(a_u / (t_u * _LN10), ea - et)


def _scaled_log10_d2(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Evaluate -(a * b) / (t^2 * ln(10)) for finite t > 0 without intermediate overflow or 0*inf=NaN."""
    ea = _frexp_exp(a)
    eb = _frexp_exp(b)
    et = _frexp_exp(t)
    a_u = _scale_pow2(a, -ea)
    b_u = _scale_pow2(b, -eb)
    t_u = _scale_pow2(t, -et)
    mantissa = (-(a_u * b_u)) / ((t_u * t_u) * _LN10)
    return _scale_pow2_safe(mantissa, ea + eb - 2 * et) + 0.0


def _scaled_log10_d3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Evaluate 2 * (a * b * c) / (t^3 * ln(10)) for finite t > 0 without intermediate overflow or 0*inf=NaN."""
    ea, eb, ec, et = map(_frexp_exp, (a, b, c, t))
    a_u, b_u, c_u, t_u = (_scale_pow2(x, -e) for x, e in ((a, ea), (b, eb), (c, ec), (t, et)))
    mantissa = 2 * (a_u * b_u * c_u) / ((t_u * t_u * t_u) * _LN10)
    return _scale_pow2_safe(mantissa, ea + eb + ec - 3 * et) + 0.0


class _SafeLog10MeanVjp(torch.autograd.Function):
    """Linear second-backward map of _SafeLog10Mean with normalized adjoint.

    Differentiates with respect to gg_t via the exact JVP transpose so
    torch.autograd.functional.hvp normalizes cotangents before power-of-two
    rescaling and avoids (+inf) * 0 = NaN on small normal and subnormal totals.
    """

    @staticmethod
    def forward(
        gg_t: torch.Tensor,
        grad_out: torch.Tensor,
        total: torch.Tensor,
        need_g: bool,
        need_t: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        with _cuda_device_guard(total.device):
            d_grad_out = _scaled_log10_d1(gg_t, total) if need_g else None
            d_total = _scaled_log10_d2(grad_out, gg_t, total) if need_t else None
            return d_grad_out, d_total

    @staticmethod
    def setup_context(ctx, inputs, output):
        gg_t, grad_out, total, _need_g, _need_t = inputs
        ctx.save_for_backward(gg_t, grad_out, total)

    @staticmethod
    def vmap(info, in_dims, gg_t, grad_out, total, need_g, need_t):
        b = info.batch_size

        def _align(x, d):
            aligned = x.unsqueeze(0) if d is None else x.movedim(d, 0)
            return aligned.expand(b, *aligned.shape[1:])

        dg, dt = _SafeLog10MeanVjp.apply(
            _align(gg_t, in_dims[0]),
            _align(grad_out, in_dims[1]),
            _align(total, in_dims[2]),
            need_g,
            need_t,
        )
        return (dg, dt), (0 if need_g else None, 0 if need_t else None)

    @staticmethod
    @_compiler_disable
    def backward(ctx, v_g: torch.Tensor | None, v_t: torch.Tensor | None):
        gg_t, grad_out, total = ctx.saved_tensors
        need_gg, need_g, need_t = ctx.needs_input_grad[:3]
        with _cuda_device_guard(total.device):
            d_gg_t = d_grad_out = d_total = None
            if need_gg:
                if v_g is not None:
                    d_gg_t = _scaled_log10_d1(v_g, total)
                if v_t is not None:
                    t_term = _scaled_log10_d2(grad_out, v_t, total)
                    d_gg_t = t_term if d_gg_t is None else d_gg_t + t_term
                if d_gg_t is None:
                    d_gg_t = torch.zeros_like(total)
            # A third derivative also needs the gradient by grad_out and total.
            if need_g and v_t is not None:
                d_grad_out = _scaled_log10_d2(gg_t, v_t, total)
            if need_t:
                if v_g is not None:
                    d_total = _scaled_log10_d2(gg_t, v_g, total)
                if v_t is not None:
                    t_term = _scaled_log10_d3(grad_out, gg_t, v_t, total)
                    d_total = t_term if d_total is None else d_total + t_term
            return d_gg_t, d_grad_out, d_total, None, None


class _SafeLog10MeanBackward(torch.autograd.Function):
    """Differentiable first derivative of _SafeLog10Mean: grad_out / (total * ln(10)).

    Works across reverse, forward, jvp, hessian, vmap, and torch.autograd.functional.hvp.
    """

    @staticmethod
    def forward(grad_out: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
        with _cuda_device_guard(total.device):
            return _scaled_log10_d1(grad_out, total)

    @staticmethod
    def setup_context(ctx, inputs, output):
        grad_out, total = inputs
        ctx.save_for_backward(grad_out, total)
        ctx.save_for_forward(grad_out, total)

    @staticmethod
    def vmap(info, in_dims, grad_out, total):
        b = info.batch_size

        def _align(x, d):
            aligned = x.unsqueeze(0) if d is None else x.movedim(d, 0)
            return aligned.expand(b, *aligned.shape[1:])

        g = _align(grad_out, in_dims[0])
        t = _align(total, in_dims[1])
        return _SafeLog10MeanBackward.apply(g, t), 0

    @staticmethod
    def jvp(ctx, dg, dt):
        grad_out, total = ctx.saved_for_forward
        with _cuda_device_guard(total.device), _keep_outer_forward_mode():
            grad_out, total = _primals(grad_out, total)
            tangent = None
            if dg is not None:
                tangent = _scaled_log10_d1(dg, total)
            if dt is not None:
                t_term = _scaled_log10_d2(grad_out, dt, total)
                tangent = t_term if tangent is None else tangent + t_term
            return torch.zeros_like(total) if tangent is None else tangent

    @staticmethod
    @_compiler_disable
    def backward(ctx, gg_t: torch.Tensor | None):
        grad_out, total = ctx.saved_tensors
        need_g, need_t = ctx.needs_input_grad
        if gg_t is None or (not need_g and not need_t):
            return None, None
        with _cuda_device_guard(total.device):
            return _apply(_SafeLog10MeanVjp, gg_t, grad_out, total, need_g, need_t)


class _SafeLog10Mean(torch.autograd.Function):
    """Evaluate log10(mean) bit-identically with scaled 1st/2nd derivatives in total."""

    generate_vmap_rule = True

    @staticmethod
    def forward(total: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        with _cuda_device_guard(mean.device):
            # The added term is zero. torch.export.draft_export keeps these operations and
            # drops our backward, so they must carry the derivatives by total themselves.
            frozen = total.detach()
            return torch.log10(mean + (total - frozen) * (mean / frozen))

    @staticmethod
    def setup_context(ctx, inputs, output):
        total, _mean = inputs
        ctx.save_for_backward(total)
        ctx.save_for_forward(total)

    @staticmethod
    def jvp(ctx, dtotal, dmean):
        (total,) = ctx.saved_for_forward
        with _cuda_device_guard(total.device):
            if dtotal is None:
                return torch.zeros_like(total)
            return _apply(_SafeLog10MeanBackward, dtotal, total)

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad_out: torch.Tensor):
        (total,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        with _cuda_device_guard(total.device):
            return _apply(_SafeLog10MeanBackward, grad_out, total), None


def adb_b(probability: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """Reduce pooled Pc and Qc on every retained frame in chronological order.

    ADB uses its own strict probability threshold and no modulation delay.
    On a fixed detected mask the positive-mean branch differentiates through
    its steps. The discrete predicate supplies no gradient to probability.
    The chronological sum of the detected steps must fit in float64, and the
    mean of a positive sum must not round to zero.
    """
    _check(probability, "probability", 1)
    _check(steps, "steps", 1)
    if probability.shape != steps.shape or (probability > 1).any():
        raise ValueError("Expected aligned frame vectors and probabilities in [0, 1]")
    with torch.amp.autocast(device_type="cpu", enabled=False):
        detected_steps = steps[probability > 0.5]
        if detected_steps.numel() == 0:
            return detected_steps.sum()
        total = detected_steps.cumsum(0)[-1]
        if not total.isfinite():
            raise ValueError("Accumulated detected steps exceed the float64 range")
        if total == 0:
            return total * 0.0 - 0.5
        count = detected_steps.numel()
        mean = total.detach() / count
        if mean == 0:
            raise ValueError("Positive mean of detected steps underflows float64")
        return _SafeLog10Mean.apply(total, mean)

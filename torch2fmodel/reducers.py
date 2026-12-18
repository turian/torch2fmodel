"""McGill Basic temporal reductions on ordered, retained frame precursors."""
from contextlib import nullcontext
import threading
from typing import Any, NamedTuple

import torch


MODULATION_DELAY_FRAMES = 24  # ceil(0.5 seconds × 48000 Hz / 1024 samples)
# Matches PyTorch's Log10Backward0 literal (0x1.26bb1bbb55515p+1) so normal
# first-order gradients remain bit-identical to torch.log10 on main and 0.9.2.
_LN10 = 2.3025850929940455
_MIN_NORMAL = torch.finfo(torch.float64).tiny
_SUBNORMAL_GUARD = _MIN_NORMAL * (2.0 ** 53)


def _cuda_device_guard(device: torch.device):
    """Switch to device for CUDA operations without changing ambient current_device."""
    if device.type == "cuda":
        return torch.cuda.device(device)
    return nullcontext()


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

    def peek(self, *args: Any) -> Any:
        with self._lock:
            val = self._cache.get(args)
            if val is not None:
                self._hits += 1
            return val

    def __call__(self, *args: Any) -> Any:
        with self._lock:
            val = self._cache.get(args)
            if val is not None:
                self._hits += 1
                return val
        device = args[-1]
        cpu_args = args[:-1]
        exit_inference = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
        with exit_inference, torch.no_grad(), torch.cuda.device(device):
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
        """Copy into graph-pool memory on a cold-cache miss during CUDA graph capture.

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

        A cached constant table returned via peek() must outlive any captured CUDA
        graph referencing it; avoid clearing the cache while captured graphs remain
        live for replay.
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


def _weight_shift(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        amax_w = w.amax(dim=-1, keepdim=True)
        positive_w = amax_w > 0
        _, ew = torch.frexp(torch.where(positive_w, amax_w, 1.0))
        return torch.where(positive_w, 1 - ew, 0)


class _WeightedChannelMean(torch.autograd.Function):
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
            w_total_s = w_s.cumsum(-1)[..., -1]
            x_active = torch.where(w > 0, x, 0.0)
            amax_x = x_active.amax(dim=-1, keepdim=True)
            positive_x = amax_x > 0
            _, ex = torch.frexp(torch.where(positive_x, amax_x, 1.0))
            shift_x = torch.where(positive_x, -ex, 0)
            x_s = _scale_pow2(x_active, shift_x)
            scaled_means = _scale_pow2(
                (x_s * w_s).cumsum(-1)[..., -1] / w_total_s,
                -shift_x.squeeze(-1),
            )
            scaled_means = torch.where(positive_x.squeeze(-1), scaled_means, 0.0)
            return torch.where(underflowed, scaled_means, means)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, w = inputs
        with _cuda_device_guard(w.device):
            shift_w = _weight_shift(w)
        ctx.save_for_backward(x, w, output, shift_w)
        ctx.save_for_forward(x, w, output, shift_w)

    @staticmethod
    def jvp(ctx, dx, dw):
        x, w, means, shift_w = ctx.saved_for_forward
        with _cuda_device_guard(x.device):
            w_s = _scale_pow2(w, shift_w)
            w_total_s = w_s.cumsum(-1)[..., -1:]
            tangent = None
            if dx is not None:
                dx_term = torch.where(
                    (w > 0) | (w_total_s == 0),
                    (w_s / w_total_s) * dx,
                    0.0,
                ).cumsum(-1)[..., -1]
                tangent = dx_term
            if dw is not None:
                with torch.no_grad():
                    _, eb = torch.frexp(dw)
                dw_unit = _scale_pow2(dw, -eb)
                dw_term = _scale_pow2(
                    ((x - means.unsqueeze(-1)) / w_total_s) * dw_unit,
                    shift_w + eb,
                ).cumsum(-1)[..., -1]
                tangent = dw_term if tangent is None else tangent + dw_term
            return torch.zeros_like(means) if tangent is None else tangent

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w, means, shift_w = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad
        if not need_x and not need_w:
            return None, None
        with _cuda_device_guard(x.device):
            if not need_w:
                w_s = _scale_pow2(w, shift_w)
                w_total_s = w_s.cumsum(-1)[..., -1:]
                return grad_out.unsqueeze(-1) * (w_s / w_total_s), None
            grad_x, grad_w = _WeightedChannelMeanBackward.apply(
                grad_out, x, w, means.detach(), shift_w, need_x
            )
            return grad_x, grad_w


def _weighted_mean_bwd_jvp(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    means: torch.Tensor,
    shift_w: torch.Tensor,
    dg: torch.Tensor | None,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    need_x: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    w_s = _scale_pow2(w, shift_w)
    w_total_s = w_s.cumsum(-1)[..., -1:]
    w_total_u, ewt = _row_normalize_pow2(w_total_s)
    eff_shift = shift_w - ewt
    p = w_s / w_total_s
    g_col = grad_out.unsqueeze(-1)
    g_u, eg = _row_normalize_pow2(g_col)
    delta = x - means.unsqueeze(-1)
    delta_u, ed = _row_normalize_pow2(delta)

    dgrad_x = None
    dgrad_w = None

    if dg is not None:
        dg_col = dg.unsqueeze(-1)
        if need_x:
            dgrad_x = dg_col * p
        dg_u, edg = _row_normalize_pow2(dg_col)
        dgrad_w = _scale_pow2_safe(dg_u * (delta_u / w_total_u), eff_shift + edg + ed)

    if dx is not None:
        dx_u, edx = _row_normalize_pow2(dx)
        mean_dx_u = (dx_u * w_s).cumsum(-1)[..., -1:] / w_total_s
        gw_from_x = _scale_pow2_safe(
            g_u * ((dx_u - mean_dx_u) / w_total_u),
            eff_shift + eg + edx,
        )
        dgrad_w = gw_from_x if dgrad_w is None else dgrad_w + gw_from_x

    if dw is not None:
        dw_u, edw = _row_normalize_pow2(dw)
        sum_dw_u = dw_u.cumsum(-1)[..., -1:]
        if need_x:
            gx_from_w = _scale_pow2_safe(
                g_u * ((dw_u - p * sum_dw_u) / w_total_u),
                eff_shift + eg + edw,
            )
            dgrad_x = gx_from_w if dgrad_x is None else dgrad_x + gx_from_w

        dot_d_dw_u = (delta_u * dw_u).cumsum(-1)[..., -1:]
        gw_from_w = _scale_pow2_safe(
            (-g_u) * ((dot_d_dw_u + delta_u * sum_dw_u) / (w_total_u * w_total_u)),
            2 * eff_shift + eg + ed + edw,
        ) + 0.0
        dgrad_w = gw_from_w if dgrad_w is None else dgrad_w + gw_from_w

    if need_x and dgrad_x is None:
        dgrad_x = torch.zeros_like(x)
    if dgrad_w is None:
        dgrad_w = torch.zeros_like(w)
    return dgrad_x, dgrad_w


def _weighted_mean_bwd_vjp(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    means: torch.Tensor,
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
    eff_shift = shift_w - ewt
    p = w_s / w_total_s
    g_col = grad_out.unsqueeze(-1)
    g_u, eg = _row_normalize_pow2(g_col)
    delta = x - means.unsqueeze(-1)
    delta_u, ed = _row_normalize_pow2(delta)

    d_grad_out = None
    d_x = None
    d_w = None

    if gg_x is not None:
        a_u, ea = _row_normalize_pow2(gg_x)
        mean_a_u = (a_u * w_s).cumsum(-1)[..., -1:] / w_total_s
        if need_g:
            d_grad_out = _scale_pow2_safe(mean_a_u, ea).squeeze(-1)
        if need_w:
            d_w = _scale_pow2_safe(
                g_u * ((a_u - mean_a_u) / w_total_u),
                eff_shift + eg + ea,
            )

    if gg_w is not None:
        b_u, eb = _row_normalize_pow2(gg_w)
        sum_b_u = b_u.cumsum(-1)[..., -1:]
        dot_bd_u = (b_u * delta_u).cumsum(-1)[..., -1:]
        if need_g:
            dg_from_w = _scale_pow2_safe(
                dot_bd_u / w_total_u,
                eff_shift + eb + ed,
            ).squeeze(-1)
            d_grad_out = dg_from_w if d_grad_out is None else d_grad_out + dg_from_w
        if need_x:
            d_x = _scale_pow2_safe(
                g_u * ((b_u - sum_b_u * p) / w_total_u),
                eff_shift + eg + eb,
            )
        if need_w:
            dw_from_w = _scale_pow2_safe(
                (-g_u) * ((sum_b_u * delta_u + dot_bd_u) / (w_total_u * w_total_u)),
                2 * eff_shift + eg + eb + ed,
            ) + 0.0
            d_w = dw_from_w if d_w is None else d_w + dw_from_w

    return d_grad_out, d_x, d_w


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
        means: torch.Tensor,
        shift_w: torch.Tensor,
        need_g: bool,
        need_x: bool,
        need_w: bool,
    ):
        with _cuda_device_guard(x.device):
            return _weighted_mean_bwd_vjp(
                grad_out, x, w, means, shift_w, gg_x, gg_w, need_g, need_x, need_w
            )

    @staticmethod
    def setup_context(ctx, inputs, output):
        gg_x, gg_w, grad_out, x, w, means, shift_w, need_g, need_x, need_w = inputs
        ctx.has_gg_x = gg_x is not None
        ctx.has_gg_w = gg_w is not None
        ctx.save_for_backward(grad_out, x, w, means, shift_w)

    @staticmethod
    def vmap(info, in_dims, gg_x, gg_w, grad_out, x, w, means, shift_w, need_g, need_x, need_w):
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
            _align(means, in_dims[5]),
            _align(shift_w, in_dims[6]),
            need_g,
            need_x,
            need_w,
        )
        return (dg, dx, dw), (0 if need_g else None, 0 if need_x else None, 0 if need_w else None)

    @staticmethod
    def backward(ctx, v_g: torch.Tensor | None, v_x: torch.Tensor | None, v_w: torch.Tensor | None):
        grad_out, x, w, means, shift_w = ctx.saved_tensors
        need_gg_x = ctx.has_gg_x and ctx.needs_input_grad[0]
        need_gg_w = ctx.has_gg_w and ctx.needs_input_grad[1]
        if not need_gg_x and not need_gg_w:
            return (None,) * 10
        with _cuda_device_guard(x.device):
            d_gg_x, d_gg_w = _weighted_mean_bwd_jvp(
                grad_out, x, w, means, shift_w, v_g, v_x, v_w, need_x=need_gg_x
            )
        return (
            d_gg_x if need_gg_x else None,
            d_gg_w if need_gg_w else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _WeightedChannelMeanBackward(torch.autograd.Function):
    """Differentiable backward of _WeightedChannelMean without 2^shift_w cotangent overflow.

    Supports derivatives up to second order of _WeightedChannelMean (means is
    detached, so third-order and higher derivatives are incomplete).
    """

    @staticmethod
    def forward(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        means: torch.Tensor,
        shift_w: torch.Tensor,
        need_x: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        with _cuda_device_guard(x.device):
            w_s = _scale_pow2(w, shift_w)
            w_total_s = w_s.cumsum(-1)[..., -1:]
            grad_col = grad_out.unsqueeze(-1)
            grad_x = grad_col * (w_s / w_total_s) if need_x else None
            grad_w = _scale_pow2(grad_col * ((x - means.unsqueeze(-1)) / w_total_s), shift_w)
            return grad_x, grad_w

    @staticmethod
    def setup_context(ctx, inputs, output):
        grad_out, x, w, means, shift_w, need_x = inputs
        ctx.need_x = need_x
        ctx.save_for_backward(grad_out, x, w, means, shift_w)
        ctx.save_for_forward(grad_out, x, w, means, shift_w)

    @staticmethod
    def vmap(info, in_dims, grad_out, x, w, means, shift_w, need_x=True):
        b = info.batch_size

        def _align(t, d):
            aligned = t.unsqueeze(0) if d is None else t.movedim(d, 0)
            return aligned.expand(b, *aligned.shape[1:])

        g = _align(grad_out, in_dims[0])
        xb = _align(x, in_dims[1])
        wb = _align(w, in_dims[2])
        mb = _align(means, in_dims[3])
        sb = _align(shift_w, in_dims[4])
        gx, gw = _WeightedChannelMeanBackward.apply(g, xb, wb, mb, sb, need_x)
        return (gx, gw), (0 if need_x else None, 0)

    @staticmethod
    def jvp(ctx, dg, dx, dw, dmeans, dshift, dneed_x):
        grad_out, x, w, means, shift_w = ctx.saved_for_forward
        with _cuda_device_guard(x.device):
            return _weighted_mean_bwd_jvp(
                grad_out, x, w, means, shift_w, dg, dx, dw, need_x=ctx.need_x
            )

    @staticmethod
    def backward(ctx, gg_x: torch.Tensor | None, gg_w: torch.Tensor | None):
        grad_out, x, w, means, shift_w = ctx.saved_tensors
        need_g, need_x, need_w = ctx.needs_input_grad[:3]
        with _cuda_device_guard(x.device):
            d_grad_out, d_x, d_w = _WeightedChannelMeanVjp.apply(
                gg_x, gg_w, grad_out, x, w, means, shift_w, need_g, need_x, need_w
            )
        return d_grad_out, d_x, d_w, None, None, None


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
    yields NaN, as in the historical routine. Products, accumulated totals
    and the resulting channel average must fit in float64.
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


def _frexp_exp(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        finite_nz = torch.isfinite(x) & (x != 0)
        _, exp = torch.frexp(torch.where(finite_nz, x, 1.0))
        return torch.where(finite_nz, exp, 0)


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
        _gg_t, grad_out, total, _need_g, _need_t = inputs
        ctx.save_for_backward(grad_out, total)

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
    def backward(ctx, v_g: torch.Tensor | None, v_t: torch.Tensor | None):
        grad_out, total = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        with _cuda_device_guard(total.device):
            d_gg_t = None
            if v_g is not None:
                d_gg_t = _scaled_log10_d1(v_g, total)
            if v_t is not None:
                t_term = _scaled_log10_d2(grad_out, v_t, total)
                d_gg_t = t_term if d_gg_t is None else d_gg_t + t_term
            if d_gg_t is None:
                d_gg_t = torch.zeros_like(total)
            return d_gg_t, None, None, None, None


class _SafeLog10MeanBackward(torch.autograd.Function):
    """Differentiable first derivative of _SafeLog10Mean: grad_out / (total * ln(10)).

    Supports derivatives up to second order of _SafeLog10Mean across reverse,
    forward, jvp, hessian, vmap, and torch.autograd.functional.hvp.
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
        with _cuda_device_guard(total.device):
            tangent = None
            if dg is not None:
                tangent = _scaled_log10_d1(dg, total)
            if dt is not None:
                t_term = _scaled_log10_d2(grad_out, dt, total)
                tangent = t_term if tangent is None else tangent + t_term
            return torch.zeros_like(total) if tangent is None else tangent

    @staticmethod
    def backward(ctx, gg_t: torch.Tensor | None):
        grad_out, total = ctx.saved_tensors
        need_g, need_t = ctx.needs_input_grad
        if gg_t is None or (not need_g and not need_t):
            return None, None
        with _cuda_device_guard(total.device):
            return _SafeLog10MeanVjp.apply(gg_t, grad_out, total, need_g, need_t)


class _SafeLog10Mean(torch.autograd.Function):
    """Evaluate log10(mean) bit-identically with scaled 1st/2nd derivatives in total."""

    generate_vmap_rule = True

    @staticmethod
    def forward(total: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        with _cuda_device_guard(mean.device):
            return torch.log10(mean)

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
            return _SafeLog10MeanBackward.apply(dtotal, total)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (total,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        with _cuda_device_guard(total.device):
            return _SafeLog10MeanBackward.apply(grad_out, total), None


def adb_b(probability: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """Reduce pooled Pc and Qc on every retained frame in chronological order.

    ADB uses its own strict probability threshold and no modulation delay.
    On a fixed detected mask the positive-mean branch differentiates through
    its steps. The discrete predicate supplies no gradient to probability.
    A positive total and its mean must be representable in float64.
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

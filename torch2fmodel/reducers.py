"""McGill Basic temporal reductions on ordered, retained frame precursors."""
import torch


MODULATION_DELAY_FRAMES = 24  # ceil(0.5 seconds × 48000 Hz / 1024 samples)
_MIN_NORMAL = torch.finfo(torch.float64).tiny
_SUBNORMAL_GUARD = _MIN_NORMAL * (2.0 ** 53)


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
        f1 = torch.ldexp(one, e1)
        f2 = torch.ldexp(one, e2)
        f3 = torch.ldexp(one, e3)
    return ((x * f1) * f2) * f3


def _scale_pow2_safe(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Multiply x by 2**exp for arbitrary integer exp without 0*inf=NaN."""
    with torch.no_grad():
        _, ex = torch.frexp(x)
        eff = (ex + exp).clamp(-1100, 1100)
    x_u = _scale_pow2(x, -ex)
    return _scale_pow2(x_u, eff)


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
        shift_w = _weight_shift(w)
        ctx.save_for_backward(x, w, output, shift_w)
        ctx.save_for_forward(x, w, output, shift_w)

    @staticmethod
    def jvp(ctx, dx, dw):
        x, w, means, shift_w = ctx.saved_for_forward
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
        if not need_w:
            w_s = _scale_pow2(w, shift_w)
            w_total_s = w_s.cumsum(-1)[..., -1:]
            return grad_out.unsqueeze(-1) * (w_s / w_total_s), None
        grad_x, grad_w = _WeightedChannelMeanBackward.apply(
            grad_out, x, w, means.detach(), shift_w
        )
        return (grad_x if need_x else None), grad_w


class _WeightedChannelMeanBackward(torch.autograd.Function):
    """Differentiable backward of _WeightedChannelMean without 2^shift_w cotangent overflow."""

    @staticmethod
    def forward(
        grad_out: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        means: torch.Tensor,
        shift_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_s = _scale_pow2(w, shift_w)
        w_total_s = w_s.cumsum(-1)[..., -1:]
        grad_col = grad_out.unsqueeze(-1)
        grad_x = grad_col * (w_s / w_total_s)
        grad_w = _scale_pow2(grad_col * ((x - means.unsqueeze(-1)) / w_total_s), shift_w)
        return grad_x, grad_w

    @staticmethod
    def setup_context(ctx, inputs, output):
        grad_out, x, w, means, shift_w = inputs
        ctx.save_for_backward(grad_out, x, w, means, shift_w)
        ctx.save_for_forward(grad_out, x, w, means, shift_w)

    @staticmethod
    def vmap(info, in_dims, grad_out, x, w, means, shift_w):
        b = info.batch_size

        def _align(t, d):
            aligned = t.unsqueeze(0) if d is None else t.movedim(d, 0)
            return aligned.expand(b, *aligned.shape[1:])

        g = _align(grad_out, in_dims[0])
        xb = _align(x, in_dims[1])
        wb = _align(w, in_dims[2])
        mb = _align(means, in_dims[3])
        sb = _align(shift_w, in_dims[4])
        gx, gw = _WeightedChannelMeanBackward.apply(g, xb, wb, mb, sb)
        return (gx, gw), (0, 0)

    @staticmethod
    def jvp(ctx, dg, dx, dw, dmeans, dshift):
        grad_out, x, w, means, shift_w = ctx.saved_for_forward
        w_s = _scale_pow2(w, shift_w)
        w_total_s = w_s.cumsum(-1)[..., -1:]
        p = w_s / w_total_s
        g_col = grad_out.unsqueeze(-1)
        g_u, eg = _row_normalize_pow2(g_col)
        delta = x - means.unsqueeze(-1)
        delta_u, ed = _row_normalize_pow2(delta)

        dgrad_x = None
        dgrad_w = None

        if dg is not None:
            dg_col = dg.unsqueeze(-1)
            dgrad_x = dg_col * p
            dg_u, edg = _row_normalize_pow2(dg_col)
            dgrad_w = _scale_pow2_safe(dg_u * (delta_u / w_total_s), shift_w + edg + ed)

        if dx is not None:
            dx_u, edx = _row_normalize_pow2(dx)
            mean_dx_u = (dx_u * w_s).cumsum(-1)[..., -1:] / w_total_s
            gw_from_x = _scale_pow2_safe(
                g_u * ((dx_u - mean_dx_u) / w_total_s),
                shift_w + eg + edx,
            )
            dgrad_w = gw_from_x if dgrad_w is None else dgrad_w + gw_from_x

        if dw is not None:
            dw_u, edw = _row_normalize_pow2(dw)
            sum_dw_u = dw_u.cumsum(-1)[..., -1:]
            gx_from_w = _scale_pow2_safe(
                g_u * ((dw_u - p * sum_dw_u) / w_total_s),
                shift_w + eg + edw,
            )
            dgrad_x = gx_from_w if dgrad_x is None else dgrad_x + gx_from_w

            dot_d_dw_u = (delta_u * dw_u).cumsum(-1)[..., -1:]
            gw_from_w = _scale_pow2_safe(
                (-g_u) * ((dot_d_dw_u + delta_u * sum_dw_u) / (w_total_s * w_total_s)),
                2 * shift_w + eg + ed + edw,
            ) + 0.0
            dgrad_w = gw_from_w if dgrad_w is None else dgrad_w + gw_from_w

        if dgrad_x is None:
            dgrad_x = torch.zeros_like(x)
        if dgrad_w is None:
            dgrad_w = torch.zeros_like(w)
        return dgrad_x, dgrad_w

    @staticmethod
    def backward(ctx, gg_x: torch.Tensor | None, gg_w: torch.Tensor | None):
        grad_out, x, w, means, shift_w = ctx.saved_tensors
        need_g, need_x, need_w = ctx.needs_input_grad[:3]
        w_s = _scale_pow2(w, shift_w)
        w_total_s = w_s.cumsum(-1)[..., -1:]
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
                    g_u * ((a_u - mean_a_u) / w_total_s),
                    shift_w + eg + ea,
                )

        if gg_w is not None:
            b_u, eb = _row_normalize_pow2(gg_w)
            sum_b_u = b_u.cumsum(-1)[..., -1:]
            dot_bd_u = (b_u * delta_u).cumsum(-1)[..., -1:]
            if need_g:
                dg_from_w = _scale_pow2_safe(
                    dot_bd_u / w_total_s,
                    shift_w + eb + ed,
                ).squeeze(-1)
                d_grad_out = dg_from_w if d_grad_out is None else d_grad_out + dg_from_w
            if need_x:
                d_x = _scale_pow2_safe(
                    g_u * ((b_u - sum_b_u * p) / w_total_s),
                    shift_w + eg + eb,
                )
            if need_w:
                dw_from_w = _scale_pow2_safe(
                    (-g_u) * ((sum_b_u * delta_u + dot_bd_u) / (w_total_s * w_total_s)),
                    2 * shift_w + eg + eb + ed,
                ) + 0.0
                d_w = dw_from_w if d_w is None else d_w + dw_from_w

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
    yields NaN, as in the historical routine. Products, accumulated totals
    and the resulting channel average must fit in float64.
    """
    _check(modulation, "modulation", 2)
    _check(weights, "weights", 2)
    if weights.shape != modulation.shape or modulation.size(0) not in (1, 2):
        raise ValueError("Expected matching mono or stereo channel-by-frame tensors")
    if type(warmup_frames) is not int or warmup_frames < 0:
        raise ValueError("warmup_frames must be a nonnegative integer")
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
    value = torch.log10(mean)
    log_total = torch.log10(total)
    return value + (log_total - log_total.detach())

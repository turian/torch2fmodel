"""McGill Basic temporal reductions on ordered, retained frame precursors."""
import torch


MODULATION_DELAY_FRAMES = 24  # ceil(0.5 seconds × 48000 Hz / 1024 samples)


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
    weighted = x * w
    if x.size(1) == 0:
        return weighted.sum()
    # The terms are nonnegative, so a product or prefix overflow persists
    # in its final sum. Check both totals before they can hide one another.
    weighted_totals = weighted.cumsum(1)[:, -1]
    weight_totals = w.cumsum(1)[:, -1]
    if not (torch.isfinite(weighted_totals) & torch.isfinite(weight_totals)).all():
        raise ValueError("Weighted modulation or accumulated weight exceeds the float64 range")
    channel_means = weighted_totals / weight_totals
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
    mean = total / detected_steps.numel()
    if mean == 0:
        raise ValueError("Positive mean of detected steps underflows float64")
    return torch.log10(mean)

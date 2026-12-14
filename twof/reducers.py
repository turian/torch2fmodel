"""McGill Basic temporal reductions on ordered, retained frame precursors."""
import torch


MODULATION_DELAY_FRAMES = 24  # ceil(0.5 seconds × 48000 Hz / 1024 samples)


def _check(x: torch.Tensor, name: str, rank: int) -> None:
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float64:
        raise TypeError(f"{name} must be a float64 tensor")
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
    channel_means = weighted.cumsum(1)[:, -1] / w.cumsum(1)[:, -1]
    return channel_means.mean()


def adb_b(probability: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """Reduce pooled Pc and Qc on every retained frame in chronological order.

    ADB uses its own strict probability threshold and no modulation delay.
    On a fixed detected mask the positive-mean branch differentiates through
    its steps. The discrete predicate supplies no gradient to probability.
    """
    _check(probability, "probability", 1)
    _check(steps, "steps", 1)
    if probability.shape != steps.shape or (probability > 1).any():
        raise ValueError("Expected aligned frame vectors and probabilities in [0, 1]")
    detected_steps = steps[probability > 0.5]
    if detected_steps.numel() == 0:
        return detected_steps.sum()
    total = detected_steps.cumsum(0)[-1]
    if total == 0:
        return total * 0.0 - 0.5
    return torch.log10(total / detected_steps.numel())

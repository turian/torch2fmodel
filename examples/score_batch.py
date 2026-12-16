"""Score aligned, normalized [batch, channels, time] pairs with one or two channels.

We resample once outside the metric. A tensor carries no sampling rate, so
relabeling 44.1 kHz samples as 48 kHz would change the time scale undetected.
Group by original length. Padding a short clip can change its frame plan.
"""

import torch
import torch2fmodel as twof


def prepare(preds, target, source_rate):
    """Use the same filter and time origin for both streams and every channel."""
    if preds.shape != target.shape or preds.ndim != 3 or preds.size(1) not in (1, 2):
        raise ValueError("Expected matching [batch, channels, time] inputs")
    if not preds.numel():
        raise ValueError("Missing examples or samples cannot be scored")
    for signal in (preds, target):
        if signal.dtype not in (torch.float32, torch.float64):
            raise TypeError("Expected normalized float32 or float64 waveforms")
        if not (signal.abs() <= 1).all():
            raise ValueError("Audio must be finite and in [-1, 1]")
    if source_rate == 48000:
        return preds, target
    if source_rate != 44100:
        raise ValueError("This example accepts 44100 or 48000 Hz")

    # Short clips only. Use a windowed sinc with zero extension, starting at t=0.
    pair = torch.stack((preds, target))
    length = (pair.size(-1) * 48000 + source_rate - 1) // source_rate
    time = torch.arange(length, device=pair.device, dtype=torch.float64) * (44100 / 48000)
    index = time.long()[:, None] + torch.arange(-15, 17, device=pair.device)
    delta = time[:, None] - index
    weight = torch.sinc(delta) * torch.sinc(delta / 16)
    padded = torch.nn.functional.pad(pair, (15, 16))
    converted = (padded[..., index + 15] * weight).sum(-1)
    # Reject filter overshoot explicitly. Never silently clip or mix channels.
    if not (converted.abs() <= 1).all():
        raise ValueError("Resampled audio must be finite and in [-1, 1]")
    return converted.unbind(0)


@torch.no_grad()
def report(preds, target):
    """Report a prepared 48 kHz group, including pairs excluded from the mean."""
    # Match the scorer's nearest-even target conversion. Predictions stay fractional.
    reference = (target.double() * 32768).round().clamp_max(32767).short().cpu()
    frames = [len(twof.mcgill_read_plan(clip).retained) for clip in reference]
    keep = torch.tensor(frames, device=preds.device) > 0
    scores = twof.two_f_model(preds, target, fs=48000, channel_dim=-2)
    # A valid identity and an empty analysis can both score 100. For a running
    # TwoFModel, pass only preds[keep], target[keep] and skip empty updates.
    count = int(keep.sum())
    mean = scores[keep].mean().item() if count else None
    print("Retained frames", frames)
    print("Historical scores", scores.tolist())
    # Keep excluded pairs for listening and other metrics. Check for leakage
    # even when a silent target contributes no quality measurement.
    print("Output peaks", preds.abs().amax(dim=(1, 2)).tolist())
    print(f"Eligible {count}/{len(frames)}   Mean {mean}")


def main():
    # Identity, wrong tone, silence, leakage, tiny target, isolated activity.
    t = torch.arange(4410) / 44100
    tone = 0.25 * torch.sin(2 * torch.pi * 440 * t)
    other = 0.25 * torch.sin(2 * torch.pi * 880 * t)
    silence = torch.zeros_like(tone)
    tiny = torch.full_like(tone, 1 / 32768)
    impulse = silence.clone()
    impulse[256] = 0.25  # Detected, but ends too early to retain a frame.
    target = torch.stack([tone, tone, silence, silence, tiny, impulse])[:, None, :]
    preds = torch.stack([tone, other, silence, tone, tone, tone])[:, None, :]
    preds, target = prepare(preds, target, source_rate=44100)
    print("Identity, wrong tone, silence, leakage, tiny target, short impulse")
    report(preds, target)
    print("Last four pairs alone")
    report(preds[2:], target[2:])


if __name__ == "__main__":
    main()

"""Evaluate aligned 48 kHz mono and stereo batches with explicit coverage filtering.

Report waveform changes for every pair, even if the historical 2f
schedule is empty. A conditional mean describes only the active subset.
"""

from __future__ import annotations

import importlib.util

import torch
import torch2fmodel as twof

FS = 48_000


def make_synthetic_batch(samples: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a [B, 2, T] stereo batch containing active, degraded, and silent-reference clips."""
    t = torch.arange(samples, dtype=torch.float32) / FS
    left = 0.25 * torch.sin(2.0 * torch.pi * 440.0 * t)
    right = 0.20 * torch.sin(2.0 * torch.pi * 660.0 * t)
    clean = torch.stack((left, right))
    degraded = torch.stack((
        0.25 * torch.sin(2.0 * torch.pi * 440.0 * t) + 0.04 * torch.sin(2.0 * torch.pi * 1760.0 * t),
        0.16 * torch.sin(2.0 * torch.pi * 660.0 * t),
    )).clamp(-1.0, 1.0)
    silence = torch.zeros_like(clean)

    # Pairs: (identity, degraded, audible output on silent reference).
    preds = torch.stack((clean, degraded, clean))
    target = torch.stack((clean, clean, silence))
    return preds, target


@torch.no_grad()
def evaluate_batch(preds: torch.Tensor, target: torch.Tensor) -> dict[str, object]:
    """Score a stereo [B, 2, T] batch and return coverage-aware summary statistics."""
    details = twof.two_f_model_details(reference=target, degraded=preds, fs=FS, channel_dim=-2)

    keep = details.has_active_reference
    eligible = int(keep.sum().item())
    active_mean = details.score_or_nan[keep].mean().item() if eligible else None

    metric_mean = None
    if importlib.util.find_spec("torchmetrics") is not None and eligible:
        metric = twof.TwoFModel(fs=FS, channel_dim=-2).to(preds.device)
        metric.update(preds[keep], target[keep])
        metric_mean = metric.compute().item()

    return {
        "profile": details.profile,
        "clipped": details.clipped.tolist(),
        "raw": details.raw.tolist(),
        "active_frames": details.active_frames.tolist(),
        "has_active_reference": keep.tolist(),
        "eligible": eligible,
        "total": int(keep.numel()),
        "all_pairs_mean": details.require_score().mean().item() if eligible == keep.numel() else None,
        "active_mean": active_mean,
        "residual_mse": (preds.double() - target.double()).square().mean((-2, -1)).tolist(),
        "metric_mean": metric_mean,
        "output_peaks": preds.abs().amax(dim=(1, 2)).tolist(),
    }


def main() -> None:
    preds, target = make_synthetic_batch()
    summary = evaluate_batch(preds, target)
    print("Historical clipped scores", summary["profile"], [round(v, 3) for v in summary["clipped"]])
    print("All-pairs 2f mean (requires coverage on every pair):", summary["all_pairs_mean"])
    print("Mean squared waveform difference per pair:", summary["residual_mse"])
    print("Active frames per example:     ", summary["active_frames"])
    print("Has active reference:          ", summary["has_active_reference"])
    print(f"Eligible {summary['eligible']}/{summary['total']}   Active mean:", summary["active_mean"])
    if summary["metric_mean"] is not None:
        print(f"TwoFModel active mean:          {summary['metric_mean']:.3f}")
    print("Output peaks (check silent targets separately):", [round(v, 4) for v in summary["output_peaks"]])


if __name__ == "__main__":
    main()

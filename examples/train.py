"""Differentiable waveform optimization recipe using torch2fmodel.

Demonstrates experimental, branch-conditioned local waveform gradients through
``two_f_model_details(...).raw`` (unclipped, so gradients remain nonzero even if
a clipped score would saturate) and monitors reported clipped quality with
``two_f_model(preds, target, fs=48_000)``.
"""

from __future__ import annotations

import torch
import torch2fmodel as twof

FS = 48_000


def run_training_demo(steps: int = 8, samples: int = 8192) -> dict[str, float]:
    """Optimize a scalar gain parameter toward a clean 48 kHz target tone."""
    t = torch.arange(samples, dtype=torch.float64) / FS
    target = 0.25 * torch.sin(2.0 * torch.pi * 440.0 * t)
    # Start with an attenuated prediction whose clipped 2f score is strictly interior.
    gain = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    optimizer = torch.optim.Adam([gain], lr=0.05)

    history: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        preds = (gain * target).clamp(-1.0, 1.0)
        details = twof.two_f_model_details(reference=target, degraded=preds, fs=FS)
        loss = -details.raw
        loss.backward()
        if gain.grad is None or not torch.isfinite(gain.grad).all():
            raise RuntimeError("Expected finite gradient with respect to gain")
        optimizer.step()
        with torch.no_grad():
            clipped = twof.two_f_model((gain * target).clamp(-1.0, 1.0), target, fs=FS).item()
            history.append(clipped)

    return {
        "initial_score": history[0],
        "final_score": history[-1],
        "final_gain": gain.detach().item(),
    }


def main() -> None:
    result = run_training_demo()
    print(
        f"Initial 2f score: {result['initial_score']:.3f} -> "
        f"Final 2f score: {result['final_score']:.3f} (gain={result['final_gain']:.4f})"
    )


if __name__ == "__main__":
    main()

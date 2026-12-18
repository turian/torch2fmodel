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


def run_training_demo(steps: int = 6, samples: int = 32_768) -> dict[str, float]:
    """Optimize a residual-interference suppression weight on a 48 kHz tone."""
    t = torch.arange(samples, dtype=torch.float64) / FS
    target = 0.25 * torch.sin(2.0 * torch.pi * 440.0 * t)
    interference = 0.25 * torch.sin(2.0 * torch.pi * 2200.0 * t)
    # Parameterize residual out-of-band interference; reducing alpha toward 0 improves quality.
    alpha = torch.nn.Parameter(torch.tensor(0.4, dtype=torch.float64))
    optimizer = torch.optim.Adam([alpha], lr=0.05)

    with torch.no_grad():
        initial_score = twof.two_f_model(
            (target + alpha * interference).clamp(-1.0, 1.0),
            target,
            fs=FS,
        ).item()

    for _ in range(steps):
        optimizer.zero_grad()
        preds = (target + alpha * interference).clamp(-1.0, 1.0)
        details = twof.two_f_model_details(reference=target, degraded=preds, fs=FS)
        loss = -details.raw
        loss.backward()
        if alpha.grad is None or not torch.isfinite(alpha.grad).all():
            raise RuntimeError("Expected finite gradient with respect to alpha")
        optimizer.step()

    with torch.no_grad():
        final_score = twof.two_f_model(
            (target + alpha * interference).clamp(-1.0, 1.0),
            target,
            fs=FS,
        ).item()

    return {
        "initial_score": initial_score,
        "final_score": final_score,
        "final_alpha": alpha.detach().item(),
    }


def main() -> None:
    result = run_training_demo()
    print(
        f"Initial 2f score: {result['initial_score']:.3f} -> "
        f"Final 2f score: {result['final_score']:.3f} (alpha={result['final_alpha']:.4f})"
    )


if __name__ == "__main__":
    main()

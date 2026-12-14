"""Replay all captured McGill bands and test one cross-frame derivative."""
import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path

import torch

from twof import temporal_spread


def load_trace(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    labels = [(start, stream, band) for start in (0, 1024)
              for stream in (0, 1) for band in range(109)]
    if [tuple(map(int, row[:3])) for row in rows] != labels:
        raise ValueError("Expected both streams at frame starts 0 and 1024, in original band order")
    values = torch.tensor([[float(x) for x in row[3:]] for row in rows], dtype=torch.float64)
    return values.reshape(2, 2, 109, 5).unbind(dim=-1)


def gradient_case(decay, excitation, original_filtered):
    # Choose the largest observed dominance margin, so changing the previous
    # excitation affects the current maximum without switching branches.
    margin = original_filtered[1] - excitation[1]
    stream, band = divmod(margin.argmax().item(), margin.shape[-1])
    a = decay[band:band + 1]
    x0 = excitation[0, stream, band:band + 1].clone().requires_grad_()
    x1 = excitation[1, stream, band:band + 1].clone().requires_grad_()

    def evaluate(first, detach=False):
        prior = temporal_spread(first, torch.zeros_like(first), a).filtered
        return temporal_spread(x1, prior.detach() if detach else prior, a)

    slope = a.item() * (1 - a.item())
    assert slope > 0 and margin[stream, band] > 0
    h = min(x0.item() / 8, margin[stream, band].item() / (4 * slope))
    lo, hi = x0.detach() - h, x0.detach() + h
    left, right = evaluate(lo), evaluate(hi)
    assert lo < hi and left.filtered > x1 and right.filtered > x1
    backward, = torch.autograd.grad(evaluate(x0).pattern, (x0,))
    broken, = torch.autograd.grad(evaluate(x0, detach=True).pattern, (x0,), allow_unused=True)

    # Independently evaluate the affine branch on the represented coefficients
    # and perturbations as rationals. Bound the finite-difference comparison
    # using actual endpoint rounding errors and one rounding of the derivative.
    A = Fraction(a.item())
    B = Fraction((1 - a).item())
    low, high, cur = (Fraction(t.item()) for t in (lo, hi, x1))
    left_y, right_y = Fraction(left.pattern.item()), Fraction(right.pattern.item())
    delta = high - low
    finite = (right_y - left_y) / delta
    end_errors = abs(left_y - (A * B * low + B * cur)) + abs(right_y - (A * B * high + B * cur))
    bound = end_errors / delta + Fraction(math.ulp(float(A * B))) / 2
    assert backward.item() == float(A * B)
    assert abs(Fraction(backward.item()) - finite) <= bound
    assert broken is None and abs(finite) > bound
    return {"stream": ["reference", "test"][stream], "band": band, "autograd": backward.item(),
            "finite_difference": float(finite), "roundoff_bound": float(bound),
            "detached_previous_gradient": None}


def replay_temporal(path):
    retention, excitation, before, filtered, pattern = load_trace(path)
    a = retention[0, 0]
    assert torch.equal(retention, a.expand_as(retention))
    state = torch.zeros_like(excitation[0])
    assert torch.equal(state, before[0])
    for i in range(2):
        assert torch.equal(state, before[i])
        result = temporal_spread(excitation[i], state, a)
        assert torch.equal(result.filtered, filtered[i]), "Ef differs from original McGill"
        assert torch.equal(result.pattern, pattern[i]), "Ehs differs from original McGill"
        state = result.filtered

    reset = temporal_spread(excitation[1], torch.zeros_like(state), a)
    reset_state_count = int((reset.filtered != filtered[1]).sum())
    reset_pattern_count = int((reset.pattern != pattern[1]).sum())
    assert reset_state_count > 0 and reset_pattern_count > 0
    return {
        "compared_per_output": filtered.numel(),
        "max_Ef_error": 0,
        "max_Ehs_error": 0,
        "reset_changed_Ef": reset_state_count,
        "reset_changed_Ehs": reset_pattern_count,
        "gradient": gradient_case(a, excitation, filtered),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="TSV produced by the Octave capture")
    result = json.dumps(replay_temporal(parser.parse_args().trace), allow_nan=False)
    print(result)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print("::notice title=McGill temporal spreading::" + result)

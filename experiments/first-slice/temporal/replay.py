"""Replay all captured McGill bands and test one cross-frame derivative."""

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

from fractions import Fraction
import json
import math
import sys
from pathlib import Path

import torch

from torch2fmodel.temporal import temporal_spread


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

    # Bound endpoint roundoff before looking at the computed endpoint outputs.
    # Each positive term in a*b*first + b*x1 passes through at most three
    # rounded binary64 operations (two multiplications and the final addition).
    A = Fraction(a.item())
    B = Fraction((1 - a).item())
    low, high, cur = (Fraction(t.item()) for t in (lo, hi, x1))
    left_y, right_y = Fraction(left.pattern.item()), Fraction(right.pattern.item())
    delta = high - low
    finite = (right_y - left_y) / delta
    terms = [A * B * low, A * B * high, B * cur]
    # All operations here produce normal finite values on this witness. The
    # nonnegative terms cannot cancel, so the usual gamma(3) bound applies.
    assert 0 < A <= 1 and 0 < B <= 1
    assert min(terms) >= Fraction(sys.float_info.min)
    assert B * high + B * cur < Fraction(sys.float_info.max) / 2
    unit_roundoff = Fraction(1, 2**53)
    gamma3 = 3 * unit_roundoff / (1 - 3 * unit_roundoff)
    endpoint_bound = gamma3 * (A * B * (low + high) + 2 * B * cur)
    bound = endpoint_bound / delta + Fraction(math.ulp(float(A * B))) / 2
    assert backward.item() == float(A * B)
    assert abs(Fraction(backward.item()) - finite) <= bound
    assert broken is None and abs(finite) > bound
    return {"stream": ["reference", "test"][stream], "band": band, "autograd": backward.item(),
            "finite_difference": float(finite), "roundoff_bound": float(bound),
            "detached_previous_gradient": None}


def replay_temporal():
    retention, excitation, before, filtered, pattern = load_trace(Path(__file__).with_name("mcgill-v1r0.tsv"))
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
    print(json.dumps(replay_temporal(), allow_nan=False))

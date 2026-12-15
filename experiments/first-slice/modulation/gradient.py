"""Cross-frame derivative of Mt1B and Wt on native left-channel excitation."""
import json
import math
from pathlib import Path

import torch

from temporal.replay import load_trace
from torch2fmodel.modulation import mcgill_modulation


def evaluate(es, *, detach_state=False):
    first = mcgill_modulation(es[0])
    history = first.state
    if detach_state:
        history = type(history)(*(field.detach() for field in history))
    second = mcgill_modulation(es[1], history)
    changes = torch.stack((first.state.compressed, second.state.compressed - history.compressed))
    differences = torch.stack([frame.pattern[1] - frame.pattern[0] for frame in (first, second)])
    return torch.stack((second.modulation[0], second.weight[0])), changes.sign(), differences.sign()


def run():
    native = Path(__file__).resolve().parents[1] / "temporal/mcgill-v1r0.tsv"
    _, es, _, _, _ = load_trace(native)
    es = es.unsqueeze(2).requires_grad_()  # [frame, reference/test, one channel, band]
    direction = torch.zeros_like(es)
    direction[0, 0, 0, 63] = es[0, 0, 0, 63].detach()
    values, change_sign, diff_sign = evaluate(es)
    if (change_sign[:, 0, 0, 63] == 0).any() or (diff_sign[:, 0, 63] == 0).any():
        raise ValueError("Expected an interior reference-history perturbation at band 63")

    def slopes(values):
        result = []
        for value in values:
            grad, = torch.autograd.grad(value, es, retain_graph=True)
            result.append((grad * direction).sum().item())
        return result

    ad = slopes(values)
    if not all(math.isfinite(x) and x != 0 for x in ad):
        raise ValueError(f"Expected finite, nonzero Mt1B and Wt derivatives, got {ad}")
    sweep = []
    for h in (1e-3, 3e-4, 1e-4):
        sides = []
        for sign in (-1, 1):
            outputs, change, diff = evaluate(es.detach() + sign * h * direction)
            if not torch.equal(change, change_sign) or not torch.equal(diff, diff_sign):
                raise ValueError(f"Absolute-value branch changed at fractional gain {sign*h:g}")
            sides.append(outputs)
        centered = ((sides[1] - sides[0]) / (2 * h)).tolist()
        relative = [abs(fd - d) / abs(d) for fd, d in zip(centered, ad, strict=True)]
        if not all(x <= 1e-5 for x in relative):
            raise ValueError(f"Modulation gradient mismatch at {h:g}: {ad=}, {centered=}, {relative=}")
        sweep.append(dict(step=h, centered=centered, relative_error=relative))

    cut, _, _ = evaluate(es, detach_state=True)
    torch.testing.assert_close(cut, values, rtol=0, atol=0)
    detached = slopes(cut)
    if detached != [0.0, 0.0]:
        raise ValueError(f"Detached previous excitation still affected the outputs: {detached}")
    return dict(band=63, reference_frames=[0, 1024], observables=["Mt1B", "Wt"], autograd=ad,
                sweep=sweep, detached_state=detached, checked_change_signs=change_sign.numel(),
                checked_difference_signs=diff_sign.numel())


if __name__ == "__main__":
    print("::notice title=McGill modulation gradient::" + json.dumps(run(), allow_nan=False))

"""Two stationary sinusoids, after Turian and Henry (2020). Which slopes point toward the target pitch?"""
import math
import sys

import torch

import torch2fmodel as twof

torch.set_num_threads(1)
# The modulation feature skips 24 frames, so shorter clips would test only distortion.
t = torch.arange(48000, dtype=torch.float64) / 48000
CENTS = (-1200, -700, -400, -200, -100, -50, 50, 100, 200, 400, 700, 1200)
trunc, phase, counts, zeros = torch.trunc, float(sys.argv[1]), {}, {}


def count(name, slope, cents):
    if slope == 0:
        zeros[name] = zeros.get(name, 0) + 1
    right, total = counts.get(name, (0, 0))
    counts[name] = (right + int(slope * cents > 0), total + 1)


for f0 in map(float, sys.argv[2:]):
    target = 0.3 * torch.sin(2 * math.pi * f0 * t)
    for cents in CENTS:
        offsets = torch.tensor([0.0] + [1.7 + 50 * (2 * k - 7) / 7 for k in range(8)] + [-50, 50, -10, 10], dtype=torch.float64)
        f = f0 * 2 ** ((cents + offsets) / 1200)
        angle = 2 * math.pi * f[:, None] * t + phase
        for name in ("released", "pass-through"):
            torch.trunc = (lambda v: v + (trunc(v) - v).detach()) if name == "pass-through" else trunc
            preds = (0.3 * torch.sin(angle)).requires_grad_()
            details = twof.two_f_model_details(reference=target.expand_as(preds), degraded=preds)
            change = 0.3 * torch.cos(angle) * 2 * math.pi * t * f[:, None] * math.log(2) / 1200
            for part, value, sign in (("raw", details.raw, -1), ("modulation", details.avg_mod_diff_1b, 1), ("distortion", details.adb_b, 1)):
                slope = sign * (torch.autograd.grad(value.sum(), preds, retain_graph=True)[0] * change).sum(-1)
                count(f"{part}, {name} gradient", slope[0].item(), cents)
                count(f"{part}, {name} gradient averaged", slope[1:9].mean().item(), cents)
                if name == "released":
                    v = sign * value.detach()
                    count(f"{part}, change over 50 cents", (v[10] - v[9]).item(), cents)
                    count(f"{part}, change over 10 cents", (v[12] - v[11]).item(), cents)
torch.trunc = trunc
for name, (right, total) in counts.items():
    print(f"pitch | phase {phase:g} | {name} | {right}/{total} | zero {zeros.get(name, 0)}", flush=True)

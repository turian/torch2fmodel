"""Hold the signs of a modulation absolute value. Does the gradient direction survive noise?"""
import inspect
import math
import sys

import torch

import torch2fmodel as twof
import torch2fmodel.batch as batch
import torch2fmodel.modulation as modulation

torch.set_num_threads(1)
SAMPLES = 32768
t = torch.arange(SAMPLES, dtype=torch.float64) / 48000
FRAME, STREAM = "(compressed - previous.compressed).abs()", "(test_pattern - ref_pattern).abs()"
source = inspect.getsource(modulation._modulation_stream) + "\n" + inspect.getsource(modulation._modulation_detached)
assert source.count(FRAME) == source.count(STREAM) == 1
source = source.replace(FRAME, "hold(compressed - previous.compressed, 'frame')")
source = source.replace(STREAM, "hold(test_pattern - ref_pattern, 'stream')")
mode, saved, calls, floor = "save", {}, {}, 0.0
power_backward = modulation._SafePow03Backward.forward


def floored(scale, es, out):
    """Limit the 0.3 power's slope in quiet bands. Forward values are unchanged."""
    return scale * 0.3 * (es + floor).pow(-0.7) * (es > 0) if floor else power_backward(scale, es, out)


modulation._SafePow03Backward.forward = staticmethod(floored)


def hold(value, key):
    index = calls[key] = calls.get(key, -1) + 1
    if mode == "save":
        saved[key, index] = value.detach().sign()
        return value.abs()
    return value * saved[key, index] if mode in (key, "both") else value.abs()


namespace = dict(vars(modulation), hold=hold)
exec(source, namespace)
batch._modulation = namespace["_modulation_detached"]


def gradient(preds, target, setting):
    global mode
    mode = setting
    calls.clear()
    preds = preds.clone().requires_grad_()
    feature = twof.two_f_model_details(reference=target, degraded=preds).avg_mod_diff_1b
    return torch.autograd.grad(feature, preds)[0]


for f in map(float, sys.argv[1:]):
    target = (0.3 * torch.sin(2 * math.pi * f * t) * 32768).round() / 32768
    preds = target / 2
    for setting, floor in (("neither", 0), ("frame", 0), ("stream", 0), ("both", 0), ("both", 1), ("both", 100), ("both", 1e4), ("neither", 1e4)):
        base = gradient(preds, target, "save")
        assert len({key for key, _ in saved}) == 2
        assert torch.equal(gradient(preds, target, "neither"), base)
        for h in (1e-7, 1e-5):
            cosines = []
            for seed in range(3):
                noise = torch.randn(SAMPLES, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
                other = gradient(preds + h * noise, target, setting)
                cosines.append((base @ other / (base.norm() * other.norm())).item())
            print(f"signs | {f:g} Hz | held {setting} | floor {floor:g} | noise {h:.0e} |", " ".join(f"{c:.2f}" for c in cosines), flush=True)
    # The direction is lost at 1e-5. Do slopes along the tone survive?
    floor, mode = 0, "neither"
    angle = 2 * math.pi * f * t
    directions = {"gain": preds, "phase": 0.15 * torch.cos(angle), "pitch per cent": 0.15 * torch.cos(angle) * angle * math.log(2) / 1200}
    for seed in (None, 0, 1, 2):
        noise = 0 if seed is None else 1e-5 * torch.randn(SAMPLES, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        calls.clear()
        x = (preds + noise).requires_grad_()
        g = torch.autograd.grad(twof.two_f_model_details(reference=target, degraded=x).raw, x)[0]
        print(f"slopes | {f:g} Hz | seed {seed} |", " ".join(f"{k} {(g @ v).item():.4g}" for k, v in directions.items()), flush=True)

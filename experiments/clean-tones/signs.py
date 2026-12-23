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
mode, saved, calls = "save", {}, {}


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
    base = gradient(preds, target, "save")
    assert len({key for key, _ in saved}) == 2
    for setting in ("neither", "frame", "stream", "both"):
        assert torch.equal(gradient(preds, target, setting), base) or setting != "neither"
        for h in (1e-7, 1e-5):
            cosines = []
            for seed in range(3):
                noise = torch.randn(SAMPLES, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
                other = gradient(preds + h * noise, target, setting)
                cosines.append((base @ other / (base.norm() * other.norm())).item())
            print(f"signs | {f:g} Hz | held {setting} | noise {h:.0e} |", " ".join(f"{c:.2f}" for c in cosines), flush=True)

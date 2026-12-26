"""Why does tiny noise turn the 2f modulation gradient on clean tones?

We hold the signs of a modulation absolute value, and we split the change in the
gradient at an intermediate stage. Arguments are sine frequencies in Hz,
"harmonics" or "vibrato".
"""
import inspect
import math
import sys

import torch

import torch2fmodel as twof
import torch2fmodel.batch as batch
import torch2fmodel.modulation as modulation
import torch2fmodel.temporal as temporal

torch.set_num_threads(1)
SAMPLES = 32768
t = torch.arange(SAMPLES, dtype=torch.float64) / 48000
FRAME, STREAM = "_tied_abs(compressed - previous.compressed, ", "_tied_abs(test - ref, "
source = "\n".join(inspect.getsource(getattr(modulation, name)) for name in (
    "_pattern_difference", "_modulation_stream", "_modulation_detached"))
assert source.count(FRAME) == source.count(STREAM) == 1
source = source.replace(FRAME, "hold('frame', compressed - previous.compressed, ")
source = source.replace(STREAM, "hold('stream', test - ref, ")
mode, saved, calls, floor = "save", {}, {}, 0.0
power_backward = modulation._SafePow03Backward.forward


def floored(scale, es, out):
    """Limit the 0.3 power's slope in quiet bands. Forward values are unchanged."""
    return scale * 0.3 * (es + floor).pow(-0.7) * (es > 0) if floor else power_backward(scale, es, out)


modulation._SafePow03Backward.forward = staticmethod(floored)


def hold(key, value, scale):
    """Apply the package's rule, or keep the signs of the base point. A tied value has sign 0."""
    index = calls[key] = calls.get(key, -1) + 1
    if mode == "save":
        saved[key, index] = torch.where(value.abs() > temporal._TIED * scale,
                                        value.sign(), 0.0).detach()
    if mode in (key, "both"):
        sign = saved[key, index]
        return torch.where(sign == 0, value.abs().detach(), value * sign)
    return modulation._tied_abs(value, scale)


namespace = dict(vars(modulation), hold=hold)
exec(source, namespace)
batch._modulation = namespace["_modulation_detached"]


captured = {}


def capture(stage, function, field=None):
    """Remember each value of one stage that lies on the estimate's gradient path."""
    def wrapper(*args):
        result = function(*args)
        value = getattr(result, field) if field else result
        if value.requires_grad:
            captured.setdefault(stage, []).append(value)
        return result
    return wrapper


batch._frame_power = capture("power", batch._frame_power)
batch._excitation = capture("excitation", batch._excitation, "unsmeared")


def gradient(preds, target, setting):
    """Return the feature's gradient and, per stage, its values and sensitivities."""
    global mode
    mode = setting
    calls.clear()
    captured.clear()
    preds = preds.clone().requires_grad_()
    feature = twof.two_f_model_details(reference=target, degraded=preds).avg_mod_diff_1b
    stages = {}
    for stage, values in captured.items():
        stages[stage] = preds, values, torch.autograd.grad(feature, values, retain_graph=True)
    assert set(stages) == {"power", "excitation"}
    return torch.autograd.grad(feature, preds, retain_graph=True)[0], stages


def pull(at, sensitivity):
    """Carry one point's stage sensitivities to the waveform through another point's Jacobian."""
    preds, values, _ = at
    return torch.autograd.grad(values, preds, grad_outputs=sensitivity[2], retain_graph=True)[0]


def cosine(a, b):
    return (a @ b / (a.norm() * b.norm())).item()


def noise(seed):
    return torch.randn(SAMPLES, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


SIGNALS = {
    "harmonics": (220.0, lambda t: sum(0.1 / k * torch.sin(2 * math.pi * 220 * k * t) for k in range(1, 9))),
    "vibrato": (440.0, lambda t: 0.3 * torch.sin(2 * math.pi * 440 * t + 4 * torch.sin(2 * math.pi * 5 * t))),
}

for name in sys.argv[1:]:
    if name in SIGNALS:
        f, signal = SIGNALS[name]
        label = name
    else:
        f = float(name)
        signal = lambda t, f=f: 0.3 * torch.sin(2 * math.pi * f * t)
        label = f"{f:g} Hz"
    clean, speed = torch.func.jvp(signal, (t,), (torch.ones_like(t),))
    target = (clean * 32768).round() / 32768
    preds = target / 2
    for setting, floor in (("neither", 0), ("frame", 0), ("stream", 0), ("both", 0), ("both", 1), ("both", 100), ("both", 1e4), ("neither", 1e4)):
        base = gradient(preds, target, "save")[0]
        assert len({key for key, _ in saved}) == 2
        assert torch.equal(gradient(preds, target, "both")[0], base)
        for h in (1e-7, 1e-5):
            cosines = [cosine(base, gradient(preds + h * noise(seed), target, setting)[0]) for seed in range(3)]
            print(f"signs | {label} | held {setting} | floor {floor:g} | noise {h:.0e} |", " ".join(f"{c:.2f}" for c in cosines), flush=True)
    # Split the change at a stage. "Later" moves only what follows the stage, and
    # "earlier" moves only the stage's Jacobian with respect to the waveform.
    floor = 0
    base, at_base = gradient(preds, target, "neither")
    for stage in at_base:
        assert torch.allclose(pull(at_base[stage], at_base[stage]), base, rtol=1e-9, atol=1e-12 * base.abs().max().item())
    for h in (1e-7, 1e-5):
        cosines = {}
        for seed in range(3):
            _, at_noisy = gradient(preds + h * noise(seed), target, "neither")
            for stage in at_base:
                cosines.setdefault((stage, "later"), []).append(cosine(base, pull(at_base[stage], at_noisy[stage])))
                cosines.setdefault((stage, "earlier"), []).append(cosine(base, pull(at_noisy[stage], at_base[stage])))
        for (stage, part), values in cosines.items():
            print(f"stages | {label} | {stage} | {part} moves | noise {h:.0e} |", " ".join(f"{c:.2f}" for c in values), flush=True)
    # The direction is lost at 1e-5. Do slopes along the tone survive?
    mode = "neither"
    shift = speed / (2 * (2 * math.pi * f))  # The estimate has half the signal's amplitude.
    directions = {"gain": preds, "phase": shift, "pitch per cent": shift * 2 * math.pi * f * t * math.log(2) / 1200}
    for seed in (None, 0, 1, 2):
        step = 0 if seed is None else 1e-5 * noise(seed)
        calls.clear()
        x = (preds + step).requires_grad_()
        g = torch.autograd.grad(twof.two_f_model_details(reference=target, degraded=x).raw, x)[0]
        print(f"slopes | {label} | seed {seed} |", " ".join(f"{k} {(g @ v).item():.4g}" for k, v in directions.items()), flush=True)

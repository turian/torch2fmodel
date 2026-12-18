"""Descent sanity, dead-zone map and ascent soak for waveform gradients.

Run from the repository root, one section at a time (each takes seconds):

    uv run --locked python experiments/gradient-direction/probe.py descent [seed]
    uv run --locked python experiments/gradient-direction/probe.py deadzones [seed]
    uv run --locked python experiments/gradient-direction/probe.py soak noise|tone START [--straight-through]

START is atten1 or atten6. --straight-through replaces torch.trunc by
x + (trunc(x) - x).detach() for the whole run. This leaves every forward
value unchanged and is an intervention, not a proposed default.
Findings: https://github.com/turian/torch2fmodel/issues/333#issuecomment-7781657580
"""
import math
import sys

import torch

import torch2fmodel as twof
from torch2fmodel.batch import features_batch
from torch2fmodel.score import score_from_features


def target(samples=48000, seed=0, peak=0.25):
    """Seeded noise, smoothed by an 8-tap mean, with a 4 Hz envelope, on the PCM16 grid."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.conv1d(torch.randn(1, 1, samples, generator=rng, dtype=torch.float64),
                                   torch.full((1, 1, 8), 1 / 8, dtype=torch.float64), padding=4)[0, 0, :samples]
    t = torch.arange(samples, dtype=torch.float64) / 48000
    x = x / x.abs().max() * peak * (0.6 + 0.4 * torch.sin(8 * math.pi * t))
    return (x * 32768).round() / 32768


def lowpass(x, hz):
    spectrum = torch.fft.rfft(x)
    spectrum[torch.fft.rfftfreq(x.numel(), 1 / 48000, dtype=torch.float64) > hz] = 0
    return torch.fft.irfft(spectrum, n=x.numel())


def degradations(ref, seed):
    rng = torch.Generator().manual_seed(seed + 1)
    noise = torch.randn(ref.numel(), generator=rng, dtype=torch.float64)
    t = torch.arange(ref.numel(), dtype=torch.float64) / 48000
    rms, peak = ref.square().mean().sqrt(), ref.abs().max()
    out = {f"attenuated {db} dB": ref * 10 ** (-db / 20) for db in (0.5, 1, 3, 6, 12)}
    out.update({f"boosted {db} dB": ref * 10 ** (db / 20) for db in (1, 3)})
    out.update({f"noise {snr} dB SNR": ref + noise * rms * 10 ** (-snr / 20) for snr in (40, 35, 30, 25, 20, 10, -20)})
    out.update({f"1 kHz tone {lvl} dB re RMS": ref + rms * 10 ** (lvl / 20) * math.sqrt(2)
                * torch.sin(2 * math.pi * 1000 * t) for lvl in (-30, -20, -10)})
    out.update({f"clipped at {f:.0%} of peak": ref.clamp(-f * peak, f * peak) for f in (0.7, 0.5, 0.3)})
    out.update({f"low-pass {hz} Hz": lowpass(ref, hz) for hz in (8000, 4000)})
    return {name: x.clamp(-1, 1) for name, x in out.items()}


def evaluate(ref, preds, what="raw", grad=True):
    """Value of raw, clipped, mod (AvgModDiff1B) or adb (ADBB) and its gradient in normalized units."""
    x = preds.detach().clone().requires_grad_(grad)
    pcm = (ref * 32768).round().clamp_max(32767).short()[None, None]
    features = features_batch(pcm, (x[None, None] * 32768).clamp_max(32767))
    scores = score_from_features(*features)
    value = {"raw": scores.raw, "clipped": scores.clipped,
             "mod": features.avg_mod_diff_1b, "adb": features.adb_b}[what][0]
    if not grad:
        return value.item(), None
    g, = torch.autograd.grad(value, x)
    return value.item(), g


def straight_through():
    trunc = torch.trunc
    torch.trunc = lambda x: x + (trunc(x) - x).detach()


def descent(seed):
    ref = target(seed=seed)
    print(f"identity raw {evaluate(ref, ref, grad=False)[0]:.3f}")
    print("prediction | raw | autograd along (target - prediction) | secant 1% | 10% | 50% "
          "| ADBB autograd | ADBB secant 1%")
    for name, preds in degradations(ref, seed).items():
        d = ref - preds
        raw, g = evaluate(ref, preds)
        adb, ga = evaluate(ref, preds, "adb")
        secants = [(evaluate(ref, preds + s * d, grad=False)[0] - raw) / s for s in (0.01, 0.1, 0.5)]
        adb_secant = (evaluate(ref, preds + 0.01 * d, "adb", grad=False)[0] - adb) / 0.01
        print(f"{name} | {raw:.3f} | {(g * d).sum().item():+.4f} | "
              + " | ".join(f"{s:+.3f}" for s in secants) + f" | {(ga * d).sum().item():+.4f} | {adb_secant:+.4f}")


def deadzones(seed):
    ref = target(seed=seed)
    print("prediction | raw | clipped | nonzero clipped-gradient entries | raw-gradient norm")
    for name, preds in degradations(ref, seed).items():
        raw, g = evaluate(ref, preds)
        clipped, gc = evaluate(ref, preds, "clipped")
        print(f"{name} | {raw:.3f} | {clipped:.3f} | {gc.count_nonzero().item()} | {g.norm().item():.3e}")


def soak(kind, start, steps=100, lr=3e-5):
    samples = 32768
    if kind == "tone":
        t = torch.arange(samples, dtype=torch.float64) / 48000
        ref = (0.15 * torch.sin(2 * math.pi * 1000 * t) + 0.15 * torch.sin(2 * math.pi * 2210 * t + 1))
        ref = (ref * 32768).round() / 32768
    else:
        ref = target(samples)
    preds = (ref * {"atten1": 10 ** (-1 / 20), "atten6": 0.5}[start]).requires_grad_()
    optimizer = torch.optim.Adam([preds], lr=lr)
    for i in range(steps + 1):
        raw, g = evaluate(ref, preds)
        if i % 20 == 0:
            x = preds.detach()
            snr = 10 * math.log10(ref.square().sum() / (x - ref).square().sum())
            level = 20 * math.log10(x.norm() / ref.norm())
            print(f"step {i}: raw {raw:.3f}, SNR to target {snr:.2f} dB, level {level:+.2f} dB")
        optimizer.zero_grad()
        preds.grad = -g
        optimizer.step()
        with torch.no_grad():
            preds.clamp_(-1, 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    command, args = sys.argv[1], sys.argv[2:]
    if "--straight-through" in args:
        args.remove("--straight-through")
        straight_through()
    if command == "soak":
        soak(*args)
    else:
        {"descent": descent, "deadzones": deadzones}[command](int(args[0]) if args else 0)

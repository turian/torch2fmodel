"""Gradient orientation on two stationary sinusoids, following Turian and Henry (2020), section 3.3.

https://arxiv.org/abs/2012.04572
Run one shard with `orientation.py SHARD SHARDS`. Combine saved output with `orientation.py total FILE`.
"""
import json
import math
import sys
from collections import Counter

import torch

TRIALS, SEED, CONDITIONS = 1000, 2020, ("pitch", "pitch30", "pitch600", "level", "level2", "level10")
# Table 1 of the paper, used to check this reimplementation.
PUBLISHED = {"spectrogram": (0.617, 0.574, 0.695, 0.535, 0.518, 0.514), "MSS": (0.771, 0.905, 0.978, 0.550, 0.530, 0.531)}


def sine(octave, level, phase, rate, samples, dtype):
    """Level follows equation 4 as printed, 25 log10 of the amplitude."""
    t = torch.arange(samples, dtype=torch.float64) / rate
    return (10 ** (level / 25) * torch.cos(2 * math.pi * 2**octave * t + phase)).to(dtype)


def spectrogram(x, y, sizes):
    total = 0
    for size in sizes:
        window = torch.hann_window(size, dtype=x.dtype)
        a, b = (torch.stft(v, size, size // 4, window=window, return_complex=True).abs() for v in (x, y))
        total = total + (a - b).abs().mean() / len(sizes)
    return total


def two_f(x, y):
    import torch2fmodel

    details = torch2fmodel.two_f_model_details(reference=y, degraded=x)
    return {"2f": -details.raw, "2f modulation": details.avg_mod_diff_1b, "2f distortion": details.adb_b}


def two_f_pass_through(x, y):
    trunc = torch.trunc
    torch.trunc = lambda v: v + (trunc(v) - v).detach()
    try:
        return {f"{name}, truncation passed through": value for name, value in two_f(x, y).items()}
    finally:
        torch.trunc = trunc


def zimtohrli(x, y):
    import torchzimtohrli

    return {"Zimtohrli": torchzimtohrli.zimtohrli(x, y)}


# Distance, sample rate, samples, dtype and level offset. The offset keeps the
# +10 dB perturbation inside [-1, 1] for the two scorers.
DISTANCES = (
    (lambda x, y: {"spectrogram": spectrogram(x, y, (2048,))}, 44100, 44100, torch.float64, 0),
    (lambda x, y: {"MSS": spectrogram(x, y, (2048, 1024, 512, 256, 128, 64))}, 44100, 44100, torch.float64, 0),
    (two_f, 48000, 48000, torch.float64, -10),
    (two_f_pass_through, 48000, 48000, torch.float64, -10),
    (zimtohrli, 48000, 16384, torch.float32, -10),
)


def run(shard, shards):
    torch.set_num_threads(1)
    draws = torch.rand(TRIALS, 6, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64)
    low, high = math.log2(30), math.log2(4000)
    right, ties = Counter(), Counter()
    for row in draws[shard::shards].tolist():
        o0, o1 = (low + (high - low) * v for v in row[:2])
        l0, l1 = (-25 * v for v in row[2:4])
        p0, p1 = (2 * math.pi * v for v in row[4:])
        up, louder = math.copysign(1, o1 - o0), math.copysign(1, l1 - l0)
        for distance, rate, samples, dtype, offset in DISTANCES:
            def make(o, level, phase):
                return sine(o, level + offset, phase, rate, samples, dtype)
            target = make(o0, l0, p0)
            octave, level = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (o1, l1))
            near = distance(make(octave, level, p1), target)
            for name, value in near.items():
                slopes = torch.autograd.grad(value, (octave, level), retain_graph=True)
                for key, slope, sign in zip(("pitch", "level"), slopes, (up, louder), strict=True):
                    right[f"{name}|{key}"] += bool(slope * sign > 0)
                    ties[f"{name}|{key}"] += bool(slope == 0)
            if distance is two_f_pass_through:
                continue
            with torch.no_grad():
                far = {"pitch30": make(o1 + up * 30 / 1200, l1, p1), "pitch600": make(o1 + up * 0.5, l1, p1),
                       "level2": make(o1, l1 + 2 * louder, p1), "level10": make(o1, l1 + 10 * louder, p1)}
                for key, x in far.items():
                    for name, value in distance(x, target).items():
                        right[f"{name}|{key}"] += bool(near[name] < value)
                        ties[f"{name}|{key}"] += bool(near[name] == value)
    print("orientation", json.dumps({"trials": len(draws[shard::shards]), "right": right, "ties": ties}), flush=True)


def total(path):
    trials, right, ties = 0, Counter(), Counter()
    for line in open(path):
        if "orientation {" in line:
            part = json.loads(line[line.index("{"):])
            trials += part["trials"]
            right.update(part["right"])
            ties.update(part["ties"])
    assert trials == TRIALS, trials
    print("| Distance | Pitch, gradient | Pitch, 30 cents | Pitch, 600 cents | Level, gradient | Level, 2 dB | Level, 10 dB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in dict.fromkeys(key.split("|")[0] for key in right):
        values = [right.get(f"{name}|{c}", None) for c in CONDITIONS]
        print(f"| {name} |", " | ".join("" if v is None else f"{v / trials:.3f}" for v in values), "|")
        if name in PUBLISHED:
            print(f"| {name}, published |", " | ".join(f"{v:.3f}" for v in PUBLISHED[name]), "|")
    print("Ties:", {key: value for key, value in ties.items() if value})


if sys.argv[1] == "total":
    total(sys.argv[2])
else:
    run(int(sys.argv[1]), int(sys.argv[2]))

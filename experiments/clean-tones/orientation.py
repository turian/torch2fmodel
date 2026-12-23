"""Gradient orientation on two stationary sinusoids, following Turian and Henry (2020), section 3.3.

https://arxiv.org/abs/2012.04572
paper.py reruns the paper's own spectrogram distances with its original settings.
Run one shard with `orientation.py SHARD SHARDS`. Combine saved output with `orientation.py total FILE`.
"""
import json
import math
import sys
from collections import Counter

TRIALS, SEED = 1000, 2020
# The "same" conditions give both tones one level. The paper always draws two.
CONDITIONS = ("pitch", "pitch30", "pitch600", "level", "level2", "level10", "same", "same30", "same600")


def sine(octave, level, phase, rate, samples, dtype):
    """Level follows equation 4 as printed, 25 log10 of the amplitude."""
    import torch

    t = torch.arange(samples, dtype=torch.float64) / rate
    return (10 ** (level / 25) * torch.cos(2 * math.pi * 2**octave * t + phase)).to(dtype)


def two_f(x, y):
    import torch2fmodel

    details = torch2fmodel.two_f_model_details(reference=y, degraded=x)
    return {"2f": -details.raw, "2f modulation": details.avg_mod_diff_1b, "2f distortion": details.adb_b}


def two_f_pass_through(x, y):
    import torch

    trunc = torch.trunc
    torch.trunc = lambda v: v + (trunc(v) - v).detach()
    try:
        return {f"{name}, truncation passed through": value for name, value in two_f(x, y).items()}
    finally:
        torch.trunc = trunc


def zimtohrli(x, y):
    import torchzimtohrli

    return {"Zimtohrli": torchzimtohrli.zimtohrli(x, y)}


# Both scorers take 48 kHz. This offset keeps the +10 dB step inside [-1, 1].
RATE, OFFSET = 48000, -10


def run(shard, shards):
    import torch

    torch.set_num_threads(1)
    # Zimtohrli gradients stop at 16,384 samples.
    distances = ((two_f, 48000, torch.float64), (two_f_pass_through, 48000, torch.float64), (zimtohrli, 16384, torch.float32))
    draws = torch.rand(TRIALS, 6, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64)
    low, high = math.log2(30), math.log2(4000)
    right, ties, close = Counter(), Counter(), Counter()
    for row in draws[shard::shards].tolist():
        o0, o1 = (low + (high - low) * v for v in row[:2])
        l0, l1 = (-25 * v for v in row[2:4])
        p0, p1 = (2 * math.pi * v for v in row[4:])
        up, louder = math.copysign(1, o1 - o0), math.copysign(1, l1 - l0)
        trial = Counter()
        for distance, samples, dtype in distances:
            def make(o, level, phase):
                return sine(o, level + OFFSET, phase, RATE, samples, dtype)

            def count(key, near, value):
                for name, far in value.items():
                    trial[f"{name}|{key}"] += bool(near[name] < far)
                    ties[f"{name}|{key}"] += bool(near[name] == far)

            target = make(o0, l0, p0)
            for start, keys in ((l1, ("pitch", "level")), (l0, ("same",))):
                octave, level = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (o1, start))
                near = distance(make(octave, level, p1), target)
                for name, value in near.items():
                    slopes = torch.autograd.grad(value, (octave, level), retain_graph=True)
                    for key, slope, sign in zip(keys, slopes, (up, louder), strict=False):
                        trial[f"{name}|{key}"] += bool(slope * sign > 0)
                        ties[f"{name}|{key}"] += bool(slope == 0)
                if distance is two_f_pass_through:
                    continue
                with torch.no_grad():
                    for step in (30, 600):
                        count(f"{keys[0]}{step}", near, distance(make(o1 + up * step / 1200, start, p1), target))
                    for step in (2, 10) if "level" in keys else ():
                        count(f"level{step}", near, distance(make(o1, l1 + step * louder, p1), target))
        right.update(trial)
        if abs(o1 - o0) <= 1:
            close.update(trial, pairs=1)
    print("orientation", json.dumps({"trials": len(draws[shard::shards]), "right": right, "ties": ties, "close": close}), flush=True)


def total(path):
    trials, right, ties, close = 0, Counter(), Counter(), Counter()
    for line in open(path):
        if "orientation {" in line:
            part = json.loads(line[line.index("{"):])
            trials += part["trials"]
            right.update(part["right"])
            ties.update(part["ties"])
            close.update(part["close"])
    assert trials == TRIALS, trials
    for title, count, counts in (("All pairs", trials, right), ("Pairs within an octave", close.pop("pairs"), close)):
        print(f"{title}: {count}")
        print("| Distance |", " | ".join(CONDITIONS), "|")
        print("| --- |", " | ".join("---:" for _ in CONDITIONS), "|")
        for name in dict.fromkeys(key.split("|")[0] for key in right):
            values = [counts[f"{name}|{c}"] / count if f"{name}|{c}" in right else None for c in CONDITIONS]
            print(f"| {name} |", " | ".join("" if v is None else f"{v:.3f}" for v in values), "|")
    print("Ties:", {key: value for key, value in ties.items() if value})


if sys.argv[1] == "total":
    total(sys.argv[2])
else:
    run(int(sys.argv[1]), int(sys.argv[2]))

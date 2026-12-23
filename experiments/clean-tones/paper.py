"""Rerun the pitch and level test of Turian and Henry (2020) with the settings of its original code.

The first variant uses those settings. Each other variant changes one of them.
Run one shard with `paper.py SHARD SHARDS`. Combine saved output with `paper.py total FILE`,
which fails if the original settings miss a published accuracy by more than TOLERANCE.
"""
import json
import math
import random
import sys
from collections import Counter

SIZES = (2048, 1024, 512, 256, 128, 64)
KEYS = ("pitch", "pitch30", "pitch600", "level", "level2", "level10")
PUBLISHED = {"spectrogram": (0.617, 0.574, 0.695, 0.535, 0.518, 0.514), "MSS": (0.771, 0.905, 0.978, 0.550, 0.530, 0.531)}
TRIALS, RATE, OCTAVES = 1000, 44100, math.log2(4000 / 30)
ORIGINAL = {"bits": 32, "seconds": 2.5, "power": 2, "center": False, "new_phases": True}
VARIANTS = {
    "original settings": {},
    "64-bit": {"bits": 64},
    "same phases for both distances": {"new_phases": False},
    "64-bit and same phases": {"bits": 64, "new_phases": False},
    "magnitudes, not squares": {"power": 1},
    "one-second clips": {"seconds": 1.0},
    "mirrored edges": {"center": True},
}
# Two independent runs of 1,000 trials differ by less than this 95% of the time, at worst.
TOLERANCE = 1.96 * math.sqrt(2 * 0.25 / TRIALS)


def total(path):
    trials, right = 0, Counter()
    for line in open(path):
        if "paper {" in line:
            part = json.loads(line[line.index("{"):])
            trials += part["trials"]
            right.update(part["right"])
    assert trials == TRIALS, trials
    print(f"Largest gap expected from sampling alone: {TOLERANCE:.3f}")
    missed = []
    for distance, published in PUBLISHED.items():
        print(f"{distance + ', published':46s}", " ".join(f"{v:.3f}" for v in published))
        for variant in VARIANTS:
            got = [right[f"{distance}|{variant}|{key}"] / trials for key in KEYS]
            gap = max(abs(a - b) for a, b in zip(got, published, strict=True))
            print(f"{distance + ', ' + variant:46s}", " ".join(f"{v:.3f}" for v in got), f"gap {gap:.3f}")
            if variant == "original settings" and gap > TOLERANCE:
                missed.append(distance)
    if missed:
        sys.exit(f"The original settings do not reproduce: {', '.join(missed)}")


def draw(pitch_step, level_step):
    """Draw pitches and levels in 0 to 1, again whenever the step away from the target leaves that range."""
    rows = []
    while len(rows) < TRIALS:
        f0, a0, f1, a1 = (random.random() for _ in range(4))
        f2, a2 = f1 + math.copysign(pitch_step, f1 - f0), a1 + math.copysign(level_step, a1 - a0)
        if 0 <= f2 <= 1 and 0 <= a2 <= 1:
            rows.append((f0, a0, f1, a1, f2, a2, [2 * math.pi * random.random() for _ in range(4)]))
    return rows


def run(shard, shards):
    import torch

    torch.set_num_threads(1)
    random.seed(2020)
    steps = {("pitch30", "level2"): draw(30 / 1200 / OCTAVES, 2 / 25), ("pitch600", "level10"): draw(600 / 1200 / OCTAVES, 10 / 25)}
    slopes = draw(0, 0)
    right = Counter()
    for variant, change in VARIANTS.items():
        bits, seconds, power, center, new_phases = (ORIGINAL | change).values()
        dtype = {32: torch.float32, 64: torch.float64}[bits]
        t = torch.linspace(0, seconds, round(RATE * seconds), dtype=dtype)
        windows = {n: torch.hann_window(n, periodic=False, dtype=torch.float64).to(dtype) for n in SIZES}

        def features(pitch, level, phase):
            pitch, level = (torch.as_tensor(v, dtype=dtype) for v in (pitch, level))
            x = torch.cos(math.pi * t * (2 ** (pitch * OCTAVES) * 30) * 2 + phase) * 10 ** ((level * 25 - 25) / 20)
            out = {}
            for n in SIZES:
                z = torch.stft(x, n, n // 4, window=windows[n], center=center, return_complex=True)
                out[n] = z.real**2 + z.imag**2 if power == 2 else z.abs()
            return out

        def distances(a, b):
            gaps = {n: (a[n] - b[n]).abs().mean() for n in SIZES}
            return {"spectrogram": gaps[2048], "MSS": sum(gaps.values())}

        def add(key, results):
            for distance, correct in results.items():
                right[f"{distance}|{variant}|{key}"] += bool(correct)

        with torch.no_grad():
            for (pitch_key, level_key), rows in steps.items():
                for f0, a0, f1, a1, f2, a2, (p0, p1, p2, p3) in rows[shard::shards]:
                    if not new_phases:
                        p2, p3 = p0, p1
                    near, target = distances(features(f0, a0, p0), features(f1, a1, p1)), features(f0, a0, p2)
                    for key, moved in ((pitch_key, (f2, a1)), (level_key, (f1, a2))):
                        far = distances(target, features(*moved, p3))
                        add(key, {name: near[name] < far[name] for name in near})
        for f0, a0, f1, a1, _, _, (p0, p1, *_) in slopes[shard::shards]:
            pitch, level = (torch.tensor(v, dtype=dtype, requires_grad=True) for v in (f1, a1))
            for name, value in distances(features(f0, a0, p0), features(pitch, level, p1)).items():
                by_pitch, by_level = torch.autograd.grad(value, (pitch, level), retain_graph=True)
                add("pitch", {name: by_pitch * (f1 - f0) > 0})
                add("level", {name: by_level * (a1 - a0) > 0})
    print("paper", json.dumps({"trials": len(slopes[shard::shards]), "right": right}), flush=True)


if sys.argv[1] == "total":
    total(sys.argv[2])
else:
    run(int(sys.argv[1]), int(sys.argv[2]))

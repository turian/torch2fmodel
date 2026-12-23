"""Search the settings Turian and Henry (2020) leave open for their published spectrogram accuracies.

Only the paper's own spectrogram distances run here, so the choice cannot depend on 2f or Zimtohrli.
Run one shard with `calibrate.py SHARD SHARDS`. Combine saved output with `calibrate.py total FILE`.
"""
import json
import math
import sys
from collections import Counter

SIZES = (2048, 1024, 512, 256, 128, 64)
KEYS = ("pitch", "pitch30", "pitch600", "level", "level2", "level10")
PUBLISHED = {"spectrogram": (0.617, 0.574, 0.695, 0.535, 0.518, 0.514), "MSS": (0.771, 0.905, 0.978, 0.550, 0.530, 0.531)}
TRIALS, LENGTHS = 1000, (2048, 4096, 8192, 16384, 44100)


def total(path):
    trials, right = 0, Counter()
    for line in open(path):
        if "calibrate {" in line:
            part = json.loads(line[line.index("{"):])
            trials += part["trials"]
            right.update(part["right"])
    assert trials == TRIALS, trials
    rows = []
    for name in {key.rsplit("|", 1)[0] for key in right}:
        got = [right[f"{name}|{key}"] / trials for key in KEYS]
        gap = max(abs(a - b) for a, b in zip(got, PUBLISHED[name.split("|")[0]], strict=True))
        rows.append((name.split("|")[0], gap, name, got))
    for _, gap, name, got in sorted(rows):
        print(f"{gap:.3f} {name:52s}", " ".join(f"{v:.3f}" for v in got))


def run(shard, shards):
    import torch

    torch.set_num_threads(1)
    windows = {n: torch.hann_window(n, dtype=torch.float64) for n in SIZES}

    def features(x, center):
        return {n: torch.stft(x, n, n // 4, window=windows[n], center=center, return_complex=True).abs() for n in SIZES}

    def distances(x, target, center):
        a, b = features(x, center), target
        out = {}
        for power in (1, 2):
            gaps = {n: (a[n] ** power - b[n] ** power).abs().mean() for n in SIZES}
            out[f"spectrogram|power {power}"] = gaps[2048]
            # Dividing by nothing, by the window's L2 norm or by its sum changes how scales are weighted.
            for label, scale in (("none", 0), ("L2", 0.5), ("sum", 1)):
                out[f"MSS|power {power}|norm {label}"] = sum(g / n ** (scale * power) for n, g in gaps.items())
        return out

    draws = torch.rand(TRIALS, 6, generator=torch.Generator().manual_seed(2020), dtype=torch.float64)
    low, high = math.log2(30), math.log2(4000)
    right = Counter()
    for row in draws[shard::shards].tolist():
        o0, o1 = (low + (high - low) * v for v in row[:2])
        l0, l1 = (-25 * v for v in row[2:4])
        p0, p1 = (2 * math.pi * v for v in row[4:])
        up, louder = math.copysign(1, o1 - o0), math.copysign(1, l1 - l0)
        for samples in LENGTHS:
            t = torch.arange(samples, dtype=torch.float64) / 44100

            def make(octave, level, phase):
                return 10 ** (level / 25) * torch.cos(2 * math.pi * 2**octave * t + phase)

            for center in (True, False):
                target = features(make(o0, l0, p0), center)
                octave, level = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (o1, l1))
                near = distances(make(octave, level, p1), target, center)
                tag = f"samples {samples}|center {center}"
                for name, value in near.items():
                    slopes = torch.autograd.grad(value, (octave, level), retain_graph=True)
                    for key, slope, sign in zip(("pitch", "level"), slopes, (up, louder), strict=True):
                        right[f"{name}|{tag}|{key}"] += bool(slope * sign > 0)
                with torch.no_grad():
                    for key, x in {"pitch30": make(o1 + up * 30 / 1200, l1, p1), "pitch600": make(o1 + up * 0.5, l1, p1),
                                   "level2": make(o1, l1 + 2 * louder, p1), "level10": make(o1, l1 + 10 * louder, p1)}.items():
                        for name, value in distances(x, target, center).items():
                            right[f"{name}|{tag}|{key}"] += bool(near[name] < value)
    print("calibrate", json.dumps({"trials": len(draws[shard::shards]), "right": right}), flush=True)


if sys.argv[1] == "total":
    total(sys.argv[2])
else:
    run(int(sys.argv[1]), int(sys.argv[2]))

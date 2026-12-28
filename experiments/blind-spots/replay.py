"""Replay https://github.com/turian/torch2fmodel/issues/325 on pinned McGill and on our scorer,
and the same flaw early and late in a clip.

Both programs receive identical PCM16 samples. `--ours OUT` needs no Octave: it checks the
published scores and writes the predictions. `--mcgill ARCHIVE` replays them in GNU Octave.
"""
import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import queue
import sys
import tempfile
import wave

import torch
from torch2fmodel import two_f_model
from torch2fmodel.batch import features_batch, score_batch
from torch2fmodel.waveform import features, score

HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE / "predictions.json"
# The budgets of experiments/octave-fuzz and experiments/mono.
BUDGET = {"adb": 1e-9, "mod": 1e-8, "raw": 4e-8}
IDENTITY_RAW = 118.53089282462454
T, RAMP = 48000, 4096
LEAD, FLAW = 24576, 19200  # The samples that AvgModDiff1B skips, and 0.4 s.
OFFSETS = (0, 1, 2, 3, 5, 8, 16, 64, 128, 256, 384, 512, 640, 768, 896, 1023, 1024)
TONES = ("DC ramped", "DC hard", 10, 20, 40, 80, 160, 1000, 4000, 12000, 17000, 18000, 18500, 20000, 22000, 23500)
# Clipped scores from the issue, in the order of TONES.
PUBLISHED = {
    0.01: (100, 100, 100, 100, 100, 81.16, 69.42, 73.11, 84.86, 93.05, 100, 100, 100, 100, 100, 100),
    0.1: (100, 100, 100, 100, 85.30, 59.24, 49.58, 47.98, 49.15, 57.95, 77.15, 88.55, 100, 100, 100, 100),
    0.3: (100, 93.20, 90.63, 100, 72.43, 51.07, 41.31, 36.86, 32.91, 46.27, 68.15, 77.82, 100, 100, 100, 100),
}
# (samples, seed, level in dB): published score. Seed 0 reproduces the short clips, whose seed the issue omits.
SEARCHES = {(32768, 0, -60): 100, (32768, 0, -55): 100, (32768, 0, -50): 80.21, (32768, 0, -45): 60.64,
            (32768, 0, -35): 36.60, (48000, 0, -45): 67.00, (48000, 1, -45): 67.10}


def half_second_pairs(x):
    """The same flaws in 0.05-0.45 s and in 0.55-0.95 s of x, then again after a silent lead-in."""
    n = torch.arange(FLAW, dtype=torch.float64)
    fade = torch.sin(math.pi * n / FLAW) ** 0.25
    noise = torch.randn(FLAW, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    flaws = {"noise at -15 dB": lambda s: noise * s.square().mean().sqrt() * 10 ** (-15 / 20),
             "20 Hz flutter": lambda s: 0.2 * s * torch.sin(2 * math.pi * 20 * n / 48000),
             "drop of 20 dB": lambda s: -0.9 * s}
    rows = []
    for lead in (0, LEAD):
        for name, flaw in flaws.items():
            for place, start in (("early", 2400), ("late", 26400)):
                y = x.clone()
                y[start:start + FLAW] += fade * flaw(x[start:start + FLAW])
                rows.append((f"{place} {name}" + " after a silent lead-in" * bool(lead),
                             torch.nn.functional.pad(y, (lead, 0)), torch.nn.functional.pad(x, (lead, 0)), None))
    return rows


def generated():
    """The issue's script, with the same generator and the same order of draws."""
    g = torch.Generator().manual_seed(7)
    t = torch.arange(T, dtype=torch.float64) / 48000
    f = 150 * 2 ** (5 * torch.rand(4, generator=g, dtype=torch.float64))
    phase = 2 * math.pi * torch.rand(4, 1, generator=g, dtype=torch.float64)
    envelope = 1 + 0.5 * torch.sin(2 * math.pi * 4 * t)
    x = 0.12 * envelope * torch.sin(2 * math.pi * f[:, None] * t + phase).sum(0)
    x = x + 0.02 * torch.randn(T, generator=g, dtype=torch.float64)
    ramp = torch.ones(T, dtype=torch.float64)
    w = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(RAMP, dtype=torch.float64) / RAMP)
    ramp[:RAMP], ramp[-RAMP:] = w, w.flip(0)
    rows = [("identity", x, x, 100)]
    for level, expected in PUBLISHED.items():
        for tone, value in zip(TONES, expected, strict=True):
            if tone == "DC ramped":
                add = level * ramp
            elif tone == "DC hard":
                add = level * torch.ones(T, dtype=torch.float64)
            else:
                add = level * ramp * torch.sin(2 * math.pi * tone * t)
            name = tone if isinstance(tone, str) else f"{tone} Hz"
            rows.append((f"{name} at {level}", x + add, x, value))
    y = (x + 0.03 * torch.randn(T, generator=g, dtype=torch.float64)).clamp(-1, 1)
    rows += [("-x against x", -x, x, 100), ("y against x", y, x, 33.6454339238), ("-y against x", -y, x, 33.6454339238),
             ("-y against -x", -y, -x, 33.6454339238), ("reversed y against reversed x", y.flip(0), x.flip(0), 34.5818256007),
             ("stereo [x, -x] against [x, x]", torch.stack([x, -x]), torch.stack([x, x]), 100)]
    hop = {0.03: {0: 34.261, 1023: 34.495, 1024: 34.493}, 0.1: {0: 14.555, 1023: 14.732, 1024: 14.731}}
    for level, expected in hop.items():
        noisy = x + level * torch.randn(T, generator=g, dtype=torch.float64)
        for k in OFFSETS:
            rows.append((f"noise {level} after {k} zeros", torch.nn.functional.pad(noisy, (k, 0)),
                         torch.nn.functional.pad(x, (k, 0)), expected.get(k)))
    return rows + half_second_pairs(x)


def search(case):
    """The issue's gradient search. Return its best perturbation and one random draw of the same power."""
    torch.set_num_threads(1)
    samples, seed, level = case
    x = generated()[0][1][:samples]
    fixed = (x * 32768).round().clamp_max(32767).short()[None, None]
    freq = torch.fft.rfftfreq(samples, 1 / 48000)
    band = ((freq >= 100) & (freq <= 17000)).double()
    scale = x.square().mean().sqrt() * 10 ** (level / 20)
    g = torch.Generator().manual_seed(seed)

    def project(v):
        v = torch.fft.irfft(torch.fft.rfft(v) * band, n=samples)
        return v * (scale / v.square().mean().sqrt())

    draws = [project(torch.randn(samples, generator=g, dtype=torch.float64)) for _ in range(5)]
    delta = project(torch.randn(samples, generator=g, dtype=torch.float64))
    best, found = math.inf, None
    for _ in range(200):
        d = delta.clone().requires_grad_()
        value = score_batch(fixed, ((x + d) * 32768).clamp_max(32767)[None, None]).raw[0]
        grad, = torch.autograd.grad(value, d)
        if value.item() < best:
            best, found = value.item(), delta.clone()
        if grad.abs().max() == 0:
            break
        delta = project(delta - 0.5 * scale * grad / grad.square().mean().sqrt())
    label = f"{level} dB, {samples} samples, seed {seed}"
    return [(f"search {label}", x + found, x, SEARCHES[case]), (f"random {label}", x + draws[0], x, 100)]


def counts(signal):
    return (signal * 32768).round().clamp(-32768, 32767).short().reshape(-1, signal.shape[-1])


def digest(pcm):
    return hashlib.sha256(array("h", pcm.T.flatten().tolist()).tobytes()).hexdigest()


def ours(row):
    name, estimate, reference, published = row
    p, r = counts(estimate), counts(reference)
    feats, value = features(r, p), score(r, p)
    batch_feats, batch = features_batch(r[None], p[None]), score_batch(r[None], p[None])
    result = {"name": name, "reference": digest(r), "estimate": digest(p), "adb": feats.adb_b.item(),
              "mod": feats.avg_mod_diff_1b.item(), "raw": value.raw.item(), "clipped": value.clipped.item()}
    spread = max(abs(result["adb"] - batch_feats.adb_b.item()), abs(result["mod"] - batch_feats.avg_mod_diff_1b.item()),
                 abs(result["raw"] - batch.raw.item()))
    assert spread <= 1e-12, (name, "scalar and batch disagree", spread)
    # The published numbers used the unrounded estimate. Rounding it to PCM16 is a separate, reported change.
    unrounded = two_f_model(estimate, reference, **({"channel_dim": -2} if estimate.ndim == 2 else {})).item()
    result["unrounded"] = unrounded
    result["published"] = published
    if published is not None:
        result["reproduced"] = abs(unrounded - published) <= (5.1e-3 if published < 100 else 0)
        if name.startswith("noise"):
            result["reproduced"] = abs(unrounded - published) <= 5.1e-4
        elif "y against" in name:
            result["reproduced"] = abs(unrounded - published) <= 1e-8
    return result, r, p


def write_wav(path, pcm):
    samples = array("h", pcm.T.flatten().tolist())
    assert sys.byteorder == "little"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((pcm.shape[0], 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())
    return path


def mcgill(scored, archive, jobs):
    """Score every pair in pinned Octave through the fuzzer's unchanged worker."""
    sys.path.insert(0, str(HERE.parent / "octave-fuzz"))
    from mcgill import WORKER_SCRIPT, stage_mcgill
    from protocol import PersistentOctaveWorker, build_octave_command

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source, shims = stage_mcgill(archive, root / "mcgill")
        idle = queue.Queue()
        workers = [PersistentOctaveWorker(build_octave_command(WORKER_SCRIPT, shims), cwd=source) for _ in range(jobs)]
        for worker in workers:
            worker.start()
            idle.put(worker)

        def run(item):
            index, (_, reference, estimate) = item
            pair = write_wav(root / f"{index}-r.wav", reference), write_wav(root / f"{index}-p.wav", estimate)
            worker = idle.get()
            try:
                return worker.eval_pair(*pair)
            finally:
                idle.put(worker)
        try:
            with ThreadPoolExecutor(jobs) as pool:
                found = list(pool.map(run, enumerate(scored)))
            print("Octave", workers[0].octave_version)
        finally:
            for worker in workers:
                worker.close()
    return [{"adb": m.adb, "mod": m.avg_mod_diff_1b, "raw": m.raw_score, "clipped": m.clipped_score} for m in found]


def agrees(a, b):
    return all(math.isfinite(a[k]) and math.isfinite(b[k]) and abs(a[k] - b[k]) <= limit for k, limit in BUDGET.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, metavar="OUT")
    parser.add_argument("--mcgill", type=Path, metavar="ARCHIVE")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = generated()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows += [row for pair in pool.map(search, SEARCHES) for row in pair]
        scored = [ours(row) for row in rows]
    mine = [row for row, _, _ in scored]
    failures = [f"published score not reproduced: {row['name']}: {row['unrounded']} != {row['published']}"
                for row in mine if row.get("reproduced") is False and not row["name"].startswith("search")]
    table = mine[1:1 + 16 * len(PUBLISHED)]
    print(f"{sum(row['reproduced'] for row in table)}/{len(table)} published tone scores reproduced; torch {torch.__version__}")
    if args.ours:
        args.ours.write_text(json.dumps(mine, indent=1) + "\n")
    else:
        for new, old in zip(mine, json.loads(PREDICTIONS.read_text()), strict=True):
            # The search takes 200 floating-point steps, so its samples may differ on another CPU.
            changed = new["reference"] != old["reference"] or new["estimate"] != old["estimate"]
            if changed and new["name"].startswith("search"):
                print("search samples differ from the frozen prediction:", new["name"], old["raw"], new["raw"])
            elif changed or new["name"] != old["name"] or not agrees(new, old):
                failures.append(f"input or prediction changed: {new['name']}")
    if args.mcgill:
        theirs = mcgill(scored, args.mcgill, args.jobs)
        by_name = {row["name"]: (row, m) for row, m in zip(mine, theirs, strict=True)}
        print("| Input | McGill raw | Our raw | Difference | Score 100 |\n| --- | ---: | ---: | ---: | --- |")
        for row, m in zip(mine, theirs, strict=True):
            perfect = {(True, True): "both", (True, False): "McGill only", (False, True): "ours only",
                       (False, False): "neither"}[m["clipped"] == 100, row["clipped"] == 100]
            print(f"| {row['name']} | {m['raw']:.6f} | {row['raw']:.6f} | {row['raw'] - m['raw']:.1e} | {perfect} |")
            if not agrees(row, m) or perfect.endswith("only"):
                failures.append(f"{row['name']}: McGill {m}, ours {row}")
        # Positive control: an ordinary 4 kHz error must lower both scores.
        row, m = by_name["4000 Hz at 0.3"]
        if not (row["clipped"] < 40 and m["clipped"] < 40):
            failures.append("the 4 kHz control did not lower both scores")
        # Negative control: a harness that lost the added tone would compare the reference with itself.
        lost = by_name["identity"][0]
        for name in ("DC ramped at 0.3", "18500 Hz at 0.3", "20000 Hz at 0.3", "22000 Hz at 0.3", "23500 Hz at 0.3"):
            if agrees(lost, by_name[name][1]):
                failures.append(f"{name}: McGill's result does not show that it read the added error")
        print("largest differences", {k: max(abs(a[k] - b[k]) for a, b in zip(mine, theirs)) for k in BUDGET})
        print(json.dumps({row["name"]: m for row, m in zip(mine, theirs)}))
    print(*failures, sep="\n")
    print("FAIL" if failures else "PASS")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())

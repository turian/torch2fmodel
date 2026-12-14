"""Cross-check the historical block rule against two whole-channel window scans."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pilot import install_mcgill_observer, mcgill_frames, observe_mcgill, read_native, samples, save_wav


def predictions(pcm):
    length = len(pcm)
    # No local blocks or rolling sums. Each channel's first and last *complete*
    # qualifying window is computed from its decoded PCM in file coordinates.
    first = []
    last = []
    for channel in (0, 1):
        magnitudes = [abs(pair[channel]) for pair in pcm]
        hits = [i for i in range(length - 4) if sum(magnitudes[i:i + 5]) > 200]
        if hits:
            first.append(hits[0])
            last.append(hits[-1])

    paper_frames = []
    if first:
        lo, hi = min(first), max(last) + 4
        paper_frames = [k for k in range((length - 2048) // 1024 + 1)
                        if 1024 * k <= hi and lo < 1024 * k + 2048]
        historical_lo = max(i for i in first if i // 2044 == lo // 2044)
    else:
        # A file shorter than five samples can have a McGill partial-window hit.
        active = length < 5 and any(sum(abs(pair[c]) for pair in pcm) > 200 for c in (0, 1))
        historical_lo, hi = 0, length - 1 if active else 0
    frames = list(range(historical_lo // 1024, (hi + 1) // 1024))
    return first, paper_frames, {"bounds": [historical_lo, hi], "frames": frames}


def challenge():
    for right, low, first_frame in [(4091, 4087, 3), (4092, 2044, 1)]:
        pcm = [(400 if 2048 <= i < 12288 else 0, 400 if right <= i < 12288 else 0)
               for i in range(16384)]
        yield f"right-onset-{right}", pcm, [2044, right - 4], list(range(13)), {
            "bounds": [low, 12291], "frames": list(range(first_frame, 12))}
    yield "short-hit", [(50, 0)] * 3 + [(51, 0)], [], [], {"bounds": [0, 3], "frames": []}
    yield "short-equality", [(50, 0)] * 4, [], [], {"bounds": [0, 0], "frames": []}
    # A new right-channel hit within an unfinished block can displace an
    # already observed left onset, even when the original signal has length >=5.
    prefix = [(201, 0)] + [(0, 0)] * 4
    yield "partial-block", prefix, [0], [], {"bounds": [0, 4], "frames": []}
    yield "extended-block", prefix + [(0, 201)], [0, 1], [], {"bounds": [1, 5], "frames": []}


def check_reverse_counterexample(root, source, shims):
    # Reuse the exact prefix-9 waveform from the original McGill helper replay.
    pcm = [(400, 0)] + [(0, 0)] * 7 + [(0, 400)]
    digest = save_wav(root / "reference.wav", pcm)
    save_wav(root / "test.wav", pcm)
    receipt = Path(__file__).resolve().parents[1] / "first-slice/results/blacksmith-49215899305.json"
    archived = next(row for row in json.loads(receipt.read_text())["mcgill"] if row["case"] == "prefix-9")
    if digest != archived["wav_sha256"]:
        raise ValueError(f"prefix-9 changed: {digest}")

    reference = torch.tensor(pcm, dtype=torch.int16).T
    native = read_native(mcgill_frames, reference)
    observed = observe_mcgill(source, shims, root)
    expected = {"bounds": archived["observed_helper_bounds_inclusive"], "frames": []}
    if native != expected or any(observed[key] != expected[key] for key in expected):
        raise ValueError(f"prefix-9: expected {expected}, Octave {observed}, Torch {native}")
    # The reflected forward scanner picks the later *reversed* channel start.
    # McGill's backward scanner picks the later end in original coordinates.
    reversed_low = mcgill_frames(reference.flip(1)).bounds[0]
    reflected = len(pcm) - 1 - reversed_low
    if native["bounds"] != [4, 8] or reflected != 4 or reflected == native["bounds"][1]:
        raise ValueError(f"prefix-9: historical {native}, reflected forward high {reflected}")
    print("MCGILL_REVERSE " + json.dumps(dict(wav_sha256=digest, historical=native,
          reversed_low=reversed_low, reflected_forward_high=reflected)), flush=True)


def main():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        source, shims = install_mcgill_observer(root)
        check_reverse_counterexample(root, source, shims)
        for name, pcm, starts, paper, expected in challenge():
            actual = predictions(pcm)
            if actual != (starts, paper, expected):
                raise ValueError(f"{name}: independent whole-file rule gave {actual}")
            digest = save_wav(root / "reference.wav", pcm)
            save_wav(root / "test.wav", pcm)
            observed = observe_mcgill(source, shims, root)
            native = read_native(mcgill_frames, torch.tensor(pcm, dtype=torch.int16).T)
            if native != expected or any(observed[field] != expected[field] for field in expected):
                raise ValueError(f"{name}: expected {expected}, Octave {observed}, Torch {native}")
            print("MCGILL_BLOCK " + json.dumps(dict(name=name, wav_sha256=digest, starts=starts,
                  paper_complete=paper, octave_torch=native)), flush=True)
        # The regular pilot remeasures these same 32 fixture rows in Octave.
        archived = Path(__file__).with_name("reference.jsonl").read_text().splitlines()
        for line in archived:
            row = json.loads(line)
            case = row["case"]
            pcm = samples(case).T.tolist()
            if save_wav(root / "reference.wav", pcm) != row["reference_wav_sha256"]:
                raise ValueError(f"{case['name']}: compared different PCM")
            if predictions(pcm)[2] != row["expected"]:
                raise ValueError(f"{case['name']}: whole-file characterization disagrees with Octave")
        print(f"MCGILL_BLOCK {len(archived)} archived PCM fixtures match", flush=True)


if __name__ == "__main__":
    main()

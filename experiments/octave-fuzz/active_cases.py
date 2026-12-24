"""Generate PCM16 pairs that reach the modulation average and unusual McGill branches.

Most cases from the broad sweep end before frame 24, where AvgModDiff1B is zero.
Here we place the active reference around the start, stop and warmup boundaries.
"""
from __future__ import annotations

import math

SPEC = {
    "channels": [1, 2],
    # First reference sample: frame edges, the 2044-sample search hop, and past warmup.
    "start": [0, 1, 1019, 1023, 1024, 2039, 2043, 2044, 2045, 8196, 24575, 24576, 25600],
    "second_channel_delay": [0, 1, 5, 1023, 1024, 2043, 2044, 6000],
    "averaged_frames": [1, 2, 3, 6],
    "end_offset": [0, 1, 500, 1023, -1],
    "tail": [0, 1, 700, 2048],
    "edge": [41, 2000, 32767],
    "decoy_sum": [0, 200, 201],  # The five-sample search needs a sum above 200.
    "decoy_gap": [5, 1024, 2044],
    "early_test": [False, True],
    "family": ["tone", "impulse", "multi_tone_transient", "unequal_stereo",
               "extreme_dynamic_range", "broadband"],
    "seed": range(10_001),
    "amp": [3, 60, 500, 4000, 16000, 32767],
    "ch0_amp": [1, 60, 2000],
    "ch1_amp": [201, 16000, 32767],
    "freq": [50, 440, 1000, 6000, 12000],
    "distortion": ["additive_noise", "gain_scale", "channel_swap", "sample_shift",
                   "bit_crush", "impulse_glitch", "independent"],
    "noise_scale": [1, 5, 50, 500, 4000],
    # 0.8913 is close to a one-decibel step, where truncation changes the result.
    "gain": [0.0, 0.1, 0.5, 0.8913, 0.95, 1.05, 1.122, 4.0],
    "shift": [1, 16, 64],
    "crush_shift": [2, 6, 10],
}


def materialize(spec, synthesize, distort):
    """Return reference and test arrays shaped [channels, samples]."""
    import numpy as np

    start = spec["start"]
    end = (max(24, start // 1024) + spec["averaged_frames"]) * 1024 + spec["end_offset"]
    spec = dict(spec, length=end + spec["tail"])
    carrier = synthesize(spec)
    reference = np.zeros_like(carrier)
    for channel in range(spec["channels"]):
        first = min(start + channel * spec["second_channel_delay"], end - 10)
        reference[channel, first:end] = carrier[channel, first:end]
        reference[channel, first:first + 5] = spec["edge"]
        reference[channel, end - 5:end] = spec["edge"]
    if spec["decoy_sum"]:
        decoy = [spec["decoy_sum"] - 160, 40, 40, 40, 40]
        before = start - spec["decoy_gap"] - 5
        if before >= 0:
            reference[0, before:before + 5] = decoy
        after = end + spec["decoy_gap"]
        if after + 5 <= spec["length"]:
            reference[0, after:after + 5] = decoy
    test = distort(reference, spec)
    if spec["early_test"]:
        first = max(0, start - 3000)
        noise = np.random.default_rng(spec["seed"] + 7).integers(-3000, 3001, (spec["channels"], start - first))
        test[:, first:start] = noise
    return reference, test


def branches(reference, test, spec, adb, raw_score):
    """Name the unusual branches this pair reached, using the reference read plan."""
    import numpy as np
    import torch
    from torch2fmodel.read_plan import mcgill_read_plan

    retained = mcgill_read_plan(torch.from_numpy(reference)).retained
    averaged = len(range(max(24, retained.start), retained.stop))
    peak = int(np.abs(reference.astype(np.int32)).max())
    found = {
        "starts after frame 0": 0 < retained.start < 24,
        "starts after warmup": retained.start >= 24,
        "one averaged modulation frame": averaged == 1,
        "no averaged modulation frame": averaged == 0,
        "unequal channel starts": spec["channels"] == 2 and spec["second_channel_delay"] > 0,
        "quiet reference": peak <= 60,
        "clipped test samples": bool((np.abs(test.astype(np.int32)) >= 32767).any()),
        "detected without a whole-decibel step": adb == -0.5,
        "score clipped at 0": raw_score < 0,
        "score clipped at 100": raw_score > 100,
    }
    if not math.isfinite(raw_score):
        raise ValueError("Expected a finite reference score")
    return [name for name, present in found.items() if present]

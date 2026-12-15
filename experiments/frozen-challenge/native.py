"""Apply issue 111's frozen relations to the public PyTorch waveform call."""
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import waveform

from inputs import CASES, HERE, verify_inputs, require

SLICE = HERE.parent / "first-slice"
sys.path[:0] = [str(SLICE), str(SLICE / "waveform")]
from gradient import observe as score_with_branches
from replay_six import compare_rows, decode, read_pcm


def observe(ref, test):
    features = twof.features(ref, test)
    clean_score = twof.score(ref, test)
    power_values, energy_values = [], {}
    captured_rows = []
    original_power = waveform.mcgill_frame_power
    original_rows = waveform._precursors
    original_excitation = waveform.mcgill_excitation
    original_temporal = waveform.temporal_spread

    def power(*args, **kwargs):
        value = original_power(*args, **kwargs)
        power_values.append(value)
        return value

    def excitation(*args, **kwargs):
        result = original_excitation(*args, **kwargs)
        for field, value in result._asdict().items():
            energy_values.setdefault(field, []).append(value)
        return result

    def temporal(*args, **kwargs):
        result = original_temporal(*args, **kwargs)
        for field, value in result._asdict().items():
            energy_values.setdefault("temporal_" + field, []).append(value)
        return result

    def precursors(*args, **kwargs):
        value = original_rows(*args, **kwargs)
        captured_rows.append(value)
        return value

    with patch.multiple(waveform, mcgill_frame_power=power, mcgill_excitation=excitation,
                        temporal_spread=temporal, _precursors=precursors):
        score, branches = score_with_branches(ref, test, require_positive_adb=False)
    require(all(torch.equal(a, b) for a, b in zip(clean_score, score, strict=True)),
            "Observed waveform score changed")
    rows, = captured_rows
    values = {"frame_power": torch.stack(power_values), "Mt1B": rows.modulation,
              "Wt": rows.weights, "Pc": rows.probability, "Qc": rows.steps,
              "AvgModDiff1": features.avg_mod_diff_1b, "ADB": features.adb_b,
              "raw": score.raw, "clipped": score.clipped}
    values.update({name: torch.stack(frames) for name, frames in energy_values.items()})
    return rows, branches, values


def aligned(a, field, swapped):
    # Branch snapshots start with [frame, stream, channel, band] or
    # [frame, channel, band]. The waveform power snapshot has both streams.
    # Mt1B and Wt have shape [channel, retained-frame].
    if not swapped:
        return a
    if field in ("Mt1B", "Wt"):
        return a.flip((0,))
    if a.ndim in (3, 4):
        return a.flip((-2,))
    return a


def compare(case, base, current, discrete, first_retained):
    require(base.keys() == current.keys(), f"{case}: field inventory changed")
    maximum = 0.
    for name, nominal in base.items():
        left = aligned(nominal, name, case == "B")
        right = current[name]
        require(left.shape == right.shape, f"{case} {name}: {left.shape} vs {right.shape}")
        if discrete:
            bad = left != right
        else:
            delta = (left - right).abs()
            bad = ~(torch.isfinite(left) & torch.isfinite(right) &
                    (delta <= 1e-12 + 1e-10 * torch.maximum(left.abs(), right.abs())))
            maximum = max(maximum, delta.max().item())
        indices = bad.nonzero()
        if len(indices):
            point = tuple(indices[0].tolist())
            frame = None
            if point:
                frame = point[0]
                if name in ("Mt1B", "Wt"):
                    frame = first_retained + point[1]
                elif name in ("retained frames", "eligible for modulation", "detected frames"):
                    frame = first_retained + point[-1]
                elif name in ("Pc", "Qc", "signed dB", "level branch", "truncated dB",
                              "probability winners", "step winners"):
                    frame += first_retained
            raise ValueError(f"{case} {name} frame {frame}, coordinates {point}: "
                             f"{left[point].item()} vs {right[point].item()}")
    return maximum


def original(folder, case, saved):
    row = saved["cases"][case]
    frames, values = [], []
    for line in (folder / f"{case}.tsv").read_text().splitlines():
        frame, *words = line.split("\t")
        frames.append(int(frame))
        values.append(list(map(decode, words)))
    require(frames == row["stored"], f"{case}: capture rows and metadata disagree")
    return {"bounds": row["bounds"], "frames": frames, "warmup": row["warmup"],
            "rows": torch.tensor(values, dtype=torch.float64)}, row["features_and_score"]


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    folder = Path(os.environ["DEVBOX_OUT_DIR"]) / "frozen-challenge"
    saved = json.loads((folder / "runs.json").read_text())
    gates = {}
    failures = []
    print("TORCH_CHALLENGE_RUNTIME", torch.__version__, "CPU binary64, PCM16 input")
    with tempfile.TemporaryDirectory() as path:
        wavs = Path(path) / "wavs"
        manifest = verify_inputs(wavs)["wav_sha256"]
        require(manifest == saved["provenance"]["wav_sha256"], "Cross-engine PCM mismatch")
        for case in CASES:
            pcm = [read_pcm((wavs / f"{case}-{role}.wav").read_bytes(), manifest[f"{case}-{role}.wav"])
                   for role in ("ref", "test")]
            rows, branches, values = observe(*pcm)
            gates[case] = (rows.plan.bounds, list(rows.plan.retained))
            scalar = {name: values[name].item() for name in ("AvgModDiff1", "ADB", "raw", "clipped")}
            print("TORCH_CHALLENGE", case, json.dumps({"bounds": rows.plan.bounds,
                  "warmup": rows.plan.warmup_frames, "scalars": scalar}), flush=True)
            if case == "A":
                anchor_branches, anchor_values = branches, values
            try:
                if case in ("B", "C"):
                    require(gates["A"] == gates[case], f"{case}: reference gate")
                    compare(case, anchor_branches, branches, True, rows.plan.warmup_frames)
                    max_abs = compare(case, anchor_values, values, False, rows.plan.warmup_frames)
                    print("TORCH_SYMMETRY", case, "max absolute difference", max_abs)
                if case == "D":
                    require(gates["A"] == gates["D"], "A/D reference gate mismatch")
                if case == "E":
                    require(gates["E"][1][0] > gates["D"][1][0], "E sensitivity absent")
                native_rows, baseline = original(folder, case, saved)
                errors = compare_rows(rows, native_rows)
                print("TORCH_CROSS_ENGINE", case, json.dumps({"original": baseline,
                      "max_abs_original_precursor_errors": errors}), flush=True)
                for name, expected, budget in (("AvgModDiff1","avg_mod_diff1",1e-8), ("ADB","adb",1e-9),
                                               ("raw","raw",4e-8), ("clipped","clipped",4e-8)):
                    require(abs(scalar[name] - baseline[expected]) <= budget, f"{case} {name}: "
                            f"{scalar[name]} vs {baseline[expected]}")
                require((scalar["raw"] <= 0, scalar["raw"] >= 100)
                        == (baseline["raw"] <= 0, baseline["raw"] >= 100), f"{case} clipping branch")
            except ValueError as error:
                print("TORCH_CHALLENGE_MISMATCH", case, str(error), flush=True)
                failures.append(f"{case}: {error}")
    if failures:
        raise ValueError(" | ".join(failures))


if __name__ == "__main__":
    main()

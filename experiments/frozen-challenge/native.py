"""Apply issue 111's frozen relations to the public PyTorch waveform call."""
import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import batch, waveform

from inputs import CASES, HERE, SAMPLES, require, verify_inputs

SLICE = HERE.parent / "first-slice"
sys.path[:0] = [str(SLICE), str(SLICE / "waveform"), str(HERE.parent / "batch"),
                str(HERE.parent / "mcgill-reference")]
import verify as batch_verify
from check import check_pins
from gradient import observe as score_with_branches
from replay_six import clip_branch, check_scalar, compare_rows, decode, read_pcm


def observe(ref, test):
    features = waveform.features(ref, test)
    clean_score = waveform.score(ref, test)
    power_values, energy_values = [], {}
    pending_power, pending_energy = [], {}
    captured_rows = []
    original_power = waveform.mcgill_frame_power
    original_rows = waveform._precursors
    original_excitation = waveform.mcgill_excitation
    original_temporal = waveform.temporal_spread

    def power(*args, **kwargs):
        value = original_power(*args, **kwargs)
        if value.ndim == 2:
            pending_power.append(value)
            if len(pending_power) == 2:
                power_values.append(torch.stack(pending_power))
                pending_power.clear()
        else:
            power_values.append(value)
        return value

    def excitation(*args, **kwargs):
        result = original_excitation(*args, **kwargs)
        for field, value in result._asdict().items():
            if value.ndim == 2:
                buf = pending_energy.setdefault(field, [])
                buf.append(value)
                if len(buf) == 2:
                    energy_values.setdefault(field, []).append(torch.stack(buf))
                    buf.clear()
            else:
                energy_values.setdefault(field, []).append(value)
        return result

    def temporal(*args, **kwargs):
        result = original_temporal(*args, **kwargs)
        for field, value in result._asdict().items():
            key = "temporal_" + field
            if value.ndim == 2:
                buf = pending_energy.setdefault(key, [])
                buf.append(value)
                if len(buf) == 2:
                    energy_values.setdefault(key, []).append(torch.stack(buf))
                    buf.clear()
            else:
                energy_values.setdefault(key, []).append(value)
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
        if name == "raw":
            require(clip_branch(left.item()) == clip_branch(right.item()), f"{case} clipping branch")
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


def batch_replay(pairs, saved, device):
    # The driver records separate reference/test offsets and the retained-relative clock.
    reads = []
    for case, (ref, test) in zip(CASES, pairs, strict=True):
        record = saved["cases"][case]
        frames = []
        for frame, (r, t, relative) in enumerate(record["reads"]):
            require(relative == frame - record["warmup"], f"{case} frame {frame}: relative clock")
            frames.append(torch.stack((ref[:, r:r + 2048], test[:, t:t + 2048])))
        reads.append(torch.stack(frames, dim=1).double())

    refs, tests = (torch.stack(stream).to(device) for stream in zip(*pairs, strict=True))
    fields = batch_verify.branch_fields

    def detection_branches(result):
        return {**fields(result), "signed_dB": result.signed_db.sign().to(torch.int8),
                "level_branch": result.level > 0}

    with patch.object(batch_verify, "branch_fields", detection_branches):
        values, scores, rows, branches = batch_verify.observed_score(refs, tests, 16, reads, CASES)
    public = batch.features_batch(refs, tests, chunk_frames=16)
    for value in (*values, *scores, *public):
        require(value.shape == (len(CASES),) and value.device == refs.device
                and value.dtype == torch.float64, f"Batch result layout: {value.shape}, {value.device}, {value.dtype}")
    require(all(torch.equal(a, b) for a, b in zip(values, public, strict=True)),
            "Public batch features and score calibration inputs differ")
    return public, scores, rows, branches


def compare_batch(case, index, result, scalar_plan, scalar_branches, native, baseline, record):
    features, scores, rows, branches = result
    actual = batch_verify.retained_rows(rows, index, scalar_plan)
    errors = compare_rows(actual, native)
    frame = torch.arange(rows.eligible_mask.size(1))
    eligible = (frame >= record["first_modulation"]) & (frame <= native["frames"][-1])
    batch_verify.check_samples(case, "eligible", 0, rows.eligible_mask[index].cpu(), eligible)
    batch_verify.check_samples(case, "detection", native["frames"][0], actual.probability > 0.5,
                               torch.tensor(record["pc_mask"]))
    scalars = {}
    for field, value, budget in (("avg_mod_diff1", features.avg_mod_diff_1b, 1e-8),
                                 ("adb", features.adb_b, 1e-9), ("raw", scores.raw, 4e-8),
                                 ("clipped", scores.clipped, 4e-8)):
        scalars[field] = value[index].item()
        check_scalar(scalars[field], baseline[field], budget, f"{case} {field}")
    raw = scalars["raw"]
    raw_ref = baseline["raw"]
    require(clip_branch(raw) == clip_branch(raw_ref),
            f"{case} clipping branch: {raw} vs {raw_ref}")
    print("FROZEN_BATCH_ORIGINAL", case, json.dumps({"scalars": scalars,
          "max_abs_original_precursor_errors": errors}), flush=True)

    first, last = native["frames"][0], native["frames"][-1]
    for batch_name, scalar_name in (("truncated_dB", "truncated dB"),
                                    ("probability_winners", "probability winners"),
                                    ("step_winners", "step winners"), ("signed_dB", "signed dB"),
                                    ("level_branch", "level branch")):
        batch_verify.check_samples(case, batch_name, first, branches[batch_name][index, first:last + 1].cpu(),
                                   scalar_branches[scalar_name])
    print("FROZEN_BATCH_SCALAR_BRANCHES", case,
          json.dumps({"frames": len(native["frames"]), "fields": sorted(branches)}), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Device for the batch scorer")
    device = parser.parse_args().device
    require(device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    require(not Path(twof.__file__).resolve().is_relative_to(HERE.parents[1] / "torch2fmodel"),
            "Use an installed wheel from outside the source checkout")
    torch.set_num_threads(1)
    check_pins()
    folder = Path(os.environ.get("DEVBOX_OUT_DIR", HERE.parent / "mcgill-reference")) / "frozen-challenge"
    saved = json.loads((folder / "runs.json").read_text())
    gates = {}
    failures = []
    print("TORCH_CHALLENGE_RUNTIME", torch.__version__, "CPU binary64, PCM16 input")
    with tempfile.TemporaryDirectory() as path:
        wavs = Path(path) / "wavs"
        manifest = verify_inputs(wavs)["wav_sha256"]
        require(manifest == saved["provenance"]["wav_sha256"], "Cross-engine PCM mismatch")
        pairs = [[read_pcm((wavs / f"{case}-{role}.wav").read_bytes(), manifest[f"{case}-{role}.wav"])
                  for role in ("ref", "test")] for case in CASES]
        # A batch failure must not discard the standalone scalar observations.
        try:
            batch = batch_replay(pairs, saved, device)
        except Exception as error:
            batch = None
            traceback.print_exc()
            failures.append(f"batch setup: {type(error).__name__}: {error}")
        else:
            print("FROZEN_BATCH_RUNTIME", device, torch.__version__, twof.__file__, flush=True)

        def attempt(case, path, check, *args):
            try:
                check(*args)
            except (ValueError, RuntimeError, AssertionError) as error:
                print("TORCH_CHALLENGE_MISMATCH", case, path, str(error), flush=True)
                failures.append(f"{case} {path}: {error}")

        for index, (case, pcm) in enumerate(zip(CASES, pairs, strict=True)):
            rows, branches, values = observe(*pcm)
            gates[case] = (rows.plan.bounds, list(rows.plan.retained))
            scalar = {name: values[name].item() for name in ("AvgModDiff1", "ADB", "raw", "clipped")}
            print("TORCH_CHALLENGE", case, json.dumps({"bounds": rows.plan.bounds,
                  "warmup": rows.plan.warmup_frames, "scalars": scalar}), flush=True)
            if case == "A":
                anchor_branches, anchor_values = branches, values

            def check_relations():
                if case in ("B", "C"):
                    require(gates["A"] == gates[case], f"{case}: reference gate")
                    compare(case, anchor_branches, branches, True, rows.plan.warmup_frames)
                    max_abs = compare(case, anchor_values, values, False, rows.plan.warmup_frames)
                    print("TORCH_SYMMETRY", case, "max absolute difference", max_abs)
                if case == "D":
                    require(gates["A"] == gates["D"], "A/D reference gate mismatch")
                if case == "E":
                    require(gates["E"][1][0] > gates["D"][1][0], "E sensitivity absent")

            def check_original(native_rows, baseline):
                errors = compare_rows(rows, native_rows)
                print("TORCH_CROSS_ENGINE", case, json.dumps({"original": baseline,
                      "max_abs_original_precursor_errors": errors}), flush=True)
                for name, expected, budget in (("AvgModDiff1","avg_mod_diff1",1e-8), ("ADB","adb",1e-9),
                                               ("raw","raw",4e-8), ("clipped","clipped",4e-8)):
                    require(abs(scalar[name] - baseline[expected]) <= budget, f"{case} {name}: "
                            f"{scalar[name]} vs {baseline[expected]}")
                require(clip_branch(scalar["raw"]) == clip_branch(baseline["raw"]), f"{case} clipping branch")

            attempt(case, "scalar", check_relations)
            native_rows, baseline = original(folder, case, saved)
            attempt(case, "scalar", check_original, native_rows, baseline)
            if batch is not None:
                attempt(case, "batch", compare_batch, case, index, batch, rows.plan, branches,
                        native_rows, baseline, saved["cases"][case])
    if failures:
        raise ValueError(" | ".join(failures))
    batch_rows = batch[2]
    retained = batch_rows.retained_mask.sum(dim=1).tolist()
    processed = [plan.retained.stop for plan in batch_rows.plans]
    print("FROZEN_BATCH_PASS", json.dumps(dict(device=device, cases=list(CASES), processed_frames=processed,
          retained_frames=retained, retained_total=sum(retained), chunk_frames=16, physical_samples=SAMPLES)),
          flush=True)


if __name__ == "__main__":
    main()

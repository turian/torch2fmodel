"""Score actual PCM through both public entries and compare original McGill observations."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch
import wave
import zipfile

import torch

import torch2fmodel as twof
from torch2fmodel import waveform

HERE = Path(__file__).resolve().parent
SLICE = HERE.parent
RESULTS = SLICE / "results"
SIX = SLICE.parent / "six-pairs"
sys.path.insert(0, str(SIX))
from clipping import clip_branch
from stage import SASSEC
sys.path.insert(0, str(SLICE / "temporal"))
from fixture import write_signal

COLUMNS = ["mt_left", "mt_right", "wt_left", "wt_right", "pc", "qc"]
ATOL = (1e-9, 1e-9, 1e-10, 1e-10, 1e-10, 1e-9)
RTOL = (1e-9, 1e-9, 1e-10, 1e-10, 0., 1e-9)


def read_pcm(data, expected_hash):
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("Unexpected WAV digest")
    with wave.open(io.BytesIO(data)) as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (2, 48000, 2):
            raise ValueError(f"Expected two-channel 48 kHz PCM16, received {wav.getparams()}")
        if sys.byteorder != "little":
            raise ValueError("Replay decoder requires a little-endian CPU")
        samples = wav.readframes(wav.getnframes())
        if len(samples) != 4 * wav.getnframes():
            raise ValueError("Truncated PCM16 payload")
    return torch.frombuffer(bytearray(samples), dtype=torch.int16).view(-1, 2).T


def decode(word):
    return struct.unpack(">d", bytes.fromhex(word))[0]


def check_scalar(actual, expected, allowance, label):
    if not math.isclose(actual, expected, rel_tol=0., abs_tol=allowance):
        raise ValueError(f"{label}: native {expected!r}, Torch {actual!r}, budget {allowance!r}")


def compare_rows(observed, native):
    frames = native["frames"]
    if (list(observed.plan.bounds) != native["bounds"] or list(observed.plan.retained) != frames
            or observed.plan.warmup_frames != native["warmup"]):
        raise ValueError(f"Frame selection differs: Torch {observed.plan}, native bounds {native['bounds']}, "
                         f"frames {frames[:1]}…{frames[-1:]} ({len(frames)}), warmup {native['warmup']}")
    if any(x.shape != (2, len(frames)) for x in (observed.modulation, observed.weights)) or any(
            x.shape != (len(frames),) for x in (observed.probability, observed.steps)):
        raise ValueError("Unexpected chronological or channel shape of waveform intermediates")
    actual = torch.cat((observed.modulation, observed.weights, observed.probability[None],
                        observed.steps[None]), dim=0).T
    expected = native["rows"]
    if expected.shape != actual.shape:
        raise ValueError(f"Native row shape {expected.shape} differs from {actual.shape}")
    error = (actual - expected).abs()
    usage = error / (expected.new_tensor(ATOL) + expected.abs() * expected.new_tensor(RTOL))
    bad = (~torch.isfinite(usage)) | (usage > 1.)
    decisions = (actual[:, 4] > .5) != (expected[:, 4] > .5)
    bad[:, 4] |= decisions
    indices = bad.nonzero()
    if len(indices):
        i, j = indices[0].tolist()
        raise ValueError(f"Earliest failing retained observation: frame {frames[i]}, {COLUMNS[j]}, "
                         f"native {expected[i,j].item()!r}, Torch {actual[i,j].item()!r}, "
                         f"budget ratio {usage[i,j].item()!r}; detection changed: {decisions[i].item()}")
    return dict(zip(COLUMNS, error.amax(dim=0).tolist(), strict=True))


def check_case(name, reference, test, native, published=None):
    captures = []
    compute = waveform._precursors

    def observe(*args, **kwargs):
        result = compute(*args, **kwargs)
        captures.append(result)
        return result

    # Observe the real call. All precursor arithmetic and both public reductions execute unchanged.
    with patch.object(waveform, "_precursors", side_effect=observe):
        features = waveform.features(reference, test, sample_rate=48000)
    if len(captures) != 1:
        raise RuntimeError(f"Expected one observed waveform extraction, got {len(captures)}")
    adb, modulation = (decode(word) for word in native["feature_bits"])

    score = waveform.score(reference, test, sample_rate=48000)
    actual, clipped = score.raw.item(), score.clipped.item()
    raw = native["raw"]
    expected_clip = min(100., max(0., raw))
    result = {"case": name, "frames": len(native["frames"]),
              "native_modulation": modulation, "torch_modulation": features.avg_mod_diff_1b.item(),
              "native_adb": adb, "torch_adb": features.adb_b.item(),
              "native_raw": raw, "torch_raw": actual, "native_clipped": expected_clip, "torch_clipped": clipped}
    try:
        result["max_abs_precursor_errors"] = compare_rows(captures[0], native)
        check_scalar(features.adb_b.item(), adb, 1e-9, "ADBB")
        check_scalar(features.avg_mod_diff_1b.item(), modulation, 1e-8, "AvgModDiff1B")
        check_scalar(actual, raw, 4e-8, "Raw 2f")
        check_scalar(clipped, expected_clip, 4e-8, "Clipped 2f")
        if (clip_branch(actual) != clip_branch(raw)
                or (expected_clip != raw and expected_clip != clipped)
                or (published is not None and f"{clipped:.3f}" != published)):
            raise ValueError(f"Clipping or published rounding differs, Torch {score}, native {raw}, published {published}")
    except ValueError as exc:
        result["first_mismatch"] = str(exc)
        raise
    finally:
        print("WAVEFORM_PARITY " + json.dumps(result), flush=True)
    return captures[0].plan


def real_cases(archive, observations):
    manifest = json.loads((SIX / "inputs.json").read_text())
    arms = json.loads((RESULTS / "sassec-reducer-arms.json").read_text())
    with (RESULTS / "sassec-reducer-inputs.tsv").open() as f:
        frozen = list(csv.reader(f, delimiter="\t"))
    if frozen[0] != ["case", "frame", *COLUMNS]:
        raise ValueError("Unexpected native TSV columns")
    rows = iter(frozen[1:])
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SASSEC:
            raise ValueError("SASSEC archive digest mismatch")
    with zipfile.ZipFile(archive) as z:
        for i, (case, arm, anchor) in enumerate(zip(manifest["cases"], arms, observations, strict=True)):
            names = (case["reference"], case["test"])
            for r in (arm, anchor):
                if (r["reference"], r["test"]) != names:
                    raise ValueError("Native pairs reordered relative to six-pair manifest")
            policy = arm["historical"]
            if policy["feature_bits"] != anchor["original_reducer_bits"]:
                raise ValueError("Native fixture does not match the original reducer replay")
            frames = range(policy["first"], policy["last"] + 1)
            values = []
            for k in range(arm["earlier_start"]["first"], frames.stop):
                row = next(rows, [])
                if len(row) != 8 or row[:2] != [str(i), str(k)]:
                    raise ValueError(f"Missing or reordered source frame {k} in {names[1]}")
                if k in frames:
                    values.append([decode(word) for word in row[2:]])
            signals = [read_pcm(z.read("SASSEC/Signals/" + n), manifest["sha256"][n]) for n in names]
            expected = dict(frames=list(frames), warmup=policy["warmup"], bounds=anchor["bounds"],
                            rows=torch.tensor(values, dtype=torch.float64),
                            feature_bits=policy["feature_bits"], raw=anchor["raw"])
            yield names[1], *signals, expected, case["target"]
    if next(rows, None) is not None:
        raise ValueError("Unexpected trailing native row")


def synthetic(record):
    row = record["historical"]
    with tempfile.TemporaryDirectory() as path:
        signals = []
        for degraded, field in ((False, "reference_sha256"), (True, "test_sha256")):
            wav = Path(path) / "signal.wav"
            write_signal(wav, degraded)
            signals.append(read_pcm(wav.read_bytes(), record[field]))
    reference, test = signals
    first, last = row["driver_frame_limits"]
    columns = [*row["modulation"], *row["weights"], row["pc"], row["qc"]]
    expected = dict(frames=list(range(first, last+1)), warmup=row["averager_warmup_argument"],
                    bounds=row["bounds"], rows=torch.tensor(columns, dtype=torch.float64).T,
                    feature_bits=row["feature_bits"], raw=row["raw"])
    plan = check_case("synthetic-early-distortion-float-counts", reference, test.double(), expected)
    # Change only test PCM. The original reference starts later than the test-only event.
    identity = waveform._precursors(reference, reference)
    if identity.plan != plan:
        raise ValueError("Replacing only test samples changed the frame schedule")
    variants = waveform.score(reference, test)
    check_scalar(variants.raw.item(), row["raw"], 4e-8, "Integer-count synthetic raw score")
    return variants.raw.item()


def check_compatibility(record):
    """Exercise the installed scorer, a shifted expectation and a scorer fault hidden by rounding."""
    actual = synthetic(record)
    expected = record["historical"]["raw"]
    changed = expected + 1e-5
    if f"{changed:.3f}" != f"{expected:.3f}":
        raise ValueError("Expected the control to preserve the printed score")
    try:
        check_scalar(actual, changed, 4e-8, "Changed synthetic raw score")
    except ValueError as exc:
        print(f"Rejected same-rounding control: {exc}")
    else:
        raise ValueError("Missed a raw score change of 1e-5")

    calibrate = waveform.score_from_features

    def faulty(*features):
        score = calibrate(*features)
        return score._replace(raw=score.raw + 1e-5)

    try:
        with patch.object(waveform, "score_from_features", faulty):
            synthetic(record)
    except ValueError as exc:
        print(f"Rejected scorer fault: {exc}")
    else:
        raise ValueError("Missed a scorer fault of 1e-5")
    check_scalar(synthetic(record), expected, 4e-8, "Restored synthetic raw score")


def main():
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("archive", type=Path, nargs="?")
    inputs.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    trace = json.loads((RESULTS / "mcgill-trace-49228900211.json").read_text())
    failures = []
    with torch.inference_mode():
        if args.synthetic_only:
            check_compatibility(trace["sustained"])
            return
        try:
            synthetic(trace["sustained"])
        except ValueError as exc:
            failures.append(f"synthetic: {exc}")
            print(f"WAVEFORM_MISMATCH {failures[-1]}", flush=True)
        real = list(real_cases(args.archive, trace["anchors"]))
        if len(real) != 6 or sum(len(expected["frames"]) for _, _, _, expected, _ in real) != 2748:
            raise ValueError("Expected 2,748 retained rows across the six native traces")
        for name, reference, test, expected, published in real:
            try:
                check_case(name, reference, test, expected, published)
            except ValueError as exc:
                failures.append(f"{name}: {exc}")
                print(f"WAVEFORM_MISMATCH {failures[-1]}", flush=True)
    if failures:
        raise ValueError("\n".join(failures))


if __name__ == "__main__":
    main()

"""Compare native frame selection to recorded McGill sample and frame decisions."""
import hashlib
import io
import json
import os
from pathlib import Path
import wave
import zipfile

import torch

from torch2fmodel.frames import mcgill_frames
from torch2fmodel.read_plan import mcgill_read_plan


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]


def check(reference, bounds, frames, name):
    observed = mcgill_frames(reference)
    if observed.bounds != tuple(bounds) or observed.frames.tolist() != frames:
        raise AssertionError(f"{name}: expected {bounds}/{frames}, got {observed}")


def frozen_probes():
    folder = EXPERIMENTS / "upstream-paper"
    inputs = json.loads((folder / "predictions.json").read_text())
    receipt = json.loads((folder / "blacksmith-49241462134.json").read_text())
    originals = {}
    for case in inputs["cases"]:
        name = case["id"]
        if "reference_like" in case:
            reference = originals[case["reference_like"]]
        else:
            reference = torch.zeros((2, inputs["samples_per_channel"]), dtype=torch.int16)
            for start, stop, left, right in case["reference"]:
                reference[0, start:stop] = left
                reference[1, start:stop] = right
        originals[name] = reference
        expected = receipt["observed"]["McGill"][name]
        check(reference, expected["bounds"], expected["frames"], name)
    # The reference-only selector also accepts single-channel PCM and short clips.
    check(torch.tensor([[-32768, 0, 0]], dtype=torch.int16), [0, 2], [], "short mono")
    return len(originals)


def decode_pcm(content, digest, name, *, pcm_digest=None):
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"WAV hash mismatch: {name}")
    with wave.open(io.BytesIO(content)) as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (48000, 2, 2):
            raise ValueError(f"Expected stereo 48 kHz PCM16: {name}")
        raw = bytearray(wav.readframes(wav.getnframes()))
        if pcm_digest is not None and hashlib.sha256(raw).hexdigest() != pcm_digest:
            raise ValueError(f"Decoded PCM hash mismatch: {name}")
        pcm = torch.frombuffer(raw, dtype=torch.int16)
    return pcm.reshape(-1, 2).T


def check_reads(reference, test, row, stored, name):
    plan = mcgill_read_plan(reference)
    if plan.bounds != tuple(row["bounds"]) or plan.warmup_frames != row["averager_warmup_argument"]:
        raise AssertionError(f"{name}: bounds or warmup differ from the original")
    observed, retained, eligible, padded = [], [], [], []
    for ref, deg in zip(plan.reads(reference), plan.reads(test), strict=True):
        observed.append([ref.sample_start, deg.sample_start, ref.retained_relative])
        if ref.retained_relative >= 0:
            retained.append(ref.absolute_frame)
        if ref.modulation_eligible:
            eligible.append(ref.absolute_frame)
        for read, source in ((ref, reference), (deg, test)):
            physical = source[:, read.sample_start:read.sample_start + 2048]
            n = physical.shape[1]
            if (read.physical_samples != n or read.samples.shape != (source.shape[0], 2048)
                    or not torch.equal(read.samples[:, :n], physical) or read.samples[:, n:].any()):
                raise AssertionError(f"{name}: PCM or zero padding differs at {read.sample_start}")
        if ref.physical_samples < 2048:
            padded.append([ref.absolute_frame, 2048 - ref.physical_samples])
    if observed != row["driver_reads"] or retained != stored:
        raise AssertionError(f"{name}: ordered reads or retained sequence differ from McGill")
    # PQavgMOVB skips Ndel retained rows, using the driver's observed Nwup.
    if eligible != stored[max(0, 24 - row["averager_warmup_argument"]):]:
        raise AssertionError(f"{name}: modulation eligibility uses the wrong clock")
    return {"reads": len(observed), "stored": len(retained), "warmup": plan.warmup_frames,
            "modulation_eligible": len(eligible), "padded_frames_and_zero_counts": padded}


def anchor_replay():
    traces = json.loads((Path(os.environ["DEVBOX_OUT_DIR"]) / "mcgill-frame-trace.json").read_text())
    manifest = json.loads((EXPERIMENTS / "six-pairs/inputs.json").read_text())
    expected = [(case["reference"], case["test"]) for case in manifest["cases"]]
    if [(row["reference"], row["test"]) for row in traces["anchors"]] != expected:
        raise ValueError("Incomplete or reordered six-pair trace")
    corpus = Path(os.environ["DEVBOX_DATA_DIR"]) / "SASSEC.zip"
    with zipfile.ZipFile(corpus) as archive:
        for row in traces["anchors"]:
            reference, test = (decode_pcm(archive.read("SASSEC/Signals/" + name), manifest["sha256"][name], name)
                               for name in (row["reference"], row["test"]))
            check(reference, row["bounds"], row["stored_frames"], row["reference"])
            stats = check_reads(reference, test, row, row["stored_frames"], row["test"])
            print(json.dumps({"reference": row["reference"], "test": row["test"], **stats}))


if __name__ == "__main__":
    anchor_replay()

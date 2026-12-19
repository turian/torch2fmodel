"""Evaluate the preregistered five pairs on the pinned original McGill driver."""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from inputs import CASES, GENERATOR, HERE, HOP, MANIFEST, require, verify_inputs

sys.path.insert(0, str(HERE.parent / "first-slice" / "mcgill"))
from trace import ARCHIVES, prepare_observer, run
from eof import score
sys.path.insert(0, str(HERE.parent / "six-pairs"))
from clipping import clip_branch

FIELDS = ("Mt1B-left", "Mt1B-right", "Wt-left", "Wt-right", "Pc", "Qc")


def observe(case, wavs, source, shims, folder):
    ref, test = (wavs / f"{case}-{role}.wav" for role in ("ref", "test"))
    original = run(source, shims, ref, test, "original")["feature_bits"]
    tsv = folder / f"{case}.tsv"
    row = run(source, shims, ref, test, "anchor", tsv)
    require(original == row["feature_bits"], f"{case}: observer changed original MOVs")
    data = []
    frames = []
    for line in tsv.read_text().splitlines():
        frame, *words = line.split("\t")
        require(len(words) == 6, f"{case} frame {frame}: incomplete ordered trace")
        values = [struct.unpack(">d", bytes.fromhex(word))[0] for word in words]
        require(all(map(math.isfinite, values)), f"{case} frame {frame}: nonfinite precursor")
        frames.append(int(frame))
        data.append(values)
    first, last = row["driver_frame_limits"]
    require(bool(frames) and frames == row["stored_frames"] == list(range(first, last + 1)),
            f"{case}: stored coordinates disagree")
    reads = row["driver_reads"]
    require(reads == [[f * HOP, f * HOP, f - first] for f in range(last + 1)],
            f"{case}: read schedule did not start at origin or align with stored frames")
    warmup = row["averager_warmup_argument"]
    result = {"bounds": row["bounds"], "grid": [first, last], "stored": frames,
              "reads": reads, "warmup": warmup, "pc_mask": [v[4] > 0.5 for v in data],
              "first_modulation": first + max(0, 24 - warmup),
              "features_and_score": score(original), "feature_bits_adb_mod": original}
    raw = result["features_and_score"]["raw"]
    result["clip_branch"] = clip_branch(raw)
    return result, data


def symmetry(case, base, trial, reference, candidate):
    for key in ("bounds", "grid", "stored", "reads", "warmup", "first_modulation",
                "pc_mask", "clip_branch"):
        u, v = base[key], trial[key]
        if u != v:
            if isinstance(u, list) and len(u) == len(v):
                i = next(i for i, (x, y) in enumerate(zip(u, v)) if x != y)
                coord = base["stored"][i] if key == "pc_mask" else i
                raise ValueError(f"{case} {key} coordinate {coord}: {u[i]} vs {v[i]}")
            raise ValueError(f"{case} {key}: {u} vs {v}")
    require(len(reference) == len(candidate) == len(base["stored"]), f"{case}: trace shape")
    order = (1, 0, 3, 2, 4, 5) if case == "B" else range(len(FIELDS))
    maximum = 0.
    def compare(u, v, coordinate):
        nonlocal maximum
        delta = abs(u - v)
        if not (math.isfinite(u) and math.isfinite(v)
                and delta <= 1e-12 + 1e-10 * max(abs(u), abs(v))):
            raise ValueError(f"{case} {coordinate}: {u} vs {v}")
        maximum = max(maximum, delta)
    for frame, expected, observed in zip(base["stored"], reference, candidate, strict=True):
        require(len(expected) == len(observed) == len(FIELDS), f"{case} frame {frame}: shape")
        for i, source in enumerate(order):
            compare(expected[source], observed[i], f"frame {frame} {FIELDS[i]}")
    for key in ("avg_mod_diff1", "adb", "raw", "clipped"):
        compare(base["features_and_score"][key], trial["features_and_score"][key], key)
    return maximum


def main():
    folder = Path(os.environ["DEVBOX_OUT_DIR"]) / "frozen-challenge"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        wavs = tmp / "wavs"
        provenance = verify_inputs(wavs)
        source, shims = prepare_observer(tmp)
        provenance.update(generator_sha256=GENERATOR, manifest_sha256=MANIFEST,
                          mcgill_v1r0_sha256=ARCHIVES["mcgill"][0],
                          revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                           cwd=HERE, text=True).strip(),
                          octave=subprocess.check_output(["octave", "--version"],
                                                          text=True).splitlines()[0])
        records, traces = {}, {}
        for case in CASES:
            records[case], traces[case] = observe(case, wavs, source, shims, folder)
            r = records[case]
            summary = {k: r[k] for k in ("bounds", "grid", "warmup", "first_modulation",
                                         "features_and_score", "feature_bits_adb_mod")}
            print("CHALLENGE_CASE", case, json.dumps(summary), flush=True)
        (folder / "runs.json").write_text(json.dumps({"provenance": provenance, "cases": records},
                                                     allow_nan=False) + "\n")
        print("CHALLENGE_PROVENANCE", json.dumps(provenance), flush=True)
        for key in ("bounds", "grid", "stored", "reads"):
            require(records["A"][key] == records["D"][key], f"Reference-only A/D mismatch: {key}")
        require(records["E"]["stored"][0] > records["D"]["stored"][0],
                "Reference E did not remove an early admission; A/D equality is nondiscriminating")
        for case in ("B", "C"):
            maximum = symmetry(case, records["A"], records[case], traces["A"], traces[case])
            print("CHALLENGE_SYMMETRY", case, "max absolute difference", maximum)
        try:
            symmetry("B", records["A"], records["A"], traces["A"], traces["A"])
        except ValueError as error:
            print("CHALLENGE_CONTROL", "unchanged A channels presented as B rejected:", error)
        else:
            raise ValueError("Missing channel exchange escaped the comparator")


if __name__ == "__main__":
    main()

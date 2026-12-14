"""Observe McGill v1r0 on six real anchor pairs and synthetic stereo counterexamples."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import wave
import zipfile

import eof
from probe import ARCHIVES, HERE, SIX_PAIRS, extract
from compare import DATA, MANIFEST, OUT
from stage import SASSEC


def instrument(source, shims):
    # Keep the original entry point for the paired uninstrumented run. Hooks read
    # original local variables, and the optional counterfactual changes only Fstart.
    text = (source / "PQevalAudio.m").read_text()
    edits = [
        ("function PQevalAudio (", "function [MOVB, Nwup, grid, reads, stateHashes, stored] = PQtraceAudio ("),
        ("% Number of PEAQ frames", """stateHashes = cell(1, Fend + 1);
if strcmp(getenv('TRACE_MODE'), 'overlap-start')
    Fstart = max(0, Fstart - 1);
end
grid = [Fstart, Fend];
reads = []; stored = [];
if strcmp(getenv('TRACE_MODE'), 'bounds')
    MOVB = []; Nwup = []; return;
end

% Number of PEAQ frames"""),
        ("PQframeMOV (i, MOVI);", "PQframeMOV (i, MOVI); stored(end+1) = is / Nadv - 1;"),
        ("    if (i >= 0)", """    stateHashes{i + Fstart + 1} = PQtraceState(Fmem);
    if (i >= 0)"""),
        ("    is = is + Nadv;", """    reads(end+1,:) = [StartS(1) + is, StartS(2) + is, i];
    is = is + Nadv;"""),
    ]
    for needle, replacement in edits:
        if text.count(needle) != 1:
            raise ValueError(f"Unexpected original driver at {needle!r}")
        text = text.replace(needle, replacement)
    (shims / "PQtraceAudio.m").write_text(text)


def run(source, shims, reference, test, mode, operands=None):
    result = subprocess.run(
        ["octave", "--quiet", "--no-gui", "--norc", "--path", shims, HERE / "trace.m"],
        env=dict(os.environ, TRACE_REFERENCE=str(reference), TRACE_TEST=str(test), TRACE_MODE=mode,
                 TRACE_OPERANDS=str(operands) if operands else ""),
        cwd=source, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=420)
    if result.returncode:
        raise RuntimeError(f"{reference} and {test}, {mode}:\n{result.stdout[-5000:]}")
    lines = [line.removeprefix("TRACE_RESULT ") for line in result.stdout.splitlines()
             if line.startswith("TRACE_RESULT ")]
    if len(lines) != 1:
        raise ValueError(f"{mode}: expected exactly one Octave result")
    row = json.loads(lines[0])
    if mode not in ("bounds", "original"):
        row["raw"] = (56.1345 / (1 + (-0.0282 * row["avg_mod_diff1"] - 0.8628) ** 2)
                      - 27.1451 * row["adb"] + 86.3515)
    return row


def write_fixture(name, samples):
    with wave.open(str(name), "wb") as output:
        output.setparams((2, 2, 48000, 0, "NONE", ""))
        output.writeframes(b"".join(struct.pack("<hh", *pair) for pair in samples))
    return name


def sparse(tmp, source, shims):
    rows = []
    for amplitude, bounds, grid in [(200, [0, 0], [0, -1]), (201, [2044, 2052], [1, 1])]:
        ref = write_fixture(tmp / f"ref-{amplitude}.wav",
                            ((0, amplitude if i == 2048 else 0) for i in range(32768)))
        test = write_fixture(tmp / f"test-{amplitude}.wav",
                             ((24000 if i == 10000 else 0, amplitude if i == 2048 else 0)
                              for i in range(32768)))
        baseline = run(source, shims, ref, ref, "bounds")
        result = run(source, shims, ref, test, "bounds")
        if result != baseline or result["bounds"] != bounds or result["driver_frame_limits"] != grid:
            raise ValueError(f"Unexpected +{amplitude} result: {result}; identity {baseline}")
        rows.append({"impulse": amplitude, "identity": baseline, "test_event_at_10000": result})
    return rows


def start_intervention(historical, overlap):
    lower, upper = historical["bounds"]
    start, end = historical["driver_frame_limits"]
    first_overlap = next(k for k in range(start + 1) if k * 1024 <= lower <= k * 1024 + 2047)
    if (overlap["bounds"] != [lower, upper] or start != lower // 1024
            or overlap["driver_frame_limits"] != [first_overlap, end]):
        raise ValueError("Bounds or retained interval disagreed with the start-only contract")
    first_average = max(start, 24)
    for row, first in ((historical, start), (overlap, first_overlap)):
        if row["driver_reads"] != [[i * 1024, i * 1024, i - first] for i in range(end + 1)]:
            raise ValueError("Absolute waveform reads or frame membership changed")
        warmup = row["averager_warmup_argument"]
        if warmup != first or first + max(0, 24 - warmup) != first_average:
            raise ValueError("The first absolute frame averaged for modulation changed")
    for digest in ("filter_history_sha256", "shared_precursors_sha256"):
        if historical[digest] != overlap[digest]:
            raise ValueError(f"Start intervention changed {digest}")

    added = list(range(first_overlap, start))
    scores = {}
    for name, row in (("historical", historical), ("earliest_overlap", overlap)):
        scores[name] = {k: row[k] for k in ("adb", "avg_mod_diff1", "raw", "feature_bits")}
        scores[name]["clipped"] = min(100.0, max(0.0, row["raw"]))
    if not added and historical["feature_bits"] != overlap["feature_bits"]:
        raise ValueError("An unexposed pair changed its numerical features")
    delta = {k: scores["earliest_overlap"][k] - scores["historical"][k]
             for k in ("adb", "avg_mod_diff1", "raw", "clipped")}
    return {"bounds": [lower, upper], "historical_frames_inclusive": [start, end],
            "earliest_overlap_frames_inclusive": [first_overlap, end], "added_frames": added,
            "added_pooled_detection": [{"frame": k, "pc": overlap["pc"][k - first_overlap],
                                        "qc": overlap["qc"][k - first_overlap]} for k in added],
            "read_frames": end + 1, "first_absolute_modulation_frame": first_average,
            "filter_history_sha256": historical["filter_history_sha256"],
            "shared_precursors_sha256": historical["shared_precursors_sha256"], **scores,
            "delta_earliest_minus_historical": delta}


def sustained(tmp, source, shims):
    # Integer square waves make the sample hashes independent of trigonometry libraries.
    def pair(i):
        if i < 1504:
            return (0, 0)
        return (6000 if (i // 37) % 2 else -6000, 4500 if (i // 53) % 2 else -4500)

    ref = write_fixture(tmp / "sustained.wav", (pair(i) for i in range(65536)))
    test = write_fixture(tmp / "early-test.wav",
                         (((22000 if (i // 7) % 2 else -22000), 0) if i < 1024 else pair(i)
                          for i in range(65536)))
    original = run(source, shims, ref, test, "historical")
    overlap = run(source, shims, ref, test, "overlap-start")
    comparison = start_intervention(original, overlap)
    if (comparison["bounds"] != [1500, 65535] or comparison["added_frames"] != [0]
            or comparison["historical_frames_inclusive"] != [1, 63]
            or not -16 < comparison["delta_earliest_minus_historical"]["raw"] < -15):
        raise ValueError("Synthetic positive control failed")
    return {"reference_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(test.read_bytes()).hexdigest(),
            "historical": original, "include_frame_zero": overlap, "start_intervention": comparison,
            "delta_include_minus_historical": {k: overlap[k] - original[k]
                                                for k in ("avg_mod_diff1", "adb", "raw")}}


def anchors(tmp, source, shims):
    records = [json.loads(line) for line in (SIX_PAIRS / "results/native-retry-ef65456.jsonl")
               .read_text().splitlines()]
    expected = {(r["reference"], r["test"]): r for r in records
                if r.get("engine") == "McGill-v1r0-with-Octave-compat"}
    corpus = DATA / "SASSEC.zip"
    with corpus.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SASSEC:
            raise ValueError("SASSEC archive hash mismatch")
    with zipfile.ZipFile(corpus) as archive:
        for name, digest in MANIFEST["sha256"].items():
            if name.endswith(".wav"):
                content = archive.read("SASSEC/Signals/" + name)
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Unexpected samples in {name}")
                (tmp / name).parent.mkdir(exist_ok=True)
                (tmp / name).write_bytes(content)

    py_rows = (SIX_PAIRS / "results/pyeval-e724b49.jsonl").read_text().splitlines()
    py_scores = {(r["reference"], r["test"]): r["score"] for r in map(json.loads, py_rows)
                 if r.get("engine") == "PyEvalAudio"}

    def compare_pair(case):
        ref, test = case["reference"], case["test"]
        archived = expected[ref, test]
        original = run(source, shims, tmp / ref, tmp / test, "original")["feature_bits"]
        output = (tmp / test).with_suffix(".trace")
        output.mkdir()
        row = run(source, shims, tmp / ref, tmp / test, "anchor", output / "historical.tsv")
        if original != row["feature_bits"]:
            repeat = run(source, shims, tmp / ref, tmp / test, "original")["feature_bits"]
            raise ValueError(f"Binary64 ADB/AvgModDiff1 differ for {ref}/{test}: "
                             f"untouched {original}, instrumented {row['feature_bits']}, "
                             f"untouched repeat {repeat}")
        overlap = run(source, shims, tmp / ref, tmp / test, "overlap-start", output / "overlap.tsv")
        intervention = start_intervention(row, overlap)
        error = {k: row[k] - archived[k] for k in ("avg_mod_diff1", "adb", "raw")}
        if any(abs(e) > 1e-12 for e in error.values()):
            raise ValueError(f"Archive difference for {ref}/{test}: {error}")
        result = {"reference": ref, "test": test, "bounds": row["bounds"],
                  "stored_frames": row["stored_frames"],
                  "driver_reads": row["driver_reads"],
                  "averager_warmup_argument": row["averager_warmup_argument"],
                  "instrumented": [row["adb"], row["avg_mod_diff1"]],
                  "instrumented_bits": row["feature_bits"], "original_reducer_bits": original,
                  "raw": row["raw"], "difference_vs_archive": error, "start_intervention": intervention}
        print(json.dumps({"anchor": result}, allow_nan=False), flush=True)
        eof_result = eof.analyze(tmp, case, row, overlap, original, output, py_scores[ref, test])
        return result, eof_result

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(compare_pair, MANIFEST["cases"]))
    eof.save([record for _, record in results], tmp, OUT)
    return [trace for trace, _ in results]


def prepare_observer(tmp):
    source = extract("mcgill", tmp) / "PQevalAudio"
    shims = tmp / "shims"
    shims.mkdir()
    for name in ("wavread.m", "mcgill_compat.m"):
        shutil.copyfile(SIX_PAIRS / name, shims / name)
    (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
    (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
    shutil.copyfile(HERE / "PQtraceState.m", shims / "PQtraceState.m")
    shutil.copyfile(HERE / "capture_reductions.m", shims / "capture_reductions.m")
    instrument(source, shims)
    return source, shims


def main():
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        source, shims = prepare_observer(tmp)
        result = {"provenance": {
            "mcgill_archive_sha256": ARCHIVES["mcgill"][0], "sassec_archive_sha256": SASSEC,
            "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                                     text=True).strip(),
            "octave": subprocess.check_output(["octave", "--version"], text=True).splitlines()[0]}}
        print(json.dumps({"provenance": result["provenance"]}), flush=True)
        for key, probe in (("sparse", sparse), ("sustained", sustained), ("anchors", anchors)):
            result[key] = probe(tmp, source, shims)
            print(json.dumps({key: result[key]}, allow_nan=False), flush=True)
        out = OUT / "mcgill-frame-trace.json"
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

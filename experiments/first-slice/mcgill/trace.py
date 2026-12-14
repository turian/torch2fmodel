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

from probe import ARCHIVES, HERE, SIX_PAIRS, extract
from compare import DATA, MANIFEST, OUT
from stage import SASSEC


def instrument(source, shims):
    # Keep the original entry point for the paired uninstrumented run. Hooks read
    # original local variables, and the optional counterfactual changes only Fstart.
    text = (source / "PQevalAudio.m").read_text()
    edits = [
        ("function PQevalAudio (", "function [MOVB, Nwup, grid, reads] = PQtraceAudio ("),
        ("% Number of PEAQ frames", """if strcmp(getenv('TRACE_MODE'), 'include-zero')
    assert(Fstart == 1);
    Fstart = 0;
end
grid = [Fstart, Fend];
reads = [];
if strcmp(getenv('TRACE_MODE'), 'bounds')
    MOVB = []; Nwup = []; return;
end

% Number of PEAQ frames"""),
        ("    is = is + Nadv;", """    reads(end+1,:) = [StartS(1) + is, StartS(2) + is, i];
    is = is + Nadv;"""),
    ]
    for needle, replacement in edits:
        if text.count(needle) != 1:
            raise ValueError(f"Unexpected original driver at {needle!r}")
        text = text.replace(needle, replacement)
    (shims / "PQtraceAudio.m").write_text(text)


def run(source, shims, reference, test, mode):
    result = subprocess.run(
        ["octave", "--quiet", "--no-gui", "--norc", "--path", shims, HERE / "trace.m"],
        env=dict(os.environ, TRACE_REFERENCE=str(reference), TRACE_TEST=str(test), TRACE_MODE=mode),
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
    overlap = run(source, shims, ref, test, "include-zero")
    if original["bounds"] != [1500, 65535] or overlap["bounds"] != original["bounds"]:
        raise ValueError("Sustained fixture did not isolate frame selection")
    if (original["driver_frame_limits"], overlap["driver_frame_limits"]) != ([1, 63], [0, 63]):
        raise ValueError("Unexpected frame limits")
    if (original["averager_warmup_argument"], overlap["averager_warmup_argument"]) != (1, 0):
        raise ValueError("Unexpected averaging clock")
    for i, (before, after) in enumerate(zip(original["driver_reads"], overlap["driver_reads"], strict=True)):
        if before != [i * 1024, i * 1024, i - 1] or after != [i * 1024, i * 1024, i]:
            raise ValueError(f"Unexpected waveform reads at frame {i}")
    for field in ("modulation", "weights", "pc", "qc"):
        old = original[field] if field in ("modulation", "weights") else [original[field]]
        new = overlap[field] if field in ("modulation", "weights") else [overlap[field]]
        if any(a != b[1:] for a, b in zip(old, new, strict=True)):
            raise ValueError(f"Common absolute frames differ in {field}")
    return {"reference_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(test.read_bytes()).hexdigest(),
            "historical": original, "include_frame_zero": overlap,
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

    def compare_pair(case):
        ref, test = case["reference"], case["test"]
        archived = expected[ref, test]
        original = run(source, shims, tmp / ref, tmp / test, "original")["feature_bits"]
        row = run(source, shims, tmp / ref, tmp / test, "anchor")
        if original != row["feature_bits"]:
            repeat = run(source, shims, tmp / ref, tmp / test, "original")["feature_bits"]
            raise ValueError(f"Binary64 ADB/AvgModDiff1 differ for {ref}/{test}: "
                             f"untouched {original}, instrumented {row['feature_bits']}, "
                             f"untouched repeat {repeat}")
        error = {k: row[k] - archived[k] for k in ("avg_mod_diff1", "adb", "raw")}
        if any(abs(e) > 1e-12 for e in error.values()):
            raise ValueError(f"Archive difference for {ref}/{test}: {error}")
        result = {"reference": ref, "test": test, "bounds": row["bounds"],
                  "instrumented": [row["adb"], row["avg_mod_diff1"]],
                  "instrumented_bits": row["feature_bits"], "original_reducer_bits": original,
                  "raw": row["raw"], "difference_vs_archive": error}
        print(json.dumps({"anchor": result}, allow_nan=False), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(compare_pair, MANIFEST["cases"]))


def main():
    shims_files = ("wavread.m", "mcgill_compat.m")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        source = extract("mcgill", tmp) / "PQevalAudio"
        shims = tmp / "shims"
        shims.mkdir()
        for name in shims_files:
            shutil.copyfile(SIX_PAIRS / name, shims / name)
        (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
        (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
        instrument(source, shims)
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

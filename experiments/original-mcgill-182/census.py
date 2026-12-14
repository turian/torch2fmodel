"""Measure original McGill waveform scores, first on six known pairs, then on SASSEC."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "band-edge-impact"))
from measure import evaluate, prepare_shims
from compare import DATA, MANIFEST, pcm, score_matches
from alternatives import ARCHIVES, extract
from eof import score
from sassec import REFERENCE_SHA256, published_cases, require_hash
from stage import SASSEC

ARCHIVE = HERE / "results.jsonl"
BASELINE = EXPERIMENTS / "first-slice/results/sassec-reducer-arms.json"
WORKERS = 3


def pair(row):
    return row["reference"], row["test"]


def signal_inputs(cases, directory):
    archive_file = DATA / "SASSEC.zip"
    require_hash(archive_file, SASSEC)
    signals = {}
    with zipfile.ZipFile(archive_file) as archive:
        for name in sorted({name for case in cases for name in pair(case)}):
            member = "anker_mix/" + name[7:] if name.startswith("anchor/") else name
            path = directory / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(archive.read("SASSEC/Signals/" + member))
            if name in MANIFEST["sha256"]:
                require_hash(path, MANIFEST["sha256"][name])
            signals[name] = hashlib.sha256(pcm(name, directory)).hexdigest()
    return signals


def profile():
    # Only verified receipts from the same measurement and numerics may resume.
    dependencies = [Path(__file__), EXPERIMENTS / "band-edge-impact/measure.py",
                    *(EXPERIMENTS / "first-slice/mcgill" / file for file in
                      ("trace.py", "trace.m", "eof.py")),
                    *(EXPERIMENTS / "six-pairs" / file for file in
                      ("mcgill_compat.m", "wavread.m", "alternatives.py", "compare.py"))]
    return dict(scorer="McGill PQevalAudio Basic v1r0 with Octave WAV compatibility",
                mcgill_sha256=ARCHIVES["mcgill"][0], sassec_sha256=SASSEC,
                csv_sha256=REFERENCE_SHA256, machine=platform.machine(),
                octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
                thread_environment={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                numerical_libraries=subprocess.check_output(
                    ["octave", "--quiet", "--norc", "--eval",
                     "disp(version('-blas')); disp(version('-fftw')); disp(fftw('threads'));"],
                    text=True).strip().splitlines(),
                source_sha256={str(path.relative_to(EXPERIMENTS)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in dependencies})


def validate_row(row, expected, signals):
    key = pair(row)
    if key not in expected:
        raise ValueError(f"Unexpected pair {key}")
    if row["target"] != expected[key]["target"] or row["pcm_sha256"] != [signals[n] for n in key]:
        raise ValueError(f"Wrong target or PCM for {key}")
    values = score(row["feature_bits"])
    if any(row[field] != value for field, value in values.items()):
        raise ValueError(f"Inconsistent full-precision feature or calibration for {key}")


def read_rows(path, provenance, expected, signals, *, frozen=False):
    with path.open() as stream:
        saved = json.loads(next(stream))["profile"]
        # Resume only identical measurements. A frozen receipt has its own hash and
        # producing toolchain; verify its inputs and repeat the controls on this host.
        keys = ("scorer", "mcgill_sha256", "sassec_sha256", "csv_sha256") if frozen else provenance
        if any(saved.get(k) != provenance[k] for k in keys):
            raise ValueError(f"Checkpoint measurement profile changed: {path}")
        rows = {}
        for line in stream:
            row = json.loads(line)
            validate_row(row, expected, signals)
            key = pair(row)
            if key in rows:
                raise ValueError(f"Duplicate checkpoint pair {key}")
            rows[key] = row
    return rows


def summary(expected, rows):
    if rows.keys() != expected.keys():
        raise ValueError(f"Missing or unexpected pairs: {rows.keys() ^ expected.keys()}")
    observations = []
    for key, case in expected.items():
        value = rows[key]["clipped"]
        matched, _ = score_matches(case, value)
        observations.append((key[0] == key[1], matched, abs(value - float(case["target"])), key))
    worst = max(observations, key=lambda obs: obs[2])
    return dict(pairs=len(rows), identities_exact=sum(identity and ok for identity, ok, _, _ in observations),
                interiors_in_interval=sum(not identity and ok for identity, ok, _, _ in observations),
                max_absolute_error=worst[2], worst_pair=worst[3],
                outside=[key for _, ok, _, key in observations if not ok])


def emit(stream, data):
    line = json.dumps(data, allow_nan=False)
    stream.write(line + "\n")
    stream.flush()
    print("MCGILL182 " + line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="append completed pairs or resume this file")
    parser.add_argument("--full", action="store_true", help="measure all pairs even when a frozen archive exists")
    args = parser.parse_args()
    cases = published_cases(DATA / "ReferenceNumbers.csv")
    expected = {pair(case): case for case in cases}
    if len(expected) != 182 or len(cases) != 182 or sum(r == t for r, t in expected) != 14:
        raise ValueError("Expected 182 distinct ordered pairs including 14 identities")
    if args.checkpoint.resolve() == ARCHIVE:
        raise ValueError("Use a separate checkpoint for fresh measurements")
    anchors = {pair(row): row["historical"]["feature_bits"] for row in json.loads(BASELINE.read_text())}
    if set(anchors) != {pair(case) for case in MANIFEST["cases"]} or len(anchors) != 6:
        raise ValueError("Expected the six archived untouched-driver anchors")
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        source = extract("mcgill", directory) / "PQevalAudio"
        shims = prepare_shims(source)
        signals = signal_inputs(cases, directory)
        frame_census = json.loads((EXPERIMENTS / "reference-census/results.json").read_text())
        frame_inputs = {src["path"]: ref["pcm_sha256"] for ref in frame_census["references"]
                        for src in ref["sources"]}
        if frame_inputs != {ref: signals[ref] for ref, _ in expected}:
            raise ValueError("Decoded references disagree with the 14-reference frame census")
        provenance = profile()
        archive = {}
        if not ARCHIVE.exists() and not args.full:
            raise ValueError("Missing frozen original-driver census; use --full for a new collection")
        if ARCHIVE.exists():
            require_hash(ARCHIVE, (HERE / "results.sha256").read_text().strip())
            archive = read_rows(ARCHIVE, provenance, expected, signals, frozen=True)
            summary(expected, archive)
        resumed = args.checkpoint.exists()
        rows = read_rows(args.checkpoint, provenance, expected, signals) if resumed else {}
        if archive:
            for key, row in rows.items():
                if row != archive[key]:
                    raise ValueError(f"Resumed measurement differs from the frozen receipt for {key}")
        args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        with args.checkpoint.open("a" if resumed else "x") as checkpoint:
            if not resumed:
                emit(checkpoint, {"profile": provenance})
            print("RUN " + json.dumps(dict(commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(), resumed=len(rows),
                workers=WORKERS, python=platform.python_version())), flush=True)

            fresh = set()

            def measure(key):
                start = time.monotonic()
                bits, values = evaluate(source, shims, *(directory / n for n in key))
                row = dict(**expected[key], pcm_sha256=[signals[n] for n in key], feature_bits=bits, **values)
                return row, time.monotonic() - start

            def batch(keys):
                times = []
                failed = []
                with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                    tasks = {pool.submit(measure, key): key for key in keys}
                    for future in as_completed(tasks):
                        key = tasks[future]
                        try:
                            row, seconds = future.result()
                            validate_row(row, expected, signals)
                            if key in anchors and row["feature_bits"] != anchors[key]:
                                raise ValueError(f"Six-pair feature bits {row['feature_bits']} vs {anchors[key]}")
                            for previous in (rows, archive):
                                if key in previous and row != previous[key]:
                                    raise ValueError(f"Fresh measurement differs from stored row: {row}")
                        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                            failed.append(key)
                            print("PAIR_ERROR " + json.dumps({"pair": key, "error": str(error)}), flush=True)
                            continue
                        if key not in rows:
                            emit(checkpoint, row)
                        rows[key] = row
                        fresh.add(key)
                        times.append(seconds)
                if failed:
                    raise ValueError(f"Measurement failed for {failed}; successful pairs are checkpointed")
                return times

            timings = batch(anchors)
            pending = [key for key in expected if key not in rows]
            print("BASELINE " + json.dumps(dict(anchors=6, seconds_per_pair=timings,
                  remaining_pairs=len(pending), estimated_remaining_seconds=math.ceil(
                      sum(timings) / len(timings) * len(pending) / WORKERS))), flush=True)
            if not archive or args.full:
                batch(pending)
                measured = rows
            else:
                checked_refs = {ref for ref, _ in anchors}
                witnesses = []
                for prefix in ("anchor/", "Algo"):
                    key = next((r, t) for r, t in expected if r not in checked_refs and t.startswith(prefix))
                    checked_refs.add(key[0])
                    witnesses.append(key)
                batch(witnesses)
                measured = archive
            print("CENSUS " + json.dumps(dict(**summary(expected, measured), fresh_pairs=len(fresh),
                  corpus_source="checkpoint" if measured is rows else "frozen archive")), flush=True)


if __name__ == "__main__":
    main()

"""Score the published SASSEC waveform pairs through the historical native Torch features."""
import hashlib
import io
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from pathlib import Path

from clipping import clip_branch
from compare import DATA, HERE, MANIFEST, OUT, record, score
from sassec import REFERENCE_SHA256, check_results, published_cases, require_hash, signals_member
from stage import SASSEC

ENGINE = "twof-mcgill-v1r0"


def decode(archive, name):
    import torch

    content = archive.read(signals_member(name))
    if name in MANIFEST["sha256"] and hashlib.sha256(content).hexdigest() != MANIFEST["sha256"][name]:
        raise ValueError(f"{name}: WAV bytes differ from the six-pair manifest")
    with wave.open(io.BytesIO(content)) as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels(), wav.getcomptype()) != (48000, 2, 2, "NONE"):
            raise ValueError(f"{name}: expected stereo 48 kHz PCM16")
        frames = wav.getnframes()
        pcm = bytearray(wav.readframes(frames))
        if len(pcm) != frames * 4:
            raise ValueError(f"{name}: truncated PCM")
    if sys.byteorder != "little":
        raise RuntimeError("This waveform runner requires a little-endian host")
    samples = torch.frombuffer(pcm, dtype=torch.int16).reshape(-1, 2).T
    return samples, hashlib.sha256(pcm).hexdigest()


ORIGINAL = HERE.parent / "original-mcgill-182/results.jsonl"


def original_rows(cases, path=ORIGINAL):
    require_hash(path, ORIGINAL.with_suffix(".sha256").read_text().strip())
    with path.open() as source:
        profile = json.loads(next(source))["profile"]
        rows = [json.loads(line) for line in source]
    if (profile["scorer"] != "McGill PQevalAudio Basic v1r0 with Octave WAV compatibility"
            or profile["mcgill_sha256"] != "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a"
            or profile["sassec_sha256"] != SASSEC or profile["csv_sha256"] != REFERENCE_SHA256):
        raise ValueError("McGill profile does not match the pinned corpus")
    expected = [(c["reference"], c["test"], c["target"]) for c in cases]
    if len(expected) != 182 or len(set(pair[:2] for pair in expected)) != 182 or [
        (r["reference"], r["test"], r["target"]) for r in rows
    ] != expected:
        raise ValueError("Expected 182 McGill observations in published order")
    return {(row["reference"], row["test"]): row for row in rows}


def compare_original(pair, observed, expected):
    if observed["pcm_sha256"] != expected["pcm_sha256"]:
        raise ValueError(f"{pair}: decoded PCM hashes {observed['pcm_sha256']} != {expected['pcm_sha256']}")
    # Binary64 operands and binary64 budgets, absolute only. The published-score
    # gate keeps its own exact decimal budget in compare.score_matches.
    for key, budget in (("avg_mod_diff1", 1e-8), ("adb", 1e-9), ("raw", 4e-8), ("clipped", 4e-8)):
        if not (math.isfinite(observed[key]) and math.isfinite(expected[key])):
            raise ValueError(f"{pair}: nonfinite {key}, native Torch {observed[key]}, McGill {expected[key]}")
        if not math.isclose(observed[key], expected[key], abs_tol=budget, rel_tol=0):
            raise ValueError(f"{pair}: {key} native Torch {observed[key]}, McGill {expected[key]}, budget {budget}")
    if clip_branch(observed["raw"]) != clip_branch(expected["raw"]):
        raise ValueError(f"{pair}: clipping decisions differ for {observed['raw']} and {expected['raw']}")


def reject_changed_score(path, cases):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    # Change an actual identity score but preserve its raw score and saved pass flag.
    identity = next(row for row in lines if "score" in row and row["reference"] == row["test"])
    identity["score"] = 99.9999
    with tempfile.TemporaryDirectory() as folder:
        damaged = Path(folder) / "damaged.jsonl"
        damaged.write_text("".join(json.dumps(row) + "\n" for row in lines))
        try:
            check_results(damaged, cases, engine=ENGINE)
        except ValueError as error:
            expected = f"Historical score regression for {(identity['reference'], identity['test'])}:"
            if not str(error).startswith(expected):
                raise
            return
    raise RuntimeError("A wrong native waveform identity score passed the regression gate")


def main():
    import torch
    from torch2fmodel.score import score_from_features
    from torch2fmodel.waveform import features

    start = time.monotonic()
    torch.set_num_threads(1)
    cases = published_cases(DATA / "ReferenceNumbers.csv")
    corpus = DATA / "SASSEC.zip"
    require_hash(corpus, SASSEC)
    original = original_rows(cases)
    references = sorted({case["reference"] for case in cases})
    identities = sum(case["reference"] == case["test"] for case in cases)
    if len(references) != 14 or identities != 14 or not all(case in cases for case in MANIFEST["cases"]):
        raise ValueError("Published corpus must contain 14 references, 14 identities and all six calibration pairs")
    OUT.mkdir(parents=True, exist_ok=True)
    result = OUT / "results.jsonl"
    result.write_text("")
    record(scorer=ENGINE, revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
           torch=torch.__version__, threads=torch.get_num_threads(), corpus_sha256=SASSEC, csv_sha256=REFERENCE_SHA256)
    with zipfile.ZipFile(corpus) as archive, torch.inference_mode():
        decoded_refs = {name: decode(archive, name) for name in references}
        if len({digest for _, digest in decoded_refs.values()}) != 14:
            raise ValueError("Expected 14 distinct decoded PCM reference hashes")
        for index, case in enumerate(cases):
            ref, ref_digest = decoded_refs[case["reference"]]
            test_name = case["test"]
            test, test_digest = decoded_refs[test_name] if test_name in decoded_refs else decode(archive, test_name)
            try:
                movs = features(ref, test, sample_rate=48000)
                head = score_from_features(movs.avg_mod_diff_1b, movs.adb_b)
                observed = dict(raw=head.raw.item(), clipped=head.clipped.item(), avg_mod_diff1=movs.avg_mod_diff_1b.item(),
                                adb=movs.adb_b.item(), pcm_sha256=[ref_digest, test_digest])
                score(ENGINE, case, observed["clipped"], raw=observed["raw"], avg_mod_diff1=observed["avg_mod_diff1"],
                      adb=observed["adb"], pcm_sha256=observed["pcm_sha256"])
                key = (case["reference"], test_name)
                compare_original(key, observed, original[key])
            except (ValueError, TypeError, RuntimeError) as error:
                record(measurement="partial", pairs_scored_before_failure=index, failing_pair=[case["reference"], test_name],
                       historical_regression="failed", detail=str(error))
                raise RuntimeError(f"{case['reference']} → {test_name}: {error}") from error
    try:
        summary = check_results(result, cases, engine=ENGINE)
    except (ValueError, KeyError, TypeError) as error:
        record(measurement="completed", historical_regression="failed", detail=str(error))
        raise
    reject_changed_score(result, cases)
    record(measurement="completed", historical_regression="passed", **summary, references=14,
           original_feature_pairs=len(original), identities=identities, interior=len(cases)-identities, development_overlap=len(MANIFEST["cases"]),
           wrong_identity_rejected=True, elapsed_seconds=time.monotonic()-start,
           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))


if __name__ == "__main__":
    main()

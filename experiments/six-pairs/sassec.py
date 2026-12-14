"""Run the six-pair Rust adapter unchanged on the full, published SASSEC corpus."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from boundary import rust_boundary
from compare import DATA, MANIFEST, OUT, record, run_rust, score_matches
from stage import SASSEC

REFERENCE_SHA256 = "1e57c10547e9c7af9e8ded02f21b027951718d380a0d212e9538f8a28fd331ed"


def require_hash(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected bytes in {path.name}")


def published_cases(reference_csv):
    require_hash(reference_csv, REFERENCE_SHA256)
    with reference_csv.open(newline="") as f:
        return [dict(reference=row["Reference_Signal"].removeprefix("./Signals/"),
                     test=row["Test_Signal"].removeprefix("./Signals/"),
                     target=row["Estimated_Mean_MUSHRA_Score"])
                for row in csv.DictReader(f, delimiter=";")]


def signals_member(name):
    path = "anker_mix/" + name[7:] if name.startswith("anchor/") else name
    return "SASSEC/Signals/" + path


def check_results(result, cases, *, engine="audioeval-rs"):
    expected = {(c["reference"], c["test"]): c for c in cases}
    if len(expected) != 182 or len(cases) != 182:
        raise ValueError("Expected 182 unique ordered pairs in the published CSV")
    seen = set()
    errors = []
    upstream_matches = 0
    for line in result.read_text().splitlines():
        row = json.loads(line)
        if "score" not in row and row.get("engine") != engine:
            continue  # provenance, boundary diagnostic or previous run summary
        pair = (row["reference"], row["test"])
        if row.get("engine") != engine or pair not in expected:
            raise ValueError(f"Unexpected scorer or pair: {row.get('engine')} {pair}")
        if pair in seen:
            raise ValueError(f"Duplicate score for {pair}")
        seen.add(pair)
        case = expected[pair]
        if row["target"] != case["target"]:
            raise ValueError(f"Incorrect target for {pair}: {row['target']} vs {case['target']}")
        value = row["score"]
        matched, upstream = score_matches(case, value)
        if not matched:
            raise ValueError(f"Historical score regression for {pair}: {value} vs {case['target']}")
        upstream_matches += upstream
        errors.append(abs(value - float(case["target"])))
    if seen != expected.keys():
        raise ValueError(f"Missing scores for {sorted(expected.keys() - seen)}")
    return dict(pairs=len(seen), matches=len(seen), within_upstream_rust_tolerance=upstream_matches,
                max_absolute_error=max(errors))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = OUT / "results.jsonl"
    result.write_text("")
    cases = published_cases(DATA / "ReferenceNumbers.csv")
    for name, expected in MANIFEST["sha256"].items():
        if name.startswith("audioeval-rs/"):
            require_hash(DATA / name, expected)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        corpus = root / "SASSEC.zip"
        with corpus.open("wb") as out:
            for part in sorted(DATA.glob("SASSEC.part-*")):
                with part.open("rb") as f:
                    shutil.copyfileobj(f, out)
        require_hash(corpus, SASSEC)
        with zipfile.ZipFile(corpus) as archive:
            names = {case[key] for case in cases for key in ("test", "reference")}
            for name in sorted(names):
                audio_path = root / name
                audio_path.parent.mkdir(exist_ok=True)
                audio_path.write_bytes(archive.read(signals_member(name)))
        record(source_revision=MANIFEST["revisions"]["audioeval-rs"], corpus_sha256=SASSEC,
               target_csv_sha256=REFERENCE_SHA256, pairs=len(cases))
        run_rust(root, cases=cases, audio_root=root)
        rust_boundary(root)
    try:
        summary = check_results(result, cases)
    except (ValueError, KeyError, TypeError) as error:
        record(measurement="completed", historical_regression="failed", detail=str(error))
        raise
    record(measurement="completed", historical_regression="passed", **summary)


if __name__ == "__main__":
    main()

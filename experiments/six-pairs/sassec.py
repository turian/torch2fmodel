"""Run the six-pair Rust adapter unchanged on the full, published SASSEC corpus."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from boundary import rust_boundary
from compare import DATA, MANIFEST, OUT, record, run_rust
from stage import SASSEC

REFERENCE_SHA256 = "1e57c10547e9c7af9e8ded02f21b027951718d380a0d212e9538f8a28fd331ed"


def require_hash(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected bytes in {path.name}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = OUT / "results.jsonl"
    result.write_text("")
    reference_csv = DATA / "ReferenceNumbers.csv"
    require_hash(reference_csv, REFERENCE_SHA256)
    for name, expected in MANIFEST["sha256"].items():
        if name.startswith("audioeval-rs/"):
            require_hash(DATA / name, expected)
    with reference_csv.open(newline="") as f:
        cases = [dict(reference=row["Reference_Signal"].removeprefix("./Signals/"),
                      test=row["Test_Signal"].removeprefix("./Signals/"),
                      target=row["Estimated_Mean_MUSHRA_Score"])
                 for row in csv.DictReader(f, delimiter=";")]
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
                source = "anker_mix/" + name[7:] if name.startswith("anchor/") else name
                audio_path.write_bytes(archive.read("SASSEC/Signals/" + source))
        record(source_revision=MANIFEST["revisions"]["audioeval-rs"], corpus_sha256=SASSEC,
               target_csv_sha256=REFERENCE_SHA256, pairs=len(cases))
        run_rust(root, cases=cases, audio_root=root)
        rust_boundary(root)
    rows = [r for r in map(json.loads, result.read_text().splitlines()) if "score" in r]
    if len(rows) != len(cases):
        raise ValueError("Incomplete result export")
    record(pairs=len(rows), matches=sum(r["matches_reference"] for r in rows),
           within_upstream_rust_tolerance=sum(r["within_upstream_rust_tolerance"] for r in rows),
           max_absolute_error=max(abs(r["difference"]) for r in rows))


if __name__ == "__main__":
    main()

"""Order a complete McGill checkpoint by the pinned published CSV."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from census import (
    ARCHIVE, DATA, pair, profile, published_cases, read_rows, require_hash,
    score, signal_inputs, summary,
)


def finalize(checkpoint, output, provenance, expected, signals):
    rows = read_rows(checkpoint, provenance, expected, signals)
    report = summary(expected, rows)  # Includes exact set membership.
    ordered = [{"profile": provenance}]
    for key in expected:
        row = rows[key]
        # Numeric equality alone would hide a signed-zero change.
        values = score(row["feature_bits"])
        if any(type(row[k]) is not float or row[k].hex() != v.hex() for k, v in values.items()):
            raise ValueError(f"Feature words or calibration changed for {key}")
        ordered.append(dict(**expected[key], pcm_sha256=row["pcm_sha256"],
                            feature_bits=row["feature_bits"], **values))
    payload = "".join(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"
                      for item in ordered).encode("utf-8")
    if output.suffix != ".jsonl":
        raise ValueError("Expected a new .jsonl output")
    sidecar = output.with_suffix(".sha256")
    checksum = hashlib.sha256(payload).hexdigest()
    with output.open("xb") as stream:
        try:
            with sidecar.open("xb") as digest:
                stream.write(payload)
                stream.flush()
                digest.write((checksum + "\n").encode("ascii"))
        except FileExistsError:
            stream.close()
            output.unlink()
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = published_cases(DATA / "ReferenceNumbers.csv")
    expected = {pair(case): case for case in cases}
    if len(expected) != 182 or len(cases) != 182 or sum(r == t for r, t in expected) != 14:
        raise ValueError("Expected 182 distinct ordered pairs including 14 identities")
    # Allow reordering a copy of the frozen collection without silently
    # attributing its observations to the current host and source revision.
    provenance = None
    if ARCHIVE.exists():
        require_hash(ARCHIVE, ARCHIVE.with_suffix(".sha256").read_text().strip())
        with ARCHIVE.open() as stream, args.checkpoint.open() as incoming:
            frozen = json.loads(next(stream))["profile"]
            if json.loads(next(incoming)) == {"profile": frozen}:
                provenance = frozen
    with tempfile.TemporaryDirectory() as tmp:
        signals = signal_inputs(cases, Path(tmp))
        report = finalize(args.checkpoint, args.output, provenance or profile(), expected, signals)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()

"""Integrity checks for the independent McGill observations used by wheel CI."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CASES = "ABCDE"
SYNTHETIC = {f"{case}.tsv" for case in CASES} | {"runs.json"}
FRAME_KEYS = ("reference", "test", "bounds", "stored_frames", "driver_reads",
              "averager_warmup_argument")
PINNED = {
    "mcgill-reference/mcgill-frame-trace.json",
    *(f"mcgill-reference/frozen-challenge/{name}" for name in SYNTHETIC),
    "first-slice/results/sassec-reducer-inputs.tsv",
    "first-slice/results/sassec-reducer-arms.json",
    "six-pairs/inputs.json",
}


def check_pins(root=EXPERIMENTS):
    folder = root / "mcgill-reference"
    records = (folder / "inputs.sha256").read_text().splitlines()
    entries = [line.split("  ", 1) for line in records]
    if sorted(name for _, name in entries) != sorted(PINNED):
        raise ValueError("Missing, duplicated or unknown McGill evidence")
    if {p.name for p in (folder / "frozen-challenge").iterdir()} != SYNTHETIC:
        raise ValueError("Unexpected synthetic trace inventory")
    for digest, name in entries:
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"McGill evidence SHA-256 mismatch for {name}")
    print(f"Checked {len(entries)} pinned files")


def frames(folder):
    rows = json.loads((folder / "mcgill-frame-trace.json").read_bytes())["anchors"]
    return [{key: row[key] for key in FRAME_KEYS} for row in rows]


def compare(fresh, pinned=HERE):
    """Compare all replay operands. The two captures have different git revisions."""
    expected, observed = frames(pinned), frames(fresh)
    if len(expected) != 6 or len(observed) != 6:
        raise ValueError("Expected six original-driver pairs")
    for i, (a, b) in enumerate(zip(expected, observed, strict=True)):
        for key in FRAME_KEYS:
            if a[key] != b[key]:
                raise ValueError(f"McGill pair {i} changed {key}")
    for name in sorted(SYNTHETIC):
        a, b = ((folder / "frozen-challenge" / name).read_bytes() for folder in (pinned, fresh))
        if name == "runs.json":
            a, b = json.loads(a), json.loads(b)
            for result in (a, b):
                result["provenance"].pop("revision")
                if list(result["cases"]) != list(CASES):
                    raise ValueError("Expected five ordered synthetic cases")
        if a != b:
            raise ValueError(f"Fresh McGill observations differ in {name}")
    print("Fresh McGill frame schedules and all five synthetic traces match the pinned evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="output directory of a fresh McGill run")
    args = parser.parse_args()
    check_pins()
    if args.compare:
        compare(args.compare)

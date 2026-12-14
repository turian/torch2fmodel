"""Replay shared sparse cases against the native Rust and frozen Lean programs."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/frame-pilot"))
from corpus import cases

RUST = ROOT / "experiments/first-slice/rust"
LEAN = ROOT / "research/publications-only"


def materialize(case):
    data = bytearray(4 * case["length"])
    for index, channel, value in case["events"]:
        if not (0 <= index < case["length"] and channel in (0, 1)):
            raise ValueError(case["name"])
        struct.pack_into("<h", data, 4 * index + 2 * channel, value)
    return data


def expected(data):
    samples = list(struct.iter_unpack("<hh", data))
    # Two independent running sums of the most recent five sample magnitudes.
    sums = [0, 0]
    lo = hi = None
    for i, pair in enumerate(samples):
        for ch in (0, 1):
            sums[ch] += abs(pair[ch])
            if i >= 5:
                sums[ch] -= abs(samples[i - 5][ch])
        if i >= 4 and max(sums) > 200:
            if lo is None:
                lo = i - 4
            hi = i
    candidates = list(range(-1024, len(samples), 1024))
    if lo is None:
        return None, [None, [], candidates]
    retained = [s for s in candidates if s <= hi and lo < s + 2048]
    earliest = next(s // 1024 for s in candidates if 0 <= s <= lo < s + 2048)
    return [lo, earliest, hi], [[lo, hi], retained, candidates]


def run_rows(command, paths, **kwargs):
    start = time.monotonic()
    out = subprocess.check_output([*command, *paths], text=True, **kwargs)
    print(f"{command[0]} replay wall seconds including startup: {time.monotonic()-start:.3f}")
    return [json.loads(line) for line in out.splitlines()]


def main():
    pilot = list(cases())
    if len(pilot) != 32:
        raise ValueError(f"Expected 32 pilot cases, got {len(pilot)}")
    # Losing the active channel is a harmful mapping change. Swapping channels
    # leaves the either-channel predicate unchanged.
    controls = [
        {"name": "right-only", "length": 5, "events": [[4, 1, 201]]},
        {"name": "swapped", "length": 5, "events": [[4, 0, 201]]},
        {"name": "left-duplicated", "length": 5, "events": []},
    ]
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        env = dict(os.environ, LEAN_PATH=str(tmp))
        # Build the exact tracked declarations, including the import between them.
        for module in ("PaperBounds", "PaperFramePolicy"):
            subprocess.run(["lean", "-o", tmp / (module + ".olean"), module + ".lean"],
                           check=True, cwd=LEAN, env=env)
        subprocess.run(["cargo", "build", "--locked", "--release", "--example", "replay",
                        "--target-dir", tmp / "cargo"], check=True, cwd=RUST)
        paths = []
        inputs = []
        for case in pilot + controls:
            path = tmp / (case["name"] + ".pcm")
            data = materialize(case)
            path.write_bytes(data)
            paths.append(path)
            inputs.append(data)
        rust = run_rows([tmp / "cargo/release/examples/replay"], paths)
        lean = run_rows(["lean", "--run", "Replay.lean"], paths, cwd=HERE, env=env)
        for path, data, hit, selection in zip(paths, inputs, rust, lean, strict=True):
            wanted = expected(data)
            if (hit, selection) != wanted:
                raise AssertionError((path.stem, hit, selection, wanted))
            print(json.dumps(dict(name=path.stem, pcm_sha256=hashlib.sha256(data).hexdigest(),
                                  rust_hit=hit, lean_bounds=selection[0],
                                  lean_enabled=selection[1], lean_disabled=selection[2])))
        if rust[-3:] != [[0, 0, 4], [0, 0, 4], None]:
            raise ValueError(f"Unexpected Rust channel-control results: {rust[-3:]}")
        active = [[0, 4], [-1024, 0], [-1024, 0]]
        if lean[-3:] != [active, active, [None, [], [-1024, 0]]]:
            raise ValueError(f"Unexpected Lean channel-control results: {lean[-3:]}")


if __name__ == "__main__":
    main()

"""Observe the pinned upstream score example, including frames reached before an error.

Usage: python3 audioeval.py UPSTREAM_GIT_CHECKOUT FIXTURE_ROOT RESULTS_JSON
Each FIXTURE_ROOT/<case>/ contains reference.wav and test.wav. The positional
sample bounds and retained frame indices are zero-based and inclusive.
"""

import argparse
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path


REVISION = "bc70c427edd30b88ae4ff166aed37781fc072e0b"
TAG = "TWOFTAP"


def build_example(source, scratch):
    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"Expected audioeval-rs {REVISION}, received {revision}")

    # Works with the workflow's single-commit detached shallow fetch. Read only
    # committed files, leaving both the supplied checkout and its index intact.
    checkout = scratch / "upstream"
    checkout.mkdir()
    archive = scratch / "source.tar"
    subprocess.run(
        ["git", "-C", source, "archive", "--format=tar", "--output", archive, REVISION],
        check=True,
    )
    with tarfile.open(archive) as committed:
        committed.extractall(checkout, filter="data")
    lib = checkout / "crates/2f/src/lib.rs"
    code = lib.read_text()
    # Each insertion only prints existing upstream state. In particular, a frame
    # is reported after the warm-up continue, where the per-channel MOVs are saved.
    hooks = {
        "        return None;\n    }\n    // PQdataBoundary":
            '        eprintln!("TWOFTAP empty");',
        "    match (start, end) {":
            '    eprintln!("TWOFTAP scan {start:?} {end:?}");',
        "        let first_frame = data_start / HOP_SIZE;":
            '        eprintln!("TWOFTAP effective {data_start} {data_end}");',
        "            for (channel, mov) in frame_movs.iter().enumerate() {":
            '            eprintln!("TWOFTAP retain {processing_frame}");',
        "        if delay >= frame_count {":
            '        eprintln!("TWOFTAP delay {delay}");',
    }
    for anchor, observation in hooks.items():
        if code.count(anchor) != 1:
            raise ValueError(f"Expected exactly one upstream trace site: {anchor!r}")
        code = code.replace(anchor, observation + "\n" + anchor, 1)
    lib.write_text(code)
    target = scratch / "target"
    subprocess.run(
        ["cargo", "build", "--locked", "--target-dir", target,
         "--package", "audioeval-2f", "--example", "score"],
        cwd=checkout,
        check=True,
    )
    return target / "debug/examples/score"


def optional_index(value):
    if value == "None":
        return None
    match = re.fullmatch(r"Some\((\d+)\)", value)
    if not match:
        raise ValueError(f"Unexpected upstream index {value!r}")
    return int(match[1])


def observe(example, case):
    run = subprocess.run(
        [example, case / "reference.wav", case / "test.wav"],
        capture_output=True,
        text=True,
    )
    errors = []
    frames = []
    effective = raw_scan = delay = None
    for line in run.stderr.splitlines():
        if not line.startswith(TAG + " "):
            errors.append(line)
            continue
        _, kind, *values = line.split()
        if kind == "empty":
            raw_scan = [None, None]
        elif kind == "scan":
            raw_scan = [optional_index(value) for value in values]
        elif kind == "effective":
            effective = [int(value) for value in values]
        elif kind == "retain":
            frames.append(int(values[0]))
        elif kind == "delay":
            delay = int(values[0])
        else:
            raise ValueError(f"Unexpected trace at {case.name}: {line}")
    if run.returncode == 0 and not errors:
        status = "ok"
    elif run.returncode == 1 and errors == ["Error: TooFewSamples"]:
        status = "TooFewSamples"
    else:
        raise RuntimeError(f"score example at {case.name}: exit {run.returncode}, {errors}")
    if raw_scan is None:
        raise RuntimeError(f"Missing upstream boundary scan at {case.name}")
    return {
        "bounds": effective,
        "frames": frames,
        "status": status,
        "details": {
            "qualifying_bounds": raw_scan if None not in raw_scan else None,
            "raw_scan": raw_scan,
            "modulation_delay_in_retained_frames": delay,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "fixtures", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = sorted(case for case in args.fixtures.iterdir() if case.is_dir())
    if not cases:
        parser.error("expected fixture directories containing reference.wav and test.wav")
    with tempfile.TemporaryDirectory() as directory:
        example = build_example(args.upstream.resolve(), Path(directory))
        results = {case.name: observe(example, case) for case in cases}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

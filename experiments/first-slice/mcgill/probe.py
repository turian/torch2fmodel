"""Measure the original McGill v1r0 on synthetic stereo PCM16 references."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parent
SIX_PAIRS = HERE.parents[1] / "six-pairs"
sys.path.insert(0, str(SIX_PAIRS))
from alternatives import ARCHIVES, extract


def step_pcm(left_onset, right_onset):
    return b"".join(struct.pack("<hh", 400 * (i >= left_onset), 400 * (i >= right_onset))
                    for i in range(32768))


def run_fixture(tmp, source, shims, name, pcm, expected_bounds, expected_retained):
    wav = tmp / (name + ".wav")
    with wave.open(str(wav), "wb") as writer:
        writer.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    env = dict(os.environ, SLICE_WAV=str(wav),
               SLICE_DRIVER="full" if expected_retained is not None else "boundary")
    run = subprocess.run(["octave", "--quiet", "--no-gui", "--norc", "--path", shims,
                          HERE / "reference.m"], cwd=source, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=180)
    if run.returncode:
        raise RuntimeError(f"{name}: Octave exited {run.returncode}\n{run.stdout[-3000:]}")

    def numbers(pattern):
        matches = re.findall(pattern, run.stdout, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"{name}: expected exactly one {pattern!r}, got {matches}")
        return [int(value) for value in matches[0]]

    bounds = numbers(r"^SLICE_BOUNDS (\d+) (\d+)$")
    row = {"case": name, "samples_per_channel": len(pcm) // 4,
           "wav_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
           "observed_helper_bounds_inclusive": bounds,
           "expected_helper_bounds_inclusive": expected_bounds,
           "matches_prediction": bounds == expected_bounds}
    if expected_retained is None:
        return row

    printed = numbers(r"^PEAQ Data Boundaries: (\d+) \([^)]+\) - (\d+) \([^)]+\)$")
    frames = [int(i) for i in re.findall(r"^Frame: (\d+)$", run.stdout, re.MULTILINE)]
    columns = numbers(r"^SLICE_COLUMNS (\d+) (\d+)$")
    # PQ_Bounds and PQavgMOVB with StartS=0, DelayOverlap=1, EndMin=1024.
    first = printed[0] // 1024
    last = (printed[1] + 1 - 1024) // 1024
    row.update(observed_driver_bounds_inclusive=printed,
               observed_printed_relative_frames=frames,
               observed_pc_columns=columns[0], observed_modulation_columns=columns[1],
               expected_retained_count=expected_retained,
               derived_absolute_retained_frames_inclusive=[first, last],
               derived_filter_preroll_frames=first,
               derived_modulation_skip_within_retained=max(0, 24 - first))
    row["matches_prediction"] &= (printed == bounds and frames == list(range(expected_retained))
                                  and columns == [expected_retained, expected_retained]
                                  and last - first + 1 == expected_retained)
    return row


def main():
    # Prefix 9 extends precisely the eight-sample PCM prefix with one right impulse.
    prefix = struct.pack("<hh", 400, 0) + bytes(4 * 7)
    cases = [
        ("same-block-1504", step_pcm(0, 1504), [1500, 32767], 31),
        ("both-at-1504", step_pcm(1504, 1504), [1500, 32767], 31),
        ("later-block-4096", step_pcm(0, 4096), [0, 32767], 32),
        ("prefix-8", prefix, [0, 4], None),
        ("prefix-9", prefix + struct.pack("<hh", 0, 400), [4, 8], None),
    ]
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        source = extract("mcgill", tmp) / "PQevalAudio"
        shims = tmp / "octave-compat"
        shims.mkdir()
        shutil.copyfile(SIX_PAIRS / "wavread.m", shims / "wavread.m")
        (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
        (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
        rows = []
        for case in cases:
            row = run_fixture(tmp, source, shims, *case)
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    result = {
        "implementation": "McGill PQevalAudio Basic v1r0 with Octave WAV compatibility",
        "archive_sha256": ARCHIVES["mcgill"][0],
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                                text=True).strip(),
        "octave": subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
        "sample_rate_hz": 48000,
        "channels": 2,
        "active_level_pcm16": 400,
        "cases": rows,
    }
    out = Path(os.environ["DEVBOX_OUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, out / "mcgill-first-slice.json")
    if not all(row["matches_prediction"] for row in rows):
        raise SystemExit("A McGill observation differed from the prediction; see the result file.")


if __name__ == "__main__":
    main()

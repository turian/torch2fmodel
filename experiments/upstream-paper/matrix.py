"""Compare independently frozen publication decisions with pinned upstream observations."""
from collections import Counter
import hashlib
from importlib.metadata import version
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave

HERE = Path(__file__).resolve().parent
SIX = HERE.parent / "six-pairs"
sys.path.insert(0, str(SIX))

PAPER = json.loads((HERE / "predictions.json").read_text())
SEABASS = "1e4623ed42d0756f41da81a2193624b6e2e0c225"


def pairs(rows):
    data = [(0, 0)] * PAPER["samples_per_channel"]
    for start, stop, left, right in rows:
        if not 0 <= start < stop <= len(data):
            raise ValueError(rows)
        data[start:stop] = [(left, right)] * (stop - start)
    return data


def save_wav(path, data):
    with wave.open(str(path), "wb") as output:
        output.setparams((2, 2, PAPER["rate"], 0, "NONE", ""))
        output.writeframes(b"".join(struct.pack("<hh", *pair) for pair in data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(fixtures):
    references = {}
    hashes = {}
    for case in PAPER["cases"]:
        name = case["id"]
        segments = case["reference"] if "reference" in case else references[case["reference_like"]]
        references[name] = segments
        ref = pairs(segments)
        # Literal integer windows from the frozen PaperBounds candidate.
        hits = [i for i in range(len(ref) - 4)
                if any(sum(abs(v[ch]) for v in ref[i:i + 5]) > 200 for ch in (0, 1))]
        bounds = [hits[0], hits[-1] + 4] if hits else None
        keep = [k for k in range((len(ref) - 2048) // 1024 + 1)
                if bounds and k * 1024 <= bounds[1] and bounds[0] < k * 1024 + 2048]
        window = case["complete_frames"]
        wanted = list(range(window[0], window[1] + 1)) if window else []
        if bounds != case["bounds"] or keep != wanted:
            raise ValueError(f"Frozen decision disagrees with literal candidate in {name}")
        folder = fixtures / name
        folder.mkdir()
        hashes[name] = {"reference": save_wav(folder / "reference.wav", ref),
                        "test": save_wav(folder / "test.wav", pairs(segments + case.get("test_extra", [])))}
    return hashes


def install_mcgill_observer(tmp):
    from alternatives import extract

    source = extract("mcgill", tmp) / "PQevalAudio"
    driver = (source / "PQevalAudio.m").read_text()
    # Keep the upstream boundary detector, its grid, actual audio reads, ear updates,
    # and precursor store. Emit frame indices only after the actual store has run.
    hooks = {"function PQevalAudio (": "function PQboundsObservation (",
             "PQframeMOV (i, MOVI);": "PQframeMOV (i, MOVI); fprintf('STORED %d\\n', is/Nadv-1);",
             "% Time average of the MOV values": "return;\n% Time average of the MOV values"}
    for old, new in hooks.items():
        if driver.count(old) != 1:
            raise ValueError(f"Unrecognized McGill source at {old}")
        driver = driver.replace(old, new)
    shims = tmp / "shims"
    shims.mkdir()
    (shims / "PQboundsObservation.m").write_text(driver)
    shutil.copyfile(SIX / "wavread.m", shims / "wavread.m")
    (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
    (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
    return source, shims


def observe_mcgill(source, shims, folder, name=None):
    """Observe one pair. name identifies the recording when the folder name does not."""
    command = ["octave", "--quiet", "--no-gui", "--norc", "--path", str(shims), "--eval",
               "PQboundsObservation(getenv('REF'),getenv('TEST'));"]
    start = time.monotonic()
    try:
        p = subprocess.run(command, cwd=source, env=dict(os.environ, REF=str(folder / "reference.wav"),
                           TEST=str(folder / "test.wav")), capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as error:
        error.add_note(f"McGill Octave timed out on {name or folder.name} after {time.monotonic() - start:.1f}s")
        raise
    if p.returncode:
        raise RuntimeError(f"{folder.name}: {p.stderr[-2000:]}")
    bounds = re.findall(r"^PEAQ Data Boundaries: (\d+) \([^)]+\) - (\d+) ", p.stdout, re.M)
    if len(bounds) != 1:
        raise ValueError(f"Missing McGill sample bounds for {folder.name}")
    limits = list(map(int, bounds[0]))
    frames = list(map(int, re.findall(r"^STORED (\d+)$", p.stdout, re.M)))
    return {"bounds": limits, "frames": frames, "status": "observed",
            "details": {"no_hit_sentinel": limits == [0, 0]}}


def run_mcgill(tmp, fixtures):
    source, shims = install_mcgill_observer(tmp)
    out = {}
    for case in PAPER["cases"]:
        name = case["id"]
        out[name] = observe_mcgill(source, shims, fixtures / name)
    return out


def read_wav(path):
    import numpy as np
    with wave.open(str(path), "rb") as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2).T
    return samples.astype(np.float64) / 32768.0


def run_python(fixtures):
    import contextlib
    import io
    import numpy as np
    from PyEvalAudio import PEAQ
    from PyEvalAudio.main import crop_multiple
    from seabass.core.features.spectral import stft
    from seabass.core.model_output_variables import PeaqModelOutputVariables

    py = {}
    bass = {}
    with contextlib.redirect_stdout(io.StringIO()):
        model = PEAQ(mode="basic", Amax=1, verbose=True)
    for case in PAPER["cases"]:
        name = case["id"]
        folder = fixtures / name
        ref, test = (read_wav(folder / x) for x in ("reference.wav", "test.wav"))
        # PyEvalAudio's 2f path calls this same helper and crops precomputed FFT
        # arrays with crop_multiple. Feed absolute indices to that actual slice.
        try:
            with contextlib.redirect_stdout(io.StringIO()) as note:
                first, last = model.get_dataBoundary(x_T=test, x_R=ref)
        except IndexError as err:
            py[name] = {"bounds": None, "frames": None, "status": "IndexError",
                        "details": {"message": str(err)}}
        else:
            m = re.search(r"PEAQ data boundaries: (\d+) - (\d+)", note.getvalue())
            if not m:
                raise ValueError("Missing PyEvalAudio printed sample bounds")
            n = model.apply_waveformToStft(ref).shape[-1]
            frames, = crop_multiple(np.arange(n), start_idx=first, end_idx=last)
            py[name] = {"bounds": list(map(int, m.groups())), "frames": frames.tolist(),
                        "status": "observed", "details": {"returned_frame_limits": [int(first), int(last)],
                                                           "available_fft_columns": n}}
        # Seabass exposes frame bounds and the actual sliced FFT, but keeps
        # sample offsets inside its compiled helper. The array API scales in place.
        try:
            mov = PeaqModelOutputVariables(test.copy(), ref.copy())
        except ValueError as err:
            if str(err) != "Could not find a bound for the reference signal.":
                raise
            bass[name] = {"bounds": None, "frames": None, "status": "no-bound ValueError",
                          "details": {"message": str(err)}}
        else:
            spectrum = stft(mov.ref_signal)
            frames = np.arange(spectrum.shape[-1])[mov.frame_start:mov.frame_end]
            if not np.array_equal(mov.ref_stft, spectrum[..., frames]):
                raise ValueError(f"Seabass cropped spectrum mismatch for {name}")
            bass[name] = {"bounds": None, "frames": frames.tolist(), "status": "observed",
                          "details": {"sample_bounds": "not returned",
                                      "returned_half_open_slice": [mov.frame_start, mov.frame_end],
                                      "available_fft_columns": spectrum.shape[-1]}}
    return py, bass


def compare(case, row):
    expected = case["bounds"]
    observed = row["bounds"]
    no_hit = (row["details"].get("no_hit_sentinel") or row["details"].get("raw_scan") == [None, None]
              or row["status"] == "no-bound ValueError")
    if no_hit:
        bounds_verdict = "absent as predicted" if expected is None else "missed an active reference"
    elif observed is None:
        bounds_verdict = "sample endpoints unavailable"
    else:
        bounds_verdict = "match" if observed == expected else "different endpoints"

    result = {"sample_bounds": bounds_verdict}
    frames = row["frames"]
    if frames is None:
        result["frame_grid"] = "no frame selection returned"
        return result
    stop = (PAPER["samples_per_channel"] - 2048) // 1024
    complete = [k for k in frames if 0 <= k <= stop]
    window = case["complete_frames"]
    wanted = list(range(window[0], window[1] + 1)) if window else []
    observed_counts, expected_counts = Counter(complete), Counter(wanted)
    result["missing_complete"] = sorted((expected_counts - observed_counts).elements())
    result["extra_complete"] = sorted((observed_counts - expected_counts).elements())
    result["outside_complete_grid"] = [k for k in frames if k < 0 or k > stop]
    if complete != wanted:
        result["frame_grid"] = "different complete frames"
        for position, (expected_frame, observed_frame) in enumerate(zip_longest(wanted, complete)):
            if expected_frame != observed_frame:
                result["first_complete_difference"] = dict(position=position, expected=expected_frame,
                                                           observed=observed_frame)
                break
    elif result["outside_complete_grid"]:
        result["frame_grid"] = "complete frames match; extra finite-file candidate"
    else:
        result["frame_grid"] = "match"
    return result


def main():
    from alternatives import ARCHIVES
    from compare import MANIFEST

    engines = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    pins = {"rust": MANIFEST["revisions"]["audioeval-rs"], "py": MANIFEST["revisions"]["PyEvalAudio"],
            "seabass": SEABASS}
    for name, pin in pins.items():
        if subprocess.check_output(["git", "-C", engines / name, "rev-parse", "HEAD"], text=True).strip() != pin:
            raise ValueError(f"Unexpected {name} revision")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        fixtures = tmp / "wavs"
        fixtures.mkdir()
        hashes = stage(fixtures)
        mcgill = run_mcgill(tmp, fixtures)
        sys.path[:0] = [str(engines / "py/Installation"), str(engines / "seabass/src")]
        py, bass = run_python(fixtures)
        rust_out = tmp / "rust.json"
        subprocess.run([sys.executable, HERE / "audioeval.py", engines / "rust", fixtures, rust_out], check=True)
        rows = {"McGill": mcgill, "audioeval-rs": json.loads(rust_out.read_text()),
                "PyEvalAudio": py, "Seabass": bass}
        # A broken adapter that observes no frames must never pass as a measurement.
        complete_control = list(range((PAPER["samples_per_channel"] - 2048) // 1024 + 1))
        with_padded_end = complete_control + [len(complete_control)]
        for engine, results in rows.items():
            if (set(results) != set(hashes) or results["continuous"]["frames"] not in (complete_control, with_padded_end)
                    or not results["tail"]["frames"] or results["tail"]["frames"][0] <= 0):
                raise ValueError(f"Incomplete matrix or failed active control for {engine}")
        report = {"paper": PAPER["publication_freeze"], "pins": pins,
                  "mcgill_archive_sha256": ARCHIVES["mcgill"][0], "fixtures_sha256": hashes,
                  "runtime": {"python": sys.version.split()[0],
                              "octave": subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
                              "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
                              **{pkg: version(pkg) for pkg in ("numpy", "scipy", "numba")}},
                  "observed": rows, "comparison": {
                      engine: {c["id"]: compare(c, results[c["id"]]) for c in PAPER["cases"]}
                      for engine, results in rows.items()}}
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("UPSTREAM_PAPER_RESULT " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

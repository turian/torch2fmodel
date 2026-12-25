"""Run two pinned upstream scorers on the same six normalized stereo PCM16 pairs."""
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["DEVBOX_DATA_DIR"])
OUT = Path(os.environ["DEVBOX_OUT_DIR"])
MANIFEST = json.loads((HERE / "inputs.json").read_text())


def record(**fields):
    line = json.dumps(fields, allow_nan=False)
    print(line, flush=True)
    with (OUT / "results.jsonl").open("a") as f:
        f.write(line + "\n")


def pcm(name, audio_root=DATA):
    with wave.open(str(audio_root / name), "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels(), f.getcomptype()) != (48000, 2, 2, "NONE"):
            raise ValueError(name)
        return f.readframes(f.getnframes())


def score_matches(case, value):
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite score for {case['test']}: {value}")
    # Compare the exact binary64 result with the exact published decimal.
    delta = abs(Fraction(value) - Fraction(case["target"]))
    match = value == 100 if case["reference"] == case["test"] else delta <= Fraction("0.0005")
    return match, delta < Fraction("0.001")


def score(engine, case, value, **extra):
    match, upstream = score_matches(case, value)
    record(engine=engine, **case, score=value, difference=value-float(case["target"]),
           matches_reference=match, within_upstream_rust_tolerance=upstream, **extra)


def pyeval():
    import numpy as np
    from PyEvalAudio import PEAQ

    # Match the upstream SASSEC notebook: normalized float32, channels first, original sample rate.
    def read(name):
        return (np.frombuffer(pcm(name), dtype="<i2").reshape(-1, 2).T.astype(np.float32) / 32768)
    model = PEAQ(mode="basic", Amax=1, verbose=False)
    for case in MANIFEST["cases"]:
        value = model.compute_2fmodel_from_waveform(x_T=read(case["test"]), x_R=read(case["reference"]))
        score("PyEvalAudio", case, float(value))


def run_python(tmp):
    envdir = tmp / "venv"
    python = str(envdir / "bin/python")
    subprocess.run(["uv", "venv", "--python", "/usr/bin/python3", str(envdir)], check=True)
    subprocess.run(["uv", "pip", "install", "--only-binary", ":all:", "--python", python,
                    "--require-hashes", "-r", str(HERE / "requirements.lock")], check=True)
    env = dict(os.environ, PYTHONPATH=str(DATA / "PyEvalAudio/Installation"), MPLBACKEND="Agg")
    subprocess.run([python, str(HERE / "compare.py"), "pyeval"], check=True, env=env)


def run_rust(tmp, cases=None, audio_root=DATA):
    if cases is None:
        cases = MANIFEST["cases"]
    if not shutil.which("cargo") or not shutil.which("rustc"):
        raise FileNotFoundError("cargo or rustc unavailable on devbox")
    for tool in ["cargo", "rustc"]:
        subprocess.run([tool, "--version"], check=True)
    project = tmp / "rust"
    project.mkdir()
    for name in ["Cargo.toml", "Cargo.lock", "score-pcm.rs"]:
        shutil.copyfile(HERE / name, project / name)
    (project / "upstream").symlink_to(DATA / "audioeval-rs/crates/2f/src", target_is_directory=True)
    config = project / ".cargo"
    config.mkdir()
    (config / "config.toml").write_text(
        '[source.crates-io]\nreplace-with = "vendor"\n[source.vendor]\ndirectory = '
        + json.dumps(str(DATA / "vendor")) + "\n")
    subprocess.run(["cargo", "build", "--locked", "--offline", "--release"], cwd=project, check=True)
    raw_files = {}
    for name in sorted({c[k] for c in cases for k in ("reference", "test")}):
        raw = tmp / f"{len(raw_files)}.pcm"
        raw.write_bytes(pcm(name, audio_root))
        raw_files[name] = raw
    for case in cases:
        args = [project / "target/release/score-pcm", raw_files[case["reference"]], raw_files[case["test"]]]
        value, raw, mod, adb = map(float, subprocess.check_output(args, text=True).split())
        score("audioeval-rs", case, value, raw=raw, avg_mod_diff1=mod, adb=adb)


def revision(command):
    """Return a tool's answer about the running code, or None where it cannot say."""
    try:
        return subprocess.check_output(command, cwd=HERE, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize(engines):
    rows = [json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines()]
    summary = {}
    for name in engines:
        scored = [r for r in rows if r.get("engine") == name and "score" in r]
        summary[name] = {"cases": len(MANIFEST["cases"]), "attempted": len(scored),
                         "matched": sum(r["matches_reference"] for r in scored)}
    return summary


def main():
    # Empty a reused output directory first, so a failed hash check leaves no earlier result.
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.jsonl").write_text("")
    engines = [("audioeval-rs", run_rust), ("PyEvalAudio", run_python)]
    # Each engine's sources live in a directory of its name. An absent directory was never staged.
    unstaged = {name for name, _ in engines if not (DATA / name).is_dir()}
    for name, expected in MANIFEST["sha256"].items():
        if name.split("/")[0] in unstaged:
            continue
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"input hash mismatch: {name}")
    record(revisions=MANIFEST["revisions"], project_revision=revision(["git", "rev-parse", "HEAD"]),
           python=platform.python_version(), platform=platform.platform(),
           rustc=revision(["rustc", "--version"]), cargo=revision(["cargo", "--version"]))
    failed = False
    with tempfile.TemporaryDirectory() as td:
        for name, run in engines:
            if name in unstaged:
                record(engine=name, status="NOT_STAGED", detail=f"no {name} directory in DEVBOX_DATA_DIR")
                failed = True
                continue
            try:
                run(Path(td))
            except FileNotFoundError as e:
                record(engine=name, status="BLOCKED", detail=str(e))
                failed = True
            except (OSError, subprocess.CalledProcessError, ValueError) as e:
                record(engine=name, status="ERROR", detail=str(e))
                failed = True
    record(summary=summarize([name for name, _ in engines]))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["pyeval"]:
        pyeval()
    else:
        main()

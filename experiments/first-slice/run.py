"""Run the pinned first-slice checks and retain independent receipts on devbox."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ["DEVBOX_OUT_DIR"])
CARGO = ["cargo", "test", "--offline", "--locked"]
LEAN = HERE / "lean/PcmBounds.lean"
LOCK = HERE.parent / "torchlean/requirements.lock"


def stage(name, command, *, cwd=ROOT, env=None, expected_code=0, expected_text=None):
    try:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                timeout=1200, check=False)
        output = result.stdout
        code = result.returncode
        ok = code == expected_code and (expected_text is None or expected_text in output)
    except (OSError, subprocess.TimeoutExpired) as error:
        output, code, ok = str(error), None, False
    (OUT / (name + ".log")).write_text(output)
    row = {"stage": name, "passed": ok, "exit": code, "expected_exit": expected_code}
    with (OUT / "first-slice.jsonl").open("a") as receipt:
        print(json.dumps(row), file=receipt)
    print(json.dumps(row), flush=True)
    if not ok:
        print(output[-2500:], flush=True)
    return ok


def rust_mutant(work, name, before, after, test):
    crate = work / name
    shutil.copytree(HERE / "rust", crate, ignore=shutil.ignore_patterns("target"))
    source = crate / "src/lib.rs"
    body = source.read_text()
    if body.count(before) != 1:
        raise ValueError(f"Expected one source location for {name}")
    source.write_text(body.replace(before, after))
    return stage(name, [*CARGO, "--test", "starts", test, "--", "--exact"], cwd=crate,
                 expected_code=101, expected_text=f"test {test} ... FAILED")


def formal_checks(work):
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"))
    return [
        stage("lean-version", ["lean", "--version"], expected_text="4.36.0"),
        stage("pcm-bounds", ["lean", "-DwarningAsError=true", LEAN]),
        stage("rust-version", ["rustc", "--version"]),
        stage("rust-boundaries", [*CARGO, "--manifest-path", HERE / "rust/Cargo.toml"], env=env),
        rust_mutant(work, "threshold-mutant", "    sum > THRESHOLD\n", "    sum >= THRESHOLD\n",
                    "strict_threshold_and_widened_magnitude"),
        rust_mutant(work, "stride-mutant", "const STRIDE: usize = BLOCK - (WINDOW - 1);",
                    "const STRIDE: usize = BLOCK;",
                    "four_sample_overlap_preserves_the_only_qualifying_window"),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "first-slice.jsonl").write_text("")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        results = [] if sys.argv[1:] == ["--torch-only"] else formal_checks(work)
        venv = work / "torch-venv"
        python = venv / "bin/python"
        ready = stage("venv", ["uv", "venv", "--python", "/usr/bin/python3", venv])
        if ready:
            ready = stage("torch-install", ["uv", "pip", "install", "--python", python,
                          "--only-binary", ":all:", "--require-hashes", "-r", LOCK])
        if ready:
            ready = stage("torch-smoke", [python, HERE / "torch_smoke.py"],
                          env=dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=""))
        return 0 if ready and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

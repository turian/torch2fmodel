"""Run the pinned first-slice checks and retain independent receipts on CI or devbox."""

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ["DEVBOX_OUT_DIR"]) if os.environ.get("DEVBOX_OUT_DIR") else None
CARGO = ["cargo", "test", "--offline", "--locked"]
LEAN = HERE / "lean/PcmBounds.lean"
PAPER = ROOT / "research/publications-only"
LOCK = HERE.parent / "torchlean/requirements.lock"


def stage(name, command, *, cwd=ROOT, env=None, expected_code=0, expected_text=None):
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                timeout=1200, check=False)
        output = result.stdout
        code = result.returncode
        markers = [expected_text] if isinstance(expected_text, str) else (expected_text or ())
        ok = code == expected_code and all(marker in output for marker in markers)
    except (OSError, subprocess.TimeoutExpired) as error:
        output, code, ok = str(error), None, False
    row = {"stage": name, "passed": ok, "exit": code, "expected_exit": expected_code,
           "elapsed_seconds": round(time.monotonic() - started, 3)}
    if OUT is not None:
        (OUT / (name + ".log")).write_text(output)
        with (OUT / "first-slice.jsonl").open("a") as receipt:
            print(json.dumps(row), file=receipt)
    print(json.dumps(row), flush=True)
    if not ok:
        if name in {"pcm-bounds", "paper-features"} and os.environ.get("GITHUB_ACTIONS") == "true":
            # Surface the kernel's first diagnostics on the check itself.
            diagnostic = output[:10000].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error title=Lean check {name}::{diagnostic}", flush=True)
        print(output[-2500:], flush=True)
    elif name in {"torch-smoke", "torch-reducers"} or os.environ.get("GITHUB_ACTIONS") == "true":
        print(output.rstrip(), flush=True)
    return ok


def rust_mutant(work, name, before, after, test, *, suite="starts", witness=None):
    crate = work / name
    shutil.copytree(HERE / "rust", crate, ignore=shutil.ignore_patterns("target"))
    source = crate / "src/lib.rs"
    body = source.read_text()
    if body.count(before) != 1:
        raise ValueError(f"Expected one source location for {name}")
    source.write_text(body.replace(before, after))
    markers = [f"test {test} ... FAILED"]
    if witness is not None:
        markers.append(witness)
    return stage(name, [*CARGO, "--test", suite, test, "--", "--exact"], cwd=crate,
                 expected_code=101, expected_text=markers)


def matched_mutations(work):
    scalar = "scalar_matches_integer_sum"
    scanner = "borrowed_onset_matches_independent_windows_and_frames"
    cases = [
        ("matched-threshold", "    sum > THRESHOLD\n", "    sum >= THRESHOLD\n", scalar,
         "tuple=[-40, 40, -40, 40, -40]"),
        ("matched-narrow-abs",
         "    let wide = sample as i32;\n    if wide < 0 { -wide } else { wide }",
         "    i32::from(sample.wrapping_abs())", scalar, "tuple=[-32768, 0, 0, 0, 0]"),
        ("matched-skipped-window", "        i += 1;\n    }\n    Ok(None)",
         "        i += 2;\n    }\n    Ok(None)", scanner, "case=only-start-1"),
        ("matched-ignore-right", "full_window_hit(left, i) || full_window_hit(right, i)",
         "full_window_hit(left, i)", scanner, "case=right-only-start-0"),
    ]
    results = [rust_mutant(work, name, before, after, test, suite="differential", witness=witness)
               for name, before, after, test, witness in cases]
    # Revert the threshold edit and recheck the same test with its existing Cargo target.
    threshold_crate = work / "matched-threshold"
    shutil.copyfile(HERE / "rust/src/lib.rs", threshold_crate / "src/lib.rs")
    results.append(stage("matched-threshold-restored",
                         [*CARGO, "--test", "differential", scalar, "--", "--exact"],
                         cwd=threshold_crate, expected_text=f"test {scalar} ... ok"))
    return results


def formal_checks(work):
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"))
    return [
        stage("lean-version", ["lean", "--version"], expected_text="4.36.0"),
        stage("pcm-bounds", ["lean", "-DwarningAsError=true", LEAN]),
        stage("paper-bounds", ["lean", "-DwarningAsError=true", f"--root={PAPER}",
                               "-o", work / "PaperBounds.olean", PAPER / "PaperBounds.lean"]),
        stage("paper-upper-endpoint", ["lean", "-DwarningAsError=true", PAPER / "UpperEndpoint.lean"],
              env=dict(os.environ, LEAN_PATH=str(work))),
        stage("paper-frame-policy", ["lean", "-DwarningAsError=true", PAPER / "PaperFramePolicy.lean"],
              env=dict(os.environ, LEAN_PATH=str(work))),
        stage("paper-spectrum", ["lean", "-DwarningAsError=true", PAPER / "PaperSpectrum.lean"]),
        stage("rust-version", ["rustc", "--version"]),
        stage("rust-boundaries", [*CARGO, "--manifest-path", HERE / "rust/Cargo.toml",
                                  "--", "--show-output"], env=env),
        rust_mutant(work, "threshold-mutant", "    sum > THRESHOLD\n", "    sum >= THRESHOLD\n",
                    "strict_threshold_and_widened_magnitude"),
        rust_mutant(work, "stride-mutant", "const STRIDE: usize = BLOCK - (WINDOW - 1);",
                    "const STRIDE: usize = BLOCK;",
                    "four_sample_overlap_preserves_the_only_qualifying_window"),
        rust_mutant(work, "frame-hop-mutant",
                    "let frame = if hop == 0 { 0 } else { hop - 1 };", "let frame = hop;",
                    "distinguish_the_first_loud_sample_from_the_first_qualifying_window",
                    suite="differential", witness="the isolated impulse must retain the preceding frame"),
        *matched_mutations(work),
        stage("paper-features", ["lean", "-DwarningAsError=true",
                                 ROOT / "research/publications-only/PaperFeatures.lean"]),
    ]


def run_torch(python):
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="")
    return (stage("torch-smoke", [python, HERE / "torch_smoke.py"], env=env)
            and stage("torch-reducers", [python, ROOT / "research/upstream-mov-reductions/replay_torch.py"],
                      env=env))


def main():
    torch_only = sys.argv[1:] == ["--torch-only"]
    if os.environ.get("GITHUB_ACTIONS") == "true":
        if torch_only:
            return 0 if run_torch(sys.executable) else 1
        if sys.argv[1:] == ["--formal-only"]:
            with tempfile.TemporaryDirectory() as directory:
                return 0 if all(formal_checks(Path(directory))) else 1
    data_dir = os.environ.get("DEVBOX_DATA_DIR")
    # Plain jobs get the controller's checkout and scratch paths, without transfer directories.
    if OUT is None or not data_dir:
        plain_worker = (sys.platform == "linux" and Path.cwd() == ROOT == Path("/home/agent/src")
                        and os.environ.get("TMPDIR") == "/home/agent/tmp")
        if not (torch_only and plain_worker and OUT is None and not data_dir):
            raise SystemExit("The standalone Torch smoke needs a devbox worker.")
    if OUT is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "first-slice.jsonl").write_text("")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        results = [] if torch_only else formal_checks(work)
        venv = work / "torch-venv"
        python = venv / "bin/python"
        ready = stage("venv", ["uv", "venv", "--python", "/usr/bin/python3", venv])
        if ready:
            ready = stage("torch-install", ["uv", "pip", "install", "--python", python,
                          "--only-binary", ":all:", "--require-hashes", "-r", LOCK])
        if ready:
            ready = run_torch(python)
        return 0 if ready and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

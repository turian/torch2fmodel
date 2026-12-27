# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Run the persistent Octave + Hypothesis differential fuzz suite on Modal CPU.

Stages torch2fmodel/ from --scorer-commit and experiments/octave-fuzz/ from
--harness-commit (or the local checkout with --local-harness) into an ephemeral
Modal ubuntu:24.04 CPU sandbox (8 vCPU, 16 GiB RAM, GNU Octave 8.4.0, ffmpeg 6.1.1).
Runs off PR CI; dry-runs staging unless --run is supplied.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = "experiments/octave-fuzz"
BASE_IMAGE = (
    "ubuntu:24.04@sha256:"
    "b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18"
)
APT_PACKAGES = (
    "octave=8.4.0-1build5",
    "ffmpeg=7:6.1.1-3ubuntu5",
    "python3",
    "python3-pip",
    "curl",
    "ca-certificates",
)
PIP_PACKAGES = ("torch==2.13.0+cpu", "hypothesis==6.177.1", "numpy==2.5.5")
# Install only the wheels whose hashes requirements.lock names.
PIP_COMMAND = (
    "pip3 install --break-system-packages --no-cache-dir "
    "--require-hashes --no-deps --only-binary=:all: "
    "--extra-index-url https://download.pytorch.org/whl/cpu "
    "-r /tmp/octave-fuzz/requirements.lock"
)
DEFAULT_CPU = 8
DEFAULT_MEMORY_MIB = 16384
DEFAULT_TIMEOUT_SECONDS = 900
# The most one run may request from the metered sandbox.
MAX_CPU = DEFAULT_CPU
MAX_MEMORY_MIB = DEFAULT_MEMORY_MIB
MAX_TIMEOUT_SECONDS = 3600


def bounded(maximum: int):
    def parse(text: str) -> int:
        value = int(text)
        if not 1 <= value <= maximum:
            raise argparse.ArgumentTypeError(f"must be between 1 and {maximum}, got {value}")
        return value

    return parse


def resolve_commit(revision: str, repo_root: Path = ROOT) -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Cannot resolve commit {revision!r}")
    return sha


def stage_inputs(
    directory: Path,
    *,
    scorer_commit: str,
    harness_commit: str | None,
    local_harness: bool,
    repo_root: Path = ROOT,
) -> None:
    scorer_dir = directory / "scorer"
    harness_dir = directory / "harness"
    scorer_dir.mkdir(parents=True, exist_ok=True)
    harness_dir.mkdir(parents=True, exist_ok=True)

    scorer_archive = subprocess.run(
        ["git", "archive", "--format=tar", scorer_commit, "torch2fmodel"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["tar", "xf", "-", "-C", str(scorer_dir)], input=scorer_archive, check=True)

    if local_harness:
        shutil.copytree(repo_root / HARNESS_DIR, harness_dir / HARNESS_DIR)
    else:
        assert harness_commit is not None
        harness_archive = subprocess.run(
            ["git", "archive", "--format=tar", harness_commit, HARNESS_DIR],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(harness_dir)], input=harness_archive, check=True)


def build_driver_args(args: argparse.Namespace, scorer_commit: str) -> list[str]:
    driver_args = [
        "--scorer-dir",
        "/inputs/scorer",
        "--scorer-commit",
        scorer_commit,
        "--mode",
        args.mode,
        "--examples",
        str(args.examples),
        "--seed",
        str(args.seed),
    ]
    if args.no_shrink:
        driver_args.append("--no-shrink")
    return driver_args


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_modal(args: argparse.Namespace, directory: Path, scorer_commit: str) -> int:
    import modal

    image = (
        modal.Image.from_registry(BASE_IMAGE, add_python=None)
        .apt_install(*APT_PACKAGES)
        .add_local_file(
            directory / "harness" / HARNESS_DIR / "requirements.lock",
            "/tmp/octave-fuzz/requirements.lock",
            copy=True,
        )
        .run_commands(PIP_COMMAND)
        .add_local_dir(directory, remote_path="/inputs")
    )
    app = modal.App("torch2fmodel-octave-fuzz")
    started, start_iso = time.time(), utc_now()
    status = None
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create(
            "sleep",
            str(args.timeout),
            app=app,
            image=image,
            cpu=(args.cpu, args.cpu),  # A single number is a request without an upper limit.
            memory=(args.memory, args.memory),
            timeout=args.timeout,
        )
        try:
            print(
                f"app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} "
                f"base={BASE_IMAGE} cpu={args.cpu} memory={args.memory} "
                f"scorer={scorer_commit} mode={args.mode} examples={args.examples} seed={args.seed}",
                flush=True,
            )
            driver_args = build_driver_args(args, scorer_commit)
            proc = sandbox.exec(
                "env",
                "OMP_NUM_THREADS=1",
                "MKL_NUM_THREADS=1",
                "OPENBLAS_NUM_THREADS=1",
                "python3",
                "-u",
                f"/inputs/harness/{HARNESS_DIR}/fuzz_driver.py",
                *driver_args,
                workdir="/tmp",
            )
            for line in proc.stdout:
                print(line, end="", flush=True)
            for line in proc.stderr:
                print(line, end="", flush=True)
            status = proc.wait()
        finally:
            sandbox.terminate()
            print(
                f"LEDGER platform=modal app={app.app_id} sandbox={sandbox.object_id} "
                f"cpu={args.cpu} memory={args.memory} start={start_iso} exit={status} "
                f"wall_seconds={time.time() - started:.1f}",
                flush=True,
            )
    return int(status if status is not None else 1)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer-commit", default="HEAD",
                        help="Git revision that supplies torch2fmodel/ (default: HEAD)")
    parser.add_argument("--harness-commit", default="HEAD",
                        help="Git revision that supplies experiments/octave-fuzz/ (default: HEAD)")
    parser.add_argument("--local-harness", action="store_true",
                        help="Stage experiments/octave-fuzz/ from the working tree instead of git")
    parser.add_argument("--mode", choices=("all", "warnings", "state-leakage", "planted-controls", "hunt"),
                        default="all")
    parser.add_argument("--examples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260417)
    parser.add_argument("--no-shrink", action="store_true")
    parser.add_argument("--cpu", type=bounded(MAX_CPU), default=DEFAULT_CPU)
    parser.add_argument("--memory", type=bounded(MAX_MEMORY_MIB), default=DEFAULT_MEMORY_MIB)
    parser.add_argument("--timeout", type=bounded(MAX_TIMEOUT_SECONDS), default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--run", action="store_true",
                        help="Allocate the metered Modal CPU sandbox after staging")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    scorer_commit = resolve_commit(args.scorer_commit)
    harness_commit = None if args.local_harness else resolve_commit(args.harness_commit)
    with tempfile.TemporaryDirectory(prefix="modal-octave-fuzz-") as tmp:
        directory = Path(tmp)
        stage_inputs(
            directory,
            scorer_commit=scorer_commit,
            harness_commit=harness_commit,
            local_harness=args.local_harness,
        )
        harness_label = "local-working-tree" if args.local_harness else harness_commit
        print(
            f"Staged scorer={scorer_commit} harness={harness_label} "
            f"mode={args.mode} examples={args.examples} seed={args.seed}",
            flush=True,
        )
        if args.run:
            return run_modal(args, directory, scorer_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

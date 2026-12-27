# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Replay a digest-pinned release wheel in one ephemeral five-minute CUDA sandbox."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib


IMAGE_PROFILES = {
    "cu126": {
        "image": "pytorch/pytorch@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4",
        "torch": "2.13.0+cu126",
        "cuda": "12.6",
    },
    "cu130": {
        "image": "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44",
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
    },
}
IMAGE = IMAGE_PROFILES["cu126"]["image"]
DEFAULT_GPU = "A100-40GB"
GPU_SPECS = {
    "T4": {"cc": "7.5", "default_profile": "cu126", "min_profile": "cu126"},
    "A10": {"cc": "8.6", "default_profile": "cu126", "min_profile": "cu126"},
    "A100-40GB": {"cc": "8.0", "default_profile": "cu126", "min_profile": "cu126"},
    "L40S": {"cc": "8.9", "default_profile": "cu126", "min_profile": "cu126"},
    "H200": {"cc": "9.0", "default_profile": "cu126", "min_profile": "cu126"},
    "H100!": {"cc": "9.0", "default_profile": "cu126", "min_profile": "cu126"},
    "B200": {"cc": "10.0", "default_profile": "cu130", "min_profile": "cu130"},
    "B300": {"cc": "10.3", "default_profile": "cu130", "min_profile": "cu130"},
    "RTX-PRO-6000": {"cc": "12.0", "default_profile": "cu130", "min_profile": "cu130"},
}
# The rows of verify2fmodel's scripts/gpu-matrix.yaml. A release needs every required row.
REQUIRED_GPUS = ("T4", "A10", "A100-40GB", "L40S", "H200", "B200", "RTX-PRO-6000")
ADVISORY_GPUS = ("B300",)
HARNESSES = ["pyproject.toml", "experiments/cuda", "experiments/batch", "experiments/first-slice",
             "experiments/six-pairs", "experiments/original-mcgill-182",
             "experiments/frozen-challenge", "experiments/mcgill-reference"]


def resolve_runtime(gpu=DEFAULT_GPU, image_profile=None):
    """Resolve a Modal GPU SKU and optional image profile to pinned container parameters."""
    if gpu not in GPU_SPECS:
        raise ValueError(f"Unsupported GPU {gpu!r}; expected one of {', '.join(GPU_SPECS)}")
    spec = GPU_SPECS[gpu]
    profile_name = spec["default_profile"] if image_profile is None else image_profile
    if profile_name not in IMAGE_PROFILES:
        raise ValueError(f"Unsupported image profile {profile_name!r}; expected one of {', '.join(IMAGE_PROFILES)}")
    if spec["min_profile"] == "cu130" and profile_name != "cu130":
        raise ValueError(f"Blackwell GPU {gpu} (cc {spec['cc']}) requires image profile 'cu130', not {profile_name!r}")
    profile = IMAGE_PROFILES[profile_name]
    return {
        "gpu": gpu,
        "expected_cc": spec["cc"],
        "image_profile": profile_name,
        "image": profile["image"],
        "torch": profile["torch"],
        "cuda": profile["cuda"],
    }


def build_worker_args(args, runtime):
    """Build the positional and option arguments passed to experiments/cuda/check_wheel.py."""
    worker_args = [
        f"/inputs/{args.wheel.name}",
        args.sha256,
        args.commit,
        "--gpu",
        runtime["gpu"],
        "--expected-cc",
        runtime["expected_cc"],
        "--image-profile",
        runtime["image_profile"],
    ]
    if args.diagnose_frozen:
        worker_args.append("--diagnose-frozen")
    if args.diagnose_decisions:
        worker_args.append("--diagnose-decisions")
    return worker_args


def prepare(args, directory):
    runtime = resolve_runtime(getattr(args, "gpu", DEFAULT_GPU), getattr(args, "image_profile", None))
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        raise ValueError("Supply the full qualification commit")
    # Both the launcher and isolated worker use the selected revision, even for a historical replay.
    harness = directory / "harness.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(harness), args.commit, *HARNESSES],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    with tarfile.open(harness) as archive:
        version = tomllib.load(archive.extractfile("pyproject.toml"))["project"]["version"]
        native = "experiments/frozen-challenge/native.py"
        challenge = archive.extractfile(native).read() if native in archive.getnames() else b""
    # Qualification needs a challenge that runs on the GPU. Diagnostics do not run native.py.
    diagnostic = getattr(args, "diagnose_frozen", False) or getattr(args, "diagnose_decisions", False)
    if not diagnostic and not (b'"--device"' in challenge and b"FROZEN_BATCH_PASS" in challenge):
        raise ValueError("Selected revision lacks the CUDA-capable frozen challenge")
    wheel = f"torch2fmodel-{version}-py3-none-any.whl"
    if args.wheel.name != wheel or not re.fullmatch("[0-9a-f]{64}", args.sha256):
        raise ValueError(f"Supply {wheel} and its expected build SHA-256")
    staged = directory / wheel
    shutil.copyfile(args.wheel, staged)
    if hashlib.sha256(staged.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("Wheel SHA-256 differs from the build receipt")
    return runtime


def measure(args, directory, runtime=None):
    import modal

    if runtime is None:
        runtime = resolve_runtime(getattr(args, "gpu", DEFAULT_GPU), getattr(args, "image_profile", None))
    image = modal.Image.from_registry(runtime["image"]).add_local_dir(directory, remote_path="/inputs")
    app = modal.App("torch2fmodel-release-cuda")
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", "300", app=app, image=image, gpu=runtime["gpu"],
                                       cpu=(2, 2), memory=(16384, 16384), timeout=300)
        try:
            print(f"app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} "
                  f"gpu={runtime['gpu']} expected_cc={runtime['expected_cc']} "
                  f"image_profile={runtime['image_profile']} image={runtime['image']} commit={args.commit}",
                  flush=True)
            # Extract the reviewed project metadata, harnesses and frozen data without the scorer.
            command = ('set -eu; cd /tmp; tar xzf /inputs/harness.tar.gz; '
                       'exec python -I -u experiments/cuda/check_wheel.py "$@" 2>&1')
            process = sandbox.exec("sh", "-c", command, "cuda-replay", *build_worker_args(args, runtime))
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise RuntimeError("CUDA qualification failed; see the preceding output")
            return
        finally:
            sandbox.terminate()
    # app.run() swallows Ctrl-C, so we get here only after one.
    raise KeyboardInterrupt


def run_rows(gpus, run, advisory=()):
    """Attempt every row once, report each one and return whether all required rows passed."""
    failed = []
    for gpu in gpus:
        try:
            run(gpu)
        except Exception as error:
            result = f"FAIL error={type(error).__name__}: {error}"
            if gpu not in advisory:
                failed.append(gpu)
        else:
            result = "PASS"
        print(f"ROW gpu={gpu} required={'no' if gpu in advisory else 'yes'} result={result}", flush=True)
    print(f"ROWS attempted={len(gpus)} required_failed={','.join(failed) or 'none'}", flush=True)
    return not failed


def run_matrix(args, logs):
    """Run each row as its own `--gpu` launch with its own log, which the CUDA record needs."""
    def run(gpu):
        log = logs / f"{gpu}.log"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--wheel", str(args.wheel),
                   "--sha256", args.sha256, "--commit", args.commit, "--gpu", gpu, "--run"]
        with log.open("xb") as output:  # Never overwrite an earlier attempt.
            status = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT).returncode
        print(f"LOG gpu={gpu} exit={status} sha256={hashlib.sha256(log.read_bytes()).hexdigest()} path={log}",
              flush=True)
        if status:
            raise RuntimeError(f"exit {status}")

    return run_rows(REQUIRED_GPUS + ADVISORY_GPUS, run, ADVISORY_GPUS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--commit", required=True)
    rows = parser.add_mutually_exclusive_group()
    rows.add_argument("--gpu", choices=tuple(GPU_SPECS), default=DEFAULT_GPU,
                      help=f"Modal GPU SKU to allocate (default: {DEFAULT_GPU})")
    rows.add_argument("--matrix", action="store_true",
                      help="Run every required row and the advisory row, one sandbox each")
    parser.add_argument("--logs", type=Path, help="Directory for the --matrix row logs (default: a new one)")
    parser.add_argument("--image-profile", choices=tuple(IMAGE_PROFILES), default=None,
                        help="Pinned PyTorch CUDA image profile (default: cu126 on sm_75..sm_90, cu130 on Blackwell)")
    parser.add_argument("--run", action="store_true", help="Allocate the metered sandbox after staging")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-decisions", action="store_true",
                      help="Probe forward budgets and sustained backward signs outside qualification")
    mode.add_argument("--diagnose-frozen", action="store_true",
                        help="Inventory frozen detection differences without running the qualification gate")
    args = parser.parse_args(argv)
    if args.matrix and (args.image_profile or args.diagnose_frozen or args.diagnose_decisions):
        parser.error("--matrix qualifies each row on its default image without diagnostics")
    return args


if __name__ == "__main__":
    args = parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        runtime = prepare(args, directory)
        print(f"Prepared {args.wheel.name} sha256={args.sha256} harness={args.commit}", flush=True)
        if args.matrix:
            if not args.run:
                print(f"Would rent, one at a time: {', '.join(REQUIRED_GPUS + ADVISORY_GPUS)}", flush=True)
            else:
                logs = args.logs or Path(tempfile.mkdtemp(prefix="torch2fmodel-matrix-"))
                logs.mkdir(parents=True, exist_ok=True)
                if not run_matrix(args, logs):
                    raise SystemExit(1)
        elif args.run:
            measure(args, directory, runtime)

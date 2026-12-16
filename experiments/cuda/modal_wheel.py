"""Replay a digest-pinned release wheel in one ephemeral five-minute A100 sandbox."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib


IMAGE = "pytorch/pytorch@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4"
REQUIREMENTS = Path(__file__).with_name("requirements.lock")
HARNESSES = ["pyproject.toml", "experiments/cuda", "experiments/batch", "experiments/first-slice",
             "experiments/six-pairs", "experiments/original-mcgill-182",
             "experiments/frozen-challenge", "experiments/mcgill-reference"]


def cuda_image():
    import modal

    requirements = REQUIREMENTS.read_text(encoding="utf-8")
    return modal.Image.from_registry(IMAGE).run_commands(
        "python -I -m pip --isolated install --no-deps --require-hashes -r /dev/stdin <<'EOF'\n"
        + requirements
        + "EOF"
    )


def prepare(args, directory):
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        raise ValueError("Supply the full qualification commit")
    # Both the launcher and isolated worker use the selected revision, even for a historical replay.
    harness = directory / "harness.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(harness), args.commit, *HARNESSES],
                   cwd=Path(__file__).resolve().parents[2], check=True)
    with tarfile.open(harness) as archive:
        version = tomllib.load(archive.extractfile("pyproject.toml"))["project"]["version"]
    wheel = f"torch2fmodel-{version}-py3-none-any.whl"
    if args.wheel.name != wheel or not re.fullmatch("[0-9a-f]{64}", args.sha256):
        raise ValueError(f"Supply {wheel} and its expected build SHA-256")
    staged = directory / wheel
    shutil.copyfile(args.wheel, staged)
    if hashlib.sha256(staged.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("Wheel SHA-256 differs from the build receipt")


def measure(args, directory):
    import modal

    image = cuda_image().add_local_dir(directory, remote_path="/inputs")
    app = modal.App("torch2fmodel-release-cuda")
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", "300", app=app, image=image, gpu="A100-40GB",
                                       cpu=(2, 2), memory=(16384, 16384), timeout=300)
        try:
            print(f"app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} "
                  f"image={IMAGE} commit={args.commit}",
                  flush=True)
            # Extract the reviewed project metadata, harnesses and frozen data without the scorer.
            command = ('set -eu; cd /tmp; tar xzf /inputs/harness.tar.gz; '
                       'exec python -I -u experiments/cuda/check_wheel.py "$@" 2>&1')
            process = sandbox.exec("sh", "-c", command, "cuda-replay",
                                   f"/inputs/{args.wheel.name}", args.sha256, args.commit,
                                   *(["--diagnose-frozen"] if args.diagnose_frozen else []))
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise RuntimeError("CUDA qualification failed; see the preceding output")
        finally:
            sandbox.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--run", action="store_true", help="Allocate the metered sandbox after staging")
    parser.add_argument("--diagnose-frozen", action="store_true",
                        help="Inventory frozen detection differences without running the qualification gate")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        prepare(args, directory)
        print(f"Prepared {args.wheel.name} sha256={args.sha256} harness={args.commit}", flush=True)
        if args.run:
            measure(args, directory)

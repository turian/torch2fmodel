# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Run the CUDA stress tests on any scorer commit in one ephemeral sandbox or job.

The scorer (torch2fmodel/) comes from --commit and the tests from --harness, so a
pull request head can be checked against these tests before it contains them.
Modal uses the digest-pinned image and limits of modal_wheel.py; Hugging Face
Jobs fetches both public commits from GitHub on one T4 with a 10-minute limit.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone

from modal_wheel import IMAGE

ROOT = Path(__file__).resolve().parents[2]
WORKER = "experiments/cuda/stress_worker.py"


def full_commit(revision):
    sha = subprocess.run(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.strip()
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError(f"Cannot resolve {revision}; fetch it first, e.g. git fetch origin pull/N/head:refs/remotes/origin/pr/N")
    return sha


def require_pushed(sha):
    """Refuse a commit that no remote-tracking ref of this checkout contains."""
    refs = subprocess.run(["git", "for-each-ref", "--count=1", f"--contains={sha}", "refs/remotes"], cwd=ROOT,
                          check=True, capture_output=True, text=True).stdout
    if not refs:
        raise ValueError(f"No remote ref contains {sha}. Fetch it into one, e.g. "
                         "git fetch origin pull/N/head:refs/remotes/origin/pr/N, "
                         "or pass --allow-unpushed to run a local mutant")


def stage(directory, commit, harness):
    for name, sha, paths in (("scorer", commit, ["torch2fmodel"]), ("harness", harness, ["tests", "experiments/cuda", "pyproject.toml"])):
        (directory / name).mkdir()
        archive = subprocess.run(["git", "archive", "--format=tar", sha, *paths], cwd=ROOT, check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "xf", "-", "-C", str(directory / name)], input=archive, check=True)


def worker_args(args):
    gpu = "T4" if args.platform == "hf" else args.gpu
    return [args.commit, args.harness, "cpu" if gpu == "none" else gpu, *args.tests]


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_modal(args, directory):
    import modal

    image = modal.Image.from_registry(IMAGE).add_local_dir(directory, remote_path="/inputs")
    app = modal.App("torch2fmodel-cuda-stress")
    started, start = time.time(), utc()
    status = None
    with modal.enable_output(), app.run():
        gpu = None if args.gpu == "none" else args.gpu
        sandbox = modal.Sandbox.create("sleep", "300", app=app, image=image, gpu=gpu,
                                       cpu=(2, 2), memory=(16384, 16384), timeout=300)
        try:
            print(f"app={app.app_id} sandbox={sandbox.object_id} modal={modal.__version__} image={IMAGE} "
                  f"gpu={args.gpu} scorer={args.commit} harness={args.harness}", flush=True)
            process = sandbox.exec("python", "-I", "-u", f"/inputs/harness/{WORKER}", "/inputs/scorer",
                                   *worker_args(args))
            for line in process.stdout:
                print(line, end="", flush=True)
            for line in process.stderr:
                print(line, end="", flush=True)
            status = process.wait()
        finally:
            sandbox.terminate()
            print(f"LEDGER platform=modal app={app.app_id} sandbox={sandbox.object_id} gpu={args.gpu} "
                  f"start={start} exit={status} wall_seconds={time.time() - started:.1f}", flush=True)
    if status is None:  # app.run() swallows Ctrl-C.
        raise KeyboardInterrupt
    return status


def run_hf(args):
    fetch = ("import io, sys, tarfile, urllib.request\n"
             "for name, sha in (('scorer', sys.argv[1]), ('harness', sys.argv[2])):\n"
             "    url = 'https://codeload.github.com/turian/torch2fmodel/tar.gz/' + sha\n"
             "    with urllib.request.urlopen(url, timeout=60) as r:\n"
             "        tarfile.open(fileobj=io.BytesIO(r.read())).extractall('/tmp/' + name, filter='data')\n")
    script = (f'set -eu; python -I -c "$0" {args.commit} {args.harness}; '
              f'exec python -I -u /tmp/harness/torch2fmodel-{args.harness}/{WORKER} '
              f'/tmp/scorer/torch2fmodel-{args.commit} ' + " ".join(worker_args(args)))
    started, start = time.time(), utc()
    status = subprocess.run(["hf", "jobs", "run", "--flavor", "t4-small", "--timeout", "10m", IMAGE,
                             "sh", "-c", script, fetch]).returncode
    print(f"LEDGER platform=hf flavor=t4-small start={start} exit={status} wall_seconds={time.time() - started:.1f}", flush=True)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Scorer revision (in a remote ref of this checkout)")
    parser.add_argument("--harness", default="HEAD", help="Revision that supplies tests/ (default HEAD)")
    parser.add_argument("--allow-unpushed", action="store_true",
                        help="Accept a --commit or --harness that no remote ref contains, such as a local mutant")
    parser.add_argument("--gpu", choices=["T4", "A100-40GB", "none"],
                        help="Modal GPU (default A100-40GB; T4 suits a single test class); none runs the battery on CPU as a dry run")
    parser.add_argument("--platform", choices=["modal", "hf"], default="modal")
    parser.add_argument("--run", action="store_true", help="Allocate the metered sandbox or job after staging")
    parser.add_argument("tests", nargs="*", help="unittest targets, default tests/test_cuda_stress.py")
    args = parser.parse_args(argv)
    if args.platform == "hf" and args.gpu is not None:
        parser.error("--platform hf always rents one t4-small GPU and takes no --gpu; "
                     "use --platform modal --gpu none for a CPU dry run")
    if args.platform == "hf" and args.allow_unpushed:
        parser.error("--platform hf downloads both commits from GitHub, so push them first")
    args.gpu = args.gpu or "A100-40GB"
    args.commit, args.harness = full_commit(args.commit), full_commit(args.harness)
    if not args.allow_unpushed:
        require_pushed(args.commit)
        require_pushed(args.harness)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp), args.commit, args.harness)
        print(f"Staged scorer {args.commit} and harness {args.harness}", flush=True)
        if args.run:
            return run_hf(args) if args.platform == "hf" else run_modal(args, Path(tmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

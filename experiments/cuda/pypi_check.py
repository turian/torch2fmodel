# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Install a published version from PyPI with fresh dependencies and check it on each GPU."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
# The GPUs after each publication and in the weekly check of new dependencies.
PROFILES = {"post-publish": ("T4", "L40S", "RTX-PRO-6000"), "weekly": ("T4", "L4", "RTX-PRO-6000")}
CC = {"T4": "7.5", "L4": "8.9", "L40S": "8.9", "RTX-PRO-6000": "12.0"}
L4 = (("NVIDIA L4",), 21, 24)  # Not a release matrix row, so check_wheel does not list it.
# Read from the released commit, so the tests match the published package.
RELEASE_FILES = ["pyproject.toml", "scripts/check_installed.py", "tests/test_cuda_metric.py"]
PROBE_FILES = ["experiments/cuda/pypi_check.py", "experiments/cuda/check_wheel.py"]
# Some PyPI servers answer 404 for a new version in the first minutes, so wait up to 10.
WAITS, WAIT_SECONDS = 20, 30


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def listed_files(version, urlopen):
    """Return PyPI's file list. Wait, up to a limit, while it answers 404, and for nothing else."""
    for left in range(WAITS, -1, -1):
        try:
            with urlopen(f"https://pypi.org/pypi/torch2fmodel/{version}/json", timeout=30) as response:
                return json.load(response)["urls"]
        except urllib.error.HTTPError as error:
            if error.code != 404 or not left:
                raise
        print(f"PyPI answers 404 for {version}. Trying again in {WAIT_SECONDS} s, {left} times at most.", flush=True)
        time.sleep(WAIT_SECONDS)


def served_wheel(version, digest, urlopen=urllib.request.urlopen):
    """Return the name and bytes of PyPI's wheel, only if they match the released digest."""
    name = f"torch2fmodel-{version}-py3-none-any.whl"
    files = [row for row in listed_files(version, urlopen) if row["filename"] == name]
    require(len(files) == 1, f"PyPI does not serve exactly one {name}")
    require(not files[0]["yanked"], f"PyPI has yanked {name}")
    require(files[0]["digests"]["sha256"] == digest, f"PyPI lists a different SHA-256 for {name}")
    with urlopen(files[0]["url"], timeout=60) as response:
        data = response.read()
    require(hashlib.sha256(data).hexdigest() == digest, f"Downloaded {name} has a different SHA-256")
    return name, data


def require_complete(outcome, expected):
    """A skipped or missing test is not a pass."""
    require(expected > 0 and outcome.testsRun == expected and not outcome.skipped and outcome.wasSuccessful(),
            f"Incomplete CUDA tests: run={outcome.testsRun} expected={expected} skipped={len(outcome.skipped)} "
            f"failures={len(outcome.failures)} errors={len(outcome.errors)}")


def worker(wheel, version, digest, sku, release, probe):
    wheel = Path(wheel)
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == digest, "Staged wheel digest mismatch")
    import torch
    import torch2fmodel

    dist = metadata.distribution("torch2fmodel")
    require(dist.version == version, f"Installed {dist.version}, expected {version}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.append(str(ROOT / "scripts"))
    import check_installed
    import check_wheel

    # Every installed module and the GPU manifest must be the served wheel's bytes.
    check_installed.check_modules(wheel, dist)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one CUDA device")
    props = torch.cuda.get_device_properties(0)
    check_wheel.DEVICES.setdefault("L4", L4)
    check_wheel.check_device(sku, props.name, props.total_memory)
    require(f"{props.major}.{props.minor}" == CC[sku], f"Expected SM {CC[sku]}")
    torch.set_num_threads(1)
    sys.path.append(str(ROOT / "tests"))
    import test_cuda_metric
    import torchmetrics

    tests = unittest.defaultTestLoader.loadTestsFromModule(test_cuda_metric)
    expected = tests.countTestCases()
    require_complete(unittest.TextTestRunner(verbosity=2).run(tests), expected)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True)
    print("PYPI " + json.dumps(dict(
        result="PASS", release=release, harness=probe, wheel=wheel.name, sha256=digest, version=version,
        installed=str(Path(torch2fmodel.__file__).resolve()), python=platform.python_version(),
        torch=torch.__version__, cuda=torch.version.cuda, torchmetrics=torchmetrics.__version__,
        numpy=next((d.version for d in metadata.distributions() if d.name == "numpy"), None),
        gpu=props.name, bytes=props.total_memory, cc=CC[sku], driver=driver.strip(), tests=expected,
    )), flush=True)


def stage(args, directory):
    for commit in (args.commit, args.probe):
        require(re.fullmatch("[0-9a-f]{40}", commit), "Expected full commit IDs")
    require(re.fullmatch("[0-9a-f]{64}", args.sha256), "Expected the released wheel SHA-256")
    released = subprocess.check_output(["git", "show", f"{args.commit}:pyproject.toml"], cwd=ROOT, text=True)
    require(tomllib.loads(released)["project"]["version"] == args.version, "Commit holds another version")
    for filename, commit, paths in (("release", args.commit, RELEASE_FILES), ("probe", args.probe, PROBE_FILES)):
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(directory / f"{filename}.tar.gz"),
                        commit, "--", *paths], cwd=ROOT, check=True)
    name, data = served_wheel(args.version, args.sha256)
    (directory / name).write_bytes(data)
    return name


def measure(args, directory, wheel, gpu):
    import modal

    # A forced build resolves the newest dependencies from PyPI each time, without billing a GPU.
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install(f"torch2fmodel[metrics]=={args.version}", force_build=True)
             .add_local_dir(directory, remote_path="/inputs"))
    app = modal.App("torch2fmodel-pypi-check")
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", "300", app=app, image=image, gpu=gpu,
                                       cpu=(2, 2), memory=(16384, 16384), timeout=300)
        rc = None
        try:
            script = ('set -eu; cd /tmp; tar xzf /inputs/release.tar.gz; tar xzf /inputs/probe.tar.gz; '
                      'exec python -I -u experiments/cuda/pypi_check.py worker "$@" 2>&1')
            process = sandbox.exec("sh", "-c", script, "pypi-check", f"/inputs/{wheel}",
                                   args.version, args.sha256, gpu, args.commit, args.probe)
            for line in process.stdout:
                print(line, end="", flush=True)
            rc = process.wait()
            require(rc == 0, "PyPI check failed; see the preceding output")
            return
        finally:
            sandbox.terminate()
            print(f"LEDGER app={app.app_id} sandbox={sandbox.object_id} gpu={gpu} modal={modal.__version__} "
                  f"exit={rc}", flush=True)
    # app.run() swallows Ctrl-C, so we get here only after one.
    raise KeyboardInterrupt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=tuple(PROFILES))
    parser.add_argument("--version", required=True, help="Published version")
    parser.add_argument("--sha256", required=True, help="Released wheel SHA-256")
    parser.add_argument("--commit", required=True, help="Released commit, which holds the tests")
    parser.add_argument("--probe", required=True, help="Commit of this check")
    parser.add_argument("--run", action="store_true", help="Rent one GPU at a time after staging")
    return parser.parse_args(argv)


def main(args):
    from modal_wheel import run_rows

    gpus = PROFILES[args.profile]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        wheel = stage(args, directory)
        print(f"STAGED wheel={wheel} sha256={args.sha256} release={args.commit} probe={args.probe}", flush=True)
        if not args.run:
            print(f"Would rent, one at a time: {', '.join(gpus)}", flush=True)
        elif not run_rows(gpus, lambda gpu: measure(args, directory, wheel, gpu)):
            raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    else:
        main(parse_args())

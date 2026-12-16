"""Run inside the pinned CUDA image with only the wheel and qualification harness available."""
import contextlib
import hashlib
import io
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def check_installation(dist, module, install):
    if (dist.version != VERSION or module != install / "torch2fmodel/__init__.py"
            or dist.locate_file("torch2fmodel/__init__.py").resolve() != module):
        raise ValueError(f"Wrong installed scorer {dist.version} at {module}")


def check(wheel, expected, commit, work, *, diagnose_frozen=False):
    if wheel.name != f"torch2fmodel-{VERSION}-py3-none-any.whl":
        raise ValueError("Worker wheel name differs from the reviewed project")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Worker wheel digest differs from the release build")
    if util.find_spec("torchmetrics") is None:
        deps = work.resolve() / "deps"
        subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-deps",
                        "--require-hashes", "--no-compile", "--target", str(deps),
                        "-r", str(Path(__file__).with_name("requirements.lock"))], check=True)
        sys.path.insert(0, str(deps))
    install = work.resolve() / "installed"
    subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-deps",
                    "--no-index", "--no-compile", "--target", str(install), str(wheel)], check=True)
    sys.path.insert(0, str(install))
    import torch
    import torch2fmodel

    dist = metadata.distribution("torch2fmodel")
    module = Path(torch2fmodel.__file__).resolve()
    check_installation(dist, module, install)
    with zipfile.ZipFile(wheel) as archive:
        scorer_files = {name for name in archive.namelist()
                        if name.startswith("torch2fmodel/") and name.endswith(".py")}
        for name in scorer_files:
            if (install / name).read_bytes() != archive.read(name):
                raise ValueError(f"Installed {name} differs from the identified wheel")
    if not torch.cuda.is_available() or (torch.__version__, torch.version.cuda) != ("2.13.0+cu126", "12.6"):
        raise RuntimeError("Expected the pinned PyTorch 2.13.0 CUDA 12.6 environment and a live GPU")
    gpu = torch.cuda.get_device_name(0)
    memory = torch.cuda.get_device_properties(0).total_memory
    if torch.cuda.device_count() != 1 or "A100" not in gpu or not 38 * 2**30 <= memory <= 41 * 2**30:
        raise RuntimeError(f"Expected one 40 GB A100, found {torch.cuda.device_count()} devices and {gpu} ({memory} bytes)")
    torch.set_num_threads(1)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    print(json.dumps(dict(commit=commit, version=dist.version, wheel=wheel.name, sha256=digest, installed=str(module),
                          python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
                          cuda=torch.version.cuda, gpu=gpu, gpu_bytes=memory, driver=driver, threads=torch.get_num_threads())),
          flush=True)

    if diagnose_frozen:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frozen-challenge"))
        from diagnose_detection import diagnose
        diagnose()
        return

    base = "https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/"
    for name in ("SASSEC.zip", "ReferenceNumbers.csv.zip"):
        with urllib.request.urlopen(base + name, timeout=30) as response, (work / name).open("wb") as out:
            shutil.copyfileobj(response, out)
    with zipfile.ZipFile(work / "ReferenceNumbers.csv.zip") as archive:
        (work / "ReferenceNumbers.csv").write_bytes(archive.read("ReferenceNumbers.csv"))

    os.chdir(work)
    os.environ.update(DEVBOX_DATA_DIR=str(work), DEVBOX_OUT_DIR=str(work))
    batch = Path(__file__).resolve().parents[1] / "batch"
    sys.path.insert(0, str(batch))
    import verify
    import probe_gradients

    # The corpus verifier requires the pinned archive, CSV, PCM and original receipts.
    sys.argv = ["verify.py", "--device", "cuda", "--corpus-dir", str(work)]
    verify.main()
    sys.argv = ["probe_gradients.py", "--device", "cuda"]
    probe_gradients.main()

    # Older harness revisions could run the CPU challenge while ignoring --device.
    frozen = batch.parent / "frozen-challenge"
    sys.path.insert(0, str(frozen))
    import native

    del os.environ["DEVBOX_OUT_DIR"]
    sys.argv = ["native.py", "--device", "cuda"]
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            native.main()
    finally:
        print(output.getvalue(), end="", flush=True)
    summaries = [json.loads(line.removeprefix("FROZEN_BATCH_PASS "))
                 for line in output.getvalue().splitlines() if line.startswith("FROZEN_BATCH_PASS ")]
    expected_summary = dict(device="cuda", cases=list("ABCDE"), processed_frames=[184] * 5,
                            retained_frames=[173, 173, 173, 173, 71], retained_total=763,
                            chunk_frames=16, physical_samples=196608)
    if summaries != [expected_summary]:
        raise ValueError("Missing the five ordered CUDA challenge results and their 763 retained frames")
    print(json.dumps(dict(result="PASS", wheel_sha256=digest, harness_commit=commit)), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        if sys.argv[4:] not in ([], ["--diagnose-frozen"]):
            raise ValueError(f"Unexpected mode: {sys.argv[4:]}")
        check(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(temp), diagnose_frozen=bool(sys.argv[4:]))

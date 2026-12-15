"""Run inside the pinned CUDA image with only the wheel and qualification harness available."""
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


def check(wheel, expected, commit, work):
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Worker wheel digest differs from the release build")
    install = work / "installed"
    subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-deps",
                    "--no-index", "--no-compile", "--target", str(install), str(wheel)], check=True)
    sys.path.insert(0, str(install))
    import torch
    import torch2fmodel

    dist = metadata.distribution("torch2fmodel")
    module = Path(torch2fmodel.__file__).resolve()
    if dist.version != "0.9.0" or module != install / "torch2fmodel/__init__.py":
        raise ValueError(f"Wrong installed scorer {dist.version} at {module}")
    with zipfile.ZipFile(wheel) as archive:
        scorer_files = {name for name in archive.namelist()
                        if name.startswith("torch2fmodel/") and name.endswith(".py")}
        recorded = {str(item) for item in dist.files or ()}
        if not scorer_files or not scorer_files <= recorded:
            raise ValueError("Installed RECORD is missing release scorer modules")
        for name in scorer_files:
            if (install / name).read_bytes() != archive.read(name):
                raise ValueError(f"Installed {name} differs from the identified wheel")
    if not torch.cuda.is_available() or (torch.__version__, torch.version.cuda) != ("2.13.0+cu126", "12.6"):
        raise RuntimeError("Expected the pinned PyTorch 2.13.0 CUDA 12.6 environment and a live GPU")
    gpu = torch.cuda.get_device_name(0)
    if "A100" not in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected one A100, found {torch.cuda.device_count()} devices and {gpu}")
    torch.set_num_threads(1)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    print(json.dumps(dict(commit=commit, wheel=wheel.name, sha256=digest, installed=str(module),
                          python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
                          cuda=torch.version.cuda, gpu=gpu, driver=driver, threads=torch.get_num_threads())),
          flush=True)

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
    print(json.dumps(dict(result="PASS", wheel_sha256=digest, harness_commit=commit)), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(temp))

"""Run inside the pinned CUDA image with only the wheel and qualification harness available."""
import argparse
import contextlib
import hashlib
import io
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
EXPECTED_ENVIRONMENTS = {
    "cu126": ("2.13.0+cu126", "12.6"),
    "cu130": ("2.14.1+cu130", "13.0"),
}


# Effective memory varies with driver reservations. These per-model GiB
# bands distinguish device classes. Preserve the exact bytes in the receipt.
DEVICES = {
    "T4": (("Tesla T4",), 14, 16),
    "A10": (("NVIDIA A10", "NVIDIA A10G"), 21, 24),
    "A100-40GB": (("NVIDIA A100-SXM4-40GB", "NVIDIA A100-PCIE-40GB"), 37, 41),
    "L40S": (("NVIDIA L40S",), 43, 48),
    "H100!": (("NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe"), 77, 81),
    "H200": (("NVIDIA H200",), 137, 142),
    "B200": (("NVIDIA B200",), 176, 192),
    "B300": (("NVIDIA B300 SXM6 AC", "NVIDIA B300 SXM6 PC"), 264, 288),
    "RTX-PRO-6000": (("NVIDIA RTX PRO 6000 Blackwell Server Edition",), 93, 96),
}


def check_device(sku, name, memory_bytes):
    names, minimum, maximum = DEVICES[sku]
    if name not in names or not minimum * 2**30 <= memory_bytes <= maximum * 2**30:
        raise RuntimeError(f"Expected {sku} with {minimum}–{maximum} GiB, found {name} ({memory_bytes} bytes)")


def check_installation(dist, module, install):
    if (dist.version != VERSION or module != install / "torch2fmodel/__init__.py"
            or dist.locate_file("torch2fmodel/__init__.py").resolve() != module):
        raise ValueError(f"Wrong installed scorer {dist.version} at {module}")


def parse_cc(text):
    if not re.fullmatch(r"[0-9]+\.[0-9]+", text):
        raise ValueError(f"Expected compute capability major.minor (e.g. 8.0), got {text!r}")
    major, minor = text.split(".")
    return (int(major), int(minor))


def check_cuda_environment(torch_version, cuda_version, image_profile, device_count, observed_cc,
                           expected_cc, gpu_name, memory_bytes, *, sku):
    if image_profile not in EXPECTED_ENVIRONMENTS:
        raise ValueError(f"Unsupported image profile {image_profile!r}")
    expected_env = EXPECTED_ENVIRONMENTS[image_profile]
    if (torch_version, cuda_version) != expected_env:
        raise RuntimeError(
            f"Expected pinned PyTorch {expected_env[0]} CUDA {expected_env[1]} for profile {image_profile}, "
            f"found {torch_version} CUDA {cuda_version}"
        )
    expected_tuple = parse_cc(expected_cc)
    observed_tuple = tuple(observed_cc)
    if device_count != 1 or observed_tuple != expected_tuple:
        raise RuntimeError(
            f"Expected one CUDA device with compute capability {expected_cc}, "
            f"found {device_count} devices and {gpu_name} cc={observed_tuple[0]}.{observed_tuple[1]} "
            f"({memory_bytes} bytes)"
        )
    check_device(sku, gpu_name, memory_bytes)


def install_wheel(wheel, expected, work):
    if wheel.name != f"torch2fmodel-{VERSION}-py3-none-any.whl":
        raise ValueError("Worker wheel name differs from the reviewed project")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Worker wheel digest differs from the release build")
    install = work.resolve() / "installed"
    subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-deps",
                    "--no-index", "--no-compile", "--target", str(install), str(wheel)], check=True)
    sys.path.insert(0, str(install))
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
    return dist, digest, module


def check(wheel, expected, commit, work, *, sku, expected_cc="8.0", image_profile="cu126",
          diagnose_frozen=False, diagnose_decisions=False):
    dist, digest, module = install_wheel(wheel, expected, work)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Expected a live CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    gpu = torch.cuda.get_device_name(0)
    memory = props.total_memory
    cc = torch.cuda.get_device_capability(0)
    sm_count = props.multi_processor_count
    arch_list = list(torch.cuda.get_arch_list())
    check_cuda_environment(
        torch.__version__,
        torch.version.cuda,
        image_profile,
        torch.cuda.device_count(),
        cc,
        expected_cc,
        gpu,
        memory,
        sku=sku,
    )
    torch.set_num_threads(1)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True).strip()
    cc_text = f"{cc[0]}.{cc[1]}"
    print(json.dumps(dict(commit=commit, version=dist.version, wheel=wheel.name, sha256=digest, installed=str(module),
                          python=platform.python_version(), platform=platform.platform(), image_profile=image_profile,
                          torch=torch.__version__, cuda=torch.version.cuda, gpu=gpu, gpu_bytes=memory,
                          compute_capability=cc_text, expected_cc=expected_cc, sm_count=sm_count,
                          arch_list=arch_list, driver=driver, threads=torch.get_num_threads())),
          flush=True)

    if diagnose_decisions:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from decisions import run
        run()
        return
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
    print(json.dumps(dict(result="PASS", wheel_sha256=digest, harness_commit=commit,
                          gpu=gpu, compute_capability=cc_text, image_profile=image_profile)), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("expected")
    parser.add_argument("commit")
    parser.add_argument("--gpu", choices=tuple(DEVICES), default="A100-40GB")
    parser.add_argument("--expected-cc", default="8.0",
                        help="Expected CUDA compute capability major.minor (default: 8.0)")
    parser.add_argument("--image-profile", choices=tuple(EXPECTED_ENVIRONMENTS), default="cu126",
                        help="Pinned PyTorch CUDA image profile to enforce (default: cu126)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-decisions", action="store_true",
                      help="Probe forward budgets and sustained backward signs outside qualification")
    mode.add_argument("--diagnose-frozen", action="store_true",
                        help="Inventory frozen detection differences without running the qualification gate")
    args = parser.parse_args(argv)
    parse_cc(args.expected_cc)
    return args


if __name__ == "__main__":
    args = parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.wheel, args.expected, args.commit, Path(temp),
              sku=args.gpu, expected_cc=args.expected_cc, image_profile=args.image_profile,
              diagnose_frozen=args.diagnose_frozen, diagnose_decisions=args.diagnose_decisions)

"""Run the stress tests of a harness tree against the scorer of a separately staged tree.

Usage: stress_worker.py SCORER_DIR SCORER_COMMIT HARNESS_COMMIT DEVICE [unittest targets...]
DEVICE is cuda, or cpu for a dry run of the CUDA battery. The harness tree is the
directory two levels above this file. Prints one environment line, the test
output with its STRESS lines, and one STRESS_RESULT line; exits nonzero on failure.
"""
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest

HARNESS = Path(__file__).resolve().parents[2]


def main(scorer, scorer_commit, harness_commit, device, *targets):
    os.environ["TORCH2FMODEL_STRESS_DEVICE"] = device
    deps_dir = None
    if importlib.util.find_spec("torchmetrics") is None:
        deps_dir = tempfile.TemporaryDirectory()
        subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-deps",
                        "--require-hashes", "--no-compile", "--target", deps_dir.name,
                        "-r", str(Path(__file__).with_name("requirements.lock"))], check=True)
        sys.path.insert(0, deps_dir.name)
    try:
        return _run(scorer, scorer_commit, harness_commit, device, *targets)
    finally:
        if deps_dir is not None:
            deps_dir.cleanup()


def _run(scorer, scorer_commit, harness_commit, device, *targets):
    sys.path[:0] = [str(Path(scorer).resolve()), str(HARNESS)]
    os.chdir(HARNESS)
    import torch
    import torch2fmodel

    if Path(torch2fmodel.__file__).resolve().parent != Path(scorer).resolve() / "torch2fmodel":
        raise RuntimeError(f"Imported the scorer from {torch2fmodel.__file__}, not {scorer}")
    cuda = torch.cuda.is_available()
    if device == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but unavailable")
    driver = None
    if cuda:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         text=True).strip()
    print("STRESS_ENV " + json.dumps(dict(
        scorer_commit=scorer_commit, harness_commit=harness_commit, device=device,
        python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
        cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if cuda else None,
        gpu_bytes=torch.cuda.get_device_properties(0).total_memory if cuda else None, driver=driver,
        cudnn=torch.backends.cudnn.version() if cuda else None, threads=torch.get_num_threads(),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32, allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))), flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        [t.removesuffix(".py").replace("/", ".") for t in targets or ["tests/test_cuda_stress.py"]])
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    summary = dict(run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                   skipped=len(result.skipped), expected_failures=len(result.expectedFailures),
                   unexpected_successes=len(result.unexpectedSuccesses), success=result.wasSuccessful())
    print("STRESS_RESULT " + json.dumps(summary), flush=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

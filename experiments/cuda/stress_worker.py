"""Run the stress tests of a harness tree against the scorer of a separately staged tree.

Usage: stress_worker.py SCORER_DIR SCORER_COMMIT HARNESS_COMMIT DEVICE [unittest targets...]
DEVICE is the rented GPU, named as in check_wheel.DEVICES, or cpu for a dry run of the
CUDA battery. The harness tree is the directory two levels above this file. Prints one
environment line, the test output with its STRESS lines, and one STRESS_RESULT line.
Exits nonzero on a failure, on another device than DEVICE, or when no test passes.
"""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import unittest

HARNESS = Path(__file__).resolve().parents[2]


class CountPasses(unittest.TextTestResult):
    passed = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed += 1


def main(scorer, scorer_commit, harness_commit, device, *targets):
    os.environ["TORCH2FMODEL_STRESS_DEVICE"] = "cpu" if device == "cpu" else "cuda"
    sys.path[:0] = [str(Path(scorer).resolve()), str(HARNESS)]
    os.chdir(HARNESS)
    import torch
    import torch2fmodel

    if Path(torch2fmodel.__file__).resolve().parent != Path(scorer).resolve() / "torch2fmodel":
        raise RuntimeError(f"Imported the scorer from {torch2fmodel.__file__}, not {scorer}")
    cuda = torch.cuda.is_available()
    if device != "cpu" and not cuda:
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
    if device != "cpu":
        sys.path.append(str(Path(__file__).resolve().parent))
        from check_wheel import check_device

        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected one GPU, found {torch.cuda.device_count()}")
        check_device(device, torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        [t.removesuffix(".py").replace("/", ".") for t in targets or ["tests/test_cuda_stress.py"]])
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2, resultclass=CountPasses).run(suite)
    success = result.wasSuccessful() and result.passed > 0
    summary = dict(run=result.testsRun, passed=result.passed, failures=len(result.failures), errors=len(result.errors),
                   skipped=len(result.skipped), expected_failures=len(result.expectedFailures),
                   unexpected_successes=len(result.unexpectedSuccesses), success=success)
    print("STRESS_RESULT " + json.dumps(summary), flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

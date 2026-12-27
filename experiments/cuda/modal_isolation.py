# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Stage a released wheel and synthetic tests separately from the two-L40S probe."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("torchmetrics==1.9.0",)


def libraries(maps):
    return sorted({line.split()[-1] for line in maps.splitlines()
                   if re.search(r"/libnvrtc(?:-builtins)?\.so(?:\.[\d.]+)?$", line)})


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def isolation(before, after, target):
    """Compare cumulative allocation counters, including allocations already freed."""
    peer = 1 - target
    require(after[peer] == before[peer], f"Peer CUDA state changed: {before} -> {after}")
    require(after[target]["allocations"] > before[target]["allocations"], "No target allocation")
    require(after[target]["plans"] > 0, "No target cuFFT plan")


def worker(wheel, digest, release, probe):
    maps = {}

    def snapshot(stage):
        mappings = Path("/proc/self/maps").read_text()
        if stage != "before_import":
            require("/libtorch_cuda.so" in mappings, "No CUDA library visible in /proc/self/maps")
        maps[stage] = libraries(mappings)

    snapshot("before_import")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check_wheel
    dist, _, module = check_wheel.install_wheel(Path(wheel), digest, ROOT)
    snapshot("installed")
    import torch
    import torch2fmodel
    from torch.utils.checkpoint import checkpoint

    require((torch.__version__, torch.version.cuda) == check_wheel.EXPECTED_ENVIRONMENTS["cu130"],
            "Wrong Torch or CUDA runtime")
    require(torch.cuda.device_count() == 2, "Expected two CUDA devices")
    devices = []
    for index in (0, 1):
        props = torch.cuda.get_device_properties(index)
        check_wheel.check_device("L40S", props.name, props.total_memory)
        require((props.major, props.minor) == (8, 9), "Expected SM 8.9")
        devices.append(dict(name=props.name, bytes=props.total_memory, cc="8.9", uuid=str(props.uuid)))
    require(all(row["uuid"] not in ("", "None") for row in devices)
            and devices[0]["uuid"] != devices[1]["uuid"], "Expected distinct GPUs")
    torch.set_num_threads(1)
    sys.path.append(str(ROOT / "tests"))
    import test_cuda_multigpu as suite

    ref, test = suite._make_non_saturated_pcm_batch(stereo=True)
    fixture = hashlib.sha256(ref.numpy().tobytes() + test.numpy().tobytes()).hexdigest()
    plans = torch.backends.cuda.cufft_plan_cache

    def stats():
        rows = []
        for i in (0, 1):
            torch.cuda.synchronize(i)
            mem = torch.cuda.memory_stats(i)
            rows.append(dict(allocations=mem["allocation.all.allocated"],
                             bytes=mem["allocated_bytes.all.current"],
                             reserved=mem["reserved_bytes.all.current"], plans=plans[i].size))
        return rows

    def measure(target, mode):
        peer = 1 - target
        torch.cuda.set_device(peer)
        device = torch.device("cuda", target)
        preds = (test / 32768).clamp(-1, 1).to(device).requires_grad_()
        reference = (ref.double() / 32768).to(device)
        plans[target].clear()
        before = stats()
        require(before[target]["plans"] == 0, "Target plan cache did not clear")
        calls = []

        def score(x):
            calls.append(torch.cuda.current_device())
            return torch2fmodel.two_f_model(x, reference, channel_dim=-2, chunk_frames=7)

        def saved(tensor):
            if "forward" not in maps:
                snapshot("forward")
            return tensor.detach()

        def backward(gradient):
            snapshot("backward")

        if "before_scoring" not in maps:
            snapshot("before_scoring")
            with torch.autograd.graph.saved_tensors_hooks(saved, lambda x: x):
                scores = score(preds)
            snapshot("after_forward")
            preds.register_hook(backward)
        elif mode == "checkpoint":
            scores = checkpoint(score, preds, use_reentrant=False)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "autocast"):
                scores = score(preds)
        gradient, = torch.autograd.grad(scores.sum(), preds)
        after = stats()
        # Autograd replays the checkpoint under the target device guard.
        expected_calls = [peer, target] if mode == "checkpoint" else [peer]
        require(torch.cuda.current_device() == peer and calls == expected_calls,
                f"{mode}: unexpected device or checkpoint replay count {calls}")
        isolation(before, after, target)
        require(scores.device == gradient.device == device and scores.dtype == gradient.dtype == torch.float64,
                "Changed output device or precision")
        require(torch.isfinite(gradient).all() and all(gradient[i].abs().max() > 0 for i in (0, 2))
                and gradient[1].count_nonzero() == 0,
                "Inactive or nonfinite gradient")
        values = scores.detach().cpu().tolist()
        require(values[1] == 100 and all(15 < values[i] < 90 for i in (0, 2)), "Fixture lost active lanes")
        return dict(target=target, mode=mode, before=before, after=after, calls=calls, scores=values,
                    gradient_sha256=hashlib.sha256(gradient.cpu().numpy().tobytes()).hexdigest())

    torch.set_float32_matmul_precision("highest")
    rows = [measure(1, "eager")]
    snapshot("after_backward")
    require("forward" in maps and "backward" in maps, "Missing autograd observations")
    for target in (0, 1):
        for mode in ("eager", "checkpoint", "autocast"):
            if (target, mode) != (1, "eager"):
                rows.append(measure(target, mode))
    torch.set_float32_matmul_precision("medium")
    torch.backends.cudnn.allow_tf32 = True
    require(torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32, "TF32 not enabled")
    rows.append(measure(1, "tf32"))
    torch.set_float32_matmul_precision("highest")
    for row in rows:
        require((row["scores"], row["gradient_sha256"]) == (rows[0]["scores"], rows[0]["gradient_sha256"]),
                f"Score or gradient changed: {row}")

    # Same snapshot and check, with a deliberate temporary allocation on the peer.
    before = stats()
    for i in (0, 1):
        torch.empty(16, device=torch.device("cuda", i))
    try:
        isolation(before, stats(), 1)
    except RuntimeError as exc:
        if not str(exc).startswith("Peer CUDA state changed"):
            raise
    else:
        raise RuntimeError("Missed a stray allocation")
    torch.cuda.set_device(0)
    import test_cuda_metric as metric
    import torchmetrics
    require(torchmetrics.__version__ == "1.9.0", "Wrong TorchMetrics")
    tests = unittest.defaultTestLoader.loadTestsFromModule(suite)
    tests.addTest(metric.TwoFModelCudaLifecycleTests("test_cuda_dtype_casts_lightning_autocast_and_metric_collection"))
    outcome = unittest.TextTestRunner(verbosity=2).run(tests)
    require(outcome.wasSuccessful() and not outcome.skipped and outcome.testsRun >= 17, "Incomplete CUDA suite")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True)
    print("ISOLATION " + json.dumps(dict(
        release=release, harness=probe, wheel=Path(wheel).name, sha256=digest, version=dist.version,
        installed=str(module), torch=torch.__version__, torchmetrics=torchmetrics.__version__,
        cuda=torch.version.cuda, driver=driver.splitlines(), python=platform.python_version(),
        devices=devices, tests=outcome.testsRun, fixture_sha256=fixture, observations=rows,
        mappings=maps, stray_allocation_rejected=True,
    ), allow_nan=False), flush=True)


def launch(args, directory):
    from modal_wheel import resolve_runtime
    runtime = resolve_runtime("L40S", "cu130")
    for filename, commit, paths in (
        ("release", args.commit, ["pyproject.toml", "tests/test_cuda_multigpu.py", "tests/test_cuda_metric.py"]),
        ("probe", args.probe, ["experiments/cuda/modal_isolation.py", "experiments/cuda/check_wheel.py"]),
    ):
        require(re.fullmatch("[0-9a-f]{40}", commit), "Expected full commit IDs")
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(directory / f"{filename}.tar.gz"),
                        commit, "--", *paths], cwd=ROOT, check=True)
    wheel = directory / args.wheel.name
    shutil.copyfile(args.wheel, wheel)
    require(hashlib.sha256(wheel.read_bytes()).hexdigest() == args.sha256, "Wheel digest mismatch")
    print(f"STAGED wheel={wheel.name} sha256={args.sha256} release={args.commit} probe={args.probe}", flush=True)
    if not args.run:
        return
    import modal
    image = (modal.Image.from_registry(runtime["image"])
             .pip_install(*PACKAGES, extra_options="--break-system-packages")
             .add_local_dir(directory, remote_path="/inputs"))
    app = modal.App("torch2fmodel-wheel-isolation")
    start = time.monotonic()
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create("sleep", "180", app=app, image=image, gpu="L40S:2",
                                       cpu=(4, 4), memory=(16384, 16384), timeout=180)
        rc = None
        try:
            script = ('set -eu; cd /tmp; tar xzf /inputs/release.tar.gz; tar xzf /inputs/probe.tar.gz; '
                      'exec python -I -u experiments/cuda/modal_isolation.py worker "$@" 2>&1')
            process = sandbox.exec("sh", "-c", script, "isolation", f"/inputs/{wheel.name}",
                                   args.sha256, args.commit, args.probe)
            for line in process.stdout:
                print(line, end="", flush=True)
            rc = process.wait()
            require(rc == 0, "Isolation worker failed")
            return
        finally:
            sandbox.terminate()
            print(f"LEDGER app={app.app_id} sandbox={sandbox.object_id} gpu=L40S:2 modal={modal.__version__} "
                  f"image={runtime['image']} exit={rc} wall_seconds={time.monotonic()-start:.2f}", flush=True)
    # app.run() swallows Ctrl-C, so we get here only after one.
    raise KeyboardInterrupt


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--wheel", type=Path, required=True)
        parser.add_argument("--sha256", required=True)
        parser.add_argument("--commit", required=True, help="Release metadata and test commit")
        parser.add_argument("--probe", required=True, help="Independent isolation harness commit")
        parser.add_argument("--run", action="store_true")
        with tempfile.TemporaryDirectory() as tmp:
            launch(parser.parse_args(), Path(tmp))

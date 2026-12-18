"""Run the pinned first-slice PyTorch checks on CI or a warm devbox."""

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ["DEVBOX_OUT_DIR"]) if os.environ.get("DEVBOX_OUT_DIR") else None


def stage(name, command, *, cwd=ROOT, env=None, expected_code=0, expected_text=None):
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                timeout=1200, check=False)
        output = result.stdout
        code = result.returncode
        markers = [expected_text] if isinstance(expected_text, str) else (expected_text or ())
        ok = code == expected_code and all(marker in output for marker in markers)
    except (OSError, subprocess.TimeoutExpired) as error:
        output, code, ok = str(error), None, False
    row = {"stage": name, "passed": ok, "exit": code, "expected_exit": expected_code,
           "elapsed_seconds": round(time.monotonic() - started, 3)}
    if OUT is not None:
        (OUT / (name + ".log")).write_text(output)
        with (OUT / "first-slice.jsonl").open("a") as receipt:
            print(json.dumps(row), file=receipt)
    print(json.dumps(row), flush=True)
    if not ok:
        print(output[-2500:], flush=True)
    elif name in {"torch-smoke", "torch-reducers"} or os.environ.get("GITHUB_ACTIONS") == "true":
        print(output.rstrip(), flush=True)
    return ok


def run_torch(python):
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="")
    return (stage("torch-smoke", [python, HERE / "torch_smoke.py"], env=env)
            and stage("torch-reducers", [python, ROOT / "research/upstream-mov-reductions/replay_torch.py"],
                      env=env))


def main():
    if sys.argv[1:] not in ([], ["--torch-only"]):
        raise SystemExit("Only PyTorch checks remain in torch2fmodel; formal Lean/Rust checks live in verify2fmodel.")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return 0 if run_torch(sys.executable) else 1
    data_dir = os.environ.get("DEVBOX_DATA_DIR")
    # Plain jobs get the controller's checkout and scratch paths, without transfer directories.
    if OUT is None or not data_dir:
        plain_worker = (sys.platform == "linux" and Path.cwd() == ROOT == Path("/home/agent/src")
                        and os.environ.get("TMPDIR") == "/home/agent/tmp")
        if not (plain_worker and OUT is None and not data_dir):
            raise SystemExit("The standalone Torch smoke needs CI or a devbox worker.")
    if OUT is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "first-slice.jsonl").write_text("")
    with tempfile.TemporaryDirectory() as directory:
        venv = Path(directory) / "torch-venv"
        sync_env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(venv))
        ready = stage(
            "uv-sync",
            ["uv", "sync", "--locked", "--no-default-groups", "--no-install-project"],
            env=sync_env,
        )
        if ready:
            ready = run_torch(venv / "bin/python")
        return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())

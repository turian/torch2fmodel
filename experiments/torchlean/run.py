"""Build the pinned CPU checker and record each actually executed stage on devbox."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import tempfile
import threading
import time

from stage import PROJECT, TORCHLEAN

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["DEVBOX_DATA_DIR"])
OUT = Path(os.environ["DEVBOX_OUT_DIR"])
ALLOCATOR = (DATA / "allocator-only").is_file()
PROOF_ONLY = (DATA / "proof-only").is_file()
if PROOF_ONLY:
    DEADLINE = time.time() + 120
elif ALLOCATOR:
    DEADLINE = time.time() + 15 * 60
else:
    deadline = datetime.fromisoformat((DATA / "stop-at.txt").read_text().strip())
    if deadline.tzinfo is None:
        raise ValueError("stop-at.txt needs an explicit UTC offset")
    DEADLINE = deadline.timestamp()
LOCK = threading.Lock()


def record(stage, status, **details):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), stage=stage, status=status, **details)
    with LOCK, (OUT / "setup.jsonl").open("a") as f:
        print(json.dumps(row), flush=True)
        f.write(json.dumps(row) + "\n")


def run(stage, cmd, cwd, env=None, required_text=None, save_log=None):
    start = time.monotonic()
    seconds = DEADLINE - time.time()
    if seconds <= 0:
        record(stage, "SKIPPED", reason="wall-clock budget exhausted")
        return False
    record(stage, "STARTED", command=list(map(str, cmd)))
    with tempfile.TemporaryFile() as log:
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError as exc:
            record(stage, "BLOCKED", reason=str(exc))
            return False
        try:
            proc.wait(timeout=seconds)
            status = "PASS" if proc.returncode == 0 else "FAILED"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            status = "TIME_BUDGET"
        size = log.seek(0, os.SEEK_END)
        if save_log:
            limit = 256 * 1024
            log.seek(0)
            (OUT / save_log).write_bytes(log.read(limit))
            record(stage + " log", "OBSERVED", filename=save_log, bytes=size, complete=size <= limit)
        log.seek(max(0, size - 4000))
        tail = log.read().decode(errors="replace")[-3500:]
        if status == "PASS" and required_text is not None and required_text not in tail:
            status = "VERSION_MISMATCH"
        record(stage, status, seconds=round(time.monotonic()-start, 1), tail=tail)
        return status == "PASS"


def checkout(root, name, url, rev):
    path = DATA / (name + ".tar.gz")
    git = ["git", "-C", root]
    root.mkdir(parents=True)
    subprocess.run([*git, "init", "-q"], check=True)
    with tarfile.open(path) as pack:
        pack.extractall(root / ".git", filter="data")
    subprocess.run([*git, "fsck", "--full", "--strict", "--no-dangling", rev], check=True)
    subprocess.run([*git, "checkout", "-q", "--detach", rev], check=True)
    observed = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if observed != rev:
        raise ValueError(f"{name}: expected {rev}, got {observed}")
    subprocess.run([*git, "remote", "add", "origin", url], check=True)
    record("source " + name, "VERIFIED", commit=observed, fsck="full strict")


def install_python(work, py):
    if not run("venv", ["uv", "venv", "--python", "/usr/bin/python3", py.parent.parent], work):
        return False
    return run("PyTorch installation", ["uv", "pip", "install", "--python", py,
               "--only-binary", ":all:", "--require-hashes", "-r", HERE / "requirements.lock"], work)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "setup.jsonl").write_text("")
    if PROOF_ONLY:
        version = run("lean version", ["lean", "--version"], HERE, required_text="4.36.0")
        proof = run("standalone Lean bounds proof", ["lean", HERE / "BoundsSpec.lean"], HERE,
                    save_log="bounds-proof.log")
        return 0 if version and proof else 2
    os.environ.update(GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0", TORCHLEAN_REQUIRE_INTEROP="1",
                      CUDA_VISIBLE_DEVICES="", MATHLIB_NO_CACHE_ON_UPDATE="1")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        root = work / "TorchLean"
        py = work / "venv/bin/python"
        with ThreadPoolExecutor(max_workers=1) as worker:
            python_install = worker.submit(install_python, work, py)
            checkout(root, "TorchLean", PROJECT, TORCHLEAN)
            release = (root / "lean-toolchain").read_text().strip().split(":v", 1)[1]
            for exe in ("lean", "lake"):
                if not run(exe + " version", [exe, "--version"], root, required_text=release):
                    return 2
            manifest = json.loads((root / "lake-manifest.json").read_text())
            for entry in manifest["packages"]:
                name = entry["name"].strip("«»")
                checkout(root / ".lake/packages" / name, name, entry["url"], entry["rev"])
            env = dict(os.environ, PYTHONPATH=str(root / "python"), PATH=str(py.parent) + ":" + os.environ["PATH"])
            if ALLOCATOR:
                proof = run("standalone Lean bounds proof", ["lean", HERE / "BoundsSpec.lean"], root,
                            save_log="bounds-proof.log")
                from allocator import diagnose
                capture = worker.submit(lambda: python_install.result() and run(
                    "TorchLean Python capture", [py, HERE / "probe.py", "capture"], root, env,
                    save_log="capture.log"))
                native = diagnose(root, work, DATA, OUT, record, run)
                capture_ok = capture.result()
                return 0 if proof and capture_ok and native else 2
            # The same venv can exercise eager Torch while the native checker compiles.
            def frontend():
                if not python_install.result():
                    return False
                return run("PyTorch frontend", [py, HERE / "probe.py", "frontend"], root, env)
            eager = worker.submit(frontend)
            checker = run("Lake build", ["lake", "build", "verify", "TorchLean.NN.PyTorch.Export.IR",
                                         "TorchLean.NN.IR.Artifact", "TorchLean.NN.IR.Builder"], root)
            if not eager.result() or not checker:
                record("TorchLean capture and emit", "SKIPPED", reason="setup or eager control incomplete")
                return 2
            ok = run("checker and emitter", [py, HERE / "probe.py", "interop"], root, env)
            return 0 if ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        record("setup", "BLOCKED", reason=str(exc))
        raise SystemExit(2)

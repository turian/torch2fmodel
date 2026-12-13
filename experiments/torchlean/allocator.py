"""Run the exact upstream allocator target twice only when its literal compiler name is missing."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

MIMALLOC_SHA256 = "19a43af0645c57d348e729d5b31e23e912582911bb1047f795790834d3416221"


def diagnose(root, work, data, out, record, run):
    archive = data / "mimalloc-3.4.5.tar.gz"
    observed = hashlib.sha256(archive.read_bytes()).hexdigest()
    if observed != MIMALLOC_SHA256:
        raise ValueError(f"offline mimalloc archive checksum mismatch: {observed}")
    record("mimalloc source", "VERIFIED", sha256=observed, bytes=archive.stat().st_size)
    prefix = Path(subprocess.check_output(["lean", "--print-prefix"], text=True).strip())
    clang = prefix / "bin/clang"
    commands = {s: shutil.which(s) for s in ["c++", "g++", "clang++", "clang", "cc", "gcc"]}
    record("worker compiler inventory", "OBSERVED", path=os.environ["PATH"], commands=commands,
           lean_prefix=str(prefix), lean_clang=str(clang), lean_clang_exists=clang.is_file())
    env = dict(os.environ, TORCHLEAN_MIMALLOC_ARCHIVE=str(archive))
    target = ["lake", "build", "torchlean_allocator"]

    def build(label, environment):
        if not run(label, target, root, environment, save_log=label + ".log"):
            return False
        obj = root / ".lake/build/torchlean_allocator.o"
        receipt = json.loads(obj.with_suffix(".json").read_text())
        if (receipt["sourceSha256"] != observed or
                receipt["objectSha256"] != hashlib.sha256(obj.read_bytes()).hexdigest()):
            raise ValueError("allocator object or source differs from its upstream receipt")
        (out / "allocator-object.json").write_text(json.dumps(receipt, indent=2) + "\n")
        record(label + " object", "VERIFIED", sha256=receipt["objectSha256"], bytes=obj.stat().st_size)
        return True

    if build("allocator-baseline", env):
        return True
    baseline_log = out / "allocator-baseline.log"
    missing = "no candidate for c++ runs" in baseline_log.read_text(errors="replace") if baseline_log.exists() else False
    if not missing or not os.access(clang, os.X_OK):
        record("allocator-private-clang", "SKIPPED", reason="baseline did not report missing c++ or pinned clang unavailable")
        return False
    private = work / "private-bin"
    private.mkdir()
    (private / "c++").symlink_to(clang)
    env = dict(env, PATH=str(private) + ":" + env["PATH"])
    if not run("private clang version", ["c++", "--version"], root, env, save_log="clang-version.log"):
        return False
    # clang can find its own resources while still lacking the C++17 standard headers used
    # by mimalloc. Test that boundary before deciding whether this compiler is usable.
    source = work / "allocator-headers.cpp"
    source.write_text("#include <atomic>\n#include <lean/lean.h>\nstatic_assert(__cplusplus >= 201703L);\n"
                      "std::atomic<unsigned> value{0};\n")
    check = ["c++", "-std=c++17", "-x", "c++", "-I" + str(prefix / "include"),
             "-c", source, "-o", work / "allocator-headers.o"]
    if not run("C++17 allocator header probe", check, root, env, save_log="compiler-headers.log"):
        record("allocator-private-clang", "SKIPPED", reason="pinned clang failed C++17/header compile")
        return False
    return build("allocator-private-clang", env)

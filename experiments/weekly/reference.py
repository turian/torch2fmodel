"""Compare fixed and fresh signals with McGill and name each failure without its inputs."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

DRIVER = Path(__file__).resolve().parents[1] / "octave-fuzz/fuzz_driver.py"
EXAMPLES = 200
# Two of these fit in the workflow step's limit, so we can report a hang ourselves.
# Hypothesis can spend five minutes shrinking a difference before it reports one.
LIMIT = 900


def stop(kind, where):
    """Exit 1 for a numerical difference and 2 for a missing measurement."""
    difference = kind == "numerical difference"
    print("FAIL" if difference else "NOT MEASURED", f"{kind} in {where}", file=sys.stderr, flush=True)
    raise SystemExit(1 if difference else 2)


def explain(log, returncode, reported=False):
    """Name a failure from fixed words only. The log itself stays private."""
    def raised(names):
        return re.search(rf"^[\s|+]*(?:[\w.]+\.)?(?:{names})\b", log, re.M)

    # The driver prints this line even when a NaN keeps it from writing its report.
    # An unstable difference raises the error by name instead.
    if (re.search(r"^STAGE_DONE .*\bdivergences=[1-9]", log, re.M)
            or raised("DifferentialDivergenceError")):
        return "numerical difference"
    if returncode is None or raised("WorkerTimeoutError"):
        return "timeout"
    if not re.search(r"^STAGE ", log, re.M) or "in parse_ready_line" in log:
        return "setup failure"
    if raised("WorkerError|ProtocolError|WorkerEvalError|StderrLimitError|BrokenPipeError"):
        return "worker crash"
    if returncode < 0:
        return "driver killed by a signal"
    # A finished report without a difference means that a control or a coverage check failed.
    if reported or raised("AssertionError|StateLeakageError|PlantedControlDivergenceError|IncompleteFuzzRunError"):
        return "failed control or incomplete coverage"
    return "driver error"


def campaign(directory, mode, seed):
    report, log = directory / f"{mode}.json", directory / f"{mode}.log"
    cmd = [
        sys.executable, "-I", str(DRIVER), "--mode", mode, "--seed", str(seed),
        "--examples", str(EXAMPLES), "--scorer-commit", os.environ.get("GITHUB_SHA", "local"),
        "--output-json", str(report),
    ]
    print("Checking", mode, "with seed", seed, flush=True)
    with log.open("w") as out:
        try:
            returncode = subprocess.run(cmd, stdout=out, stderr=out, timeout=LIMIT).returncode
        except subprocess.TimeoutExpired:
            returncode = None
    if returncode != 0:
        text = log.read_text(errors="replace")
        stages = re.findall(r"^STAGE ([a-z-]+):", text, re.M)
        stop(explain(text, returncode, report.is_file()), f"{mode}, stage {stages[-1] if stages else 'startup'}")
    hunt = json.loads(report.read_text())["hunt"]
    # A nonzero McGill feature shows that its averaging ran. Clip length does not.
    counts = {key: hunt[key] for key in ("executed_examples", "active_adb_examples", "active_mod_examples")}
    print(json.dumps(counts), flush=True)
    if counts["executed_examples"] != EXAMPLES or not all(counts.values()):
        stop("failed control or incomplete coverage", f"{mode}, stage hunt")


def main():
    if sys.argv[1:2] == ["replay"]:
        # reference.py replay PRIVATE_DIRECTORY SEED
        directory = Path(sys.argv[2])
        directory.mkdir(mode=0o700, parents=True)
        campaign(directory, "hunt", int(sys.argv[3]))
        return
    with TemporaryDirectory() as tmp:
        campaign(Path(tmp), "all", 20260417)
        campaign(Path(tmp), "hunt", int(os.environ["GITHUB_RUN_ID"]))


if __name__ == "__main__":
    main()

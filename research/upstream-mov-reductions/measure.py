"""Measure only original upstream MOV reductions on the preregistered inputs."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures.json"
MOVS_SHA256 = "df44b895f31f395df7ab26b355a78bc3913a9c51c0359eafb8bf6a441ca94b1b"
ENGINES = ("McGill", "PyEvalAudio")


def instrument_py_eval(path):
    """Insert fixture bindings just before the two fused upstream reductions."""
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != MOVS_SHA256:
        raise ValueError("unexpected PyEvalAudio MOVs.py digest")
    source = original.decode()
    for anchor, binding in (
        ("MAdiff1B = np.sum(Mdiff1bTilde * W1B, axis=2)", "Mdiff1bTilde, W1B = self.fixture"),
        ("indices = np.where(Pb > 0.5)", "Pb, Qb = self.fixture"),
    ):
        line = "        " + anchor
        if source.count(line) != 1:
            raise ValueError(f"ambiguous upstream instrumentation site {anchor!r}")
        source = source.replace(line, "        " + binding + "\n" + line)
    module = {"__name__": "upstream_movs"}
    exec(compile(source, str(path), "exec"), module)
    return module["Mixin"]


def py_eval(mixin, fixture):
    import numpy as np

    # The two upstream methods also compute unrelated quantities. Four carrier
    # frames satisfy the sibling sliding-window MOV. None enters the target.
    carrier = np.ones((2, 1, 4))
    state = SimpleNamespace(N500ms=24, E_IN=1.0, dB10=lambda x: 10 * np.log10(x))
    if "x" in fixture:
        state.fixture = tuple(np.asarray(fixture[k])[:, None, :] for k in ("x", "w"))
        return float(mixin.compute_modulationChanges(state, carrier, carrier, carrier, 24)[1])
    state.fixture = tuple(np.asarray(fixture[k]) for k in ("p", "q"))
    # Different positive excitation levels keep dummy precursor arithmetic finite.
    return float(mixin.detectionProbability(state, carrier * 10, carrier * 11)[1])


def disagreements(fixtures, rows):
    """Require the Kabal profile from each engine and direct agreement between them."""
    observed = {(row["case"], row["engine"]): row["observed"] for row in rows}
    found = []
    for case, fixture in fixtures.items():
        values = [observed[case, engine] for engine in ENGINES]
        for engine, value in zip(ENGINES, values, strict=True):
            if not math.isclose(value, fixture["kabal"], rel_tol=0, abs_tol=1e-6):
                found.append(f"{case} {engine}: {value!r}, expected the Kabal value {fixture['kabal']!r}")
        if not math.isclose(*values, rel_tol=0, abs_tol=1e-12):
            found.append(f"{case}: the engines disagree, {values[0]!r} and {values[1]!r}")
    return found


def main(mcgill_dir, movs_path):
    mixin = instrument_py_eval(movs_path)
    fixtures = json.loads(FIXTURES.read_text())
    rows = []
    for case, fixture in fixtures.items():
        mcgill_value = float(subprocess.check_output([
            "octave-cli", "--quiet", "--no-init-file", "--no-site-file", "--no-history",
            str(HERE / "mcgill.m"), str(mcgill_dir), str(FIXTURES), case,
        ], text=True).strip())
        for engine, value in zip(ENGINES, (mcgill_value, py_eval(mixin, fixture)), strict=True):
            matches = {profile: math.isclose(value, fixture[profile], rel_tol=0, abs_tol=1e-6)
                       for profile in ("kabal", "all_valid")}
            row = {"case": case, "engine": engine, "observed": value, **matches}
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("| Case | Engine | MOV | Kabal | All-valid-frame reading |\n"
                  "|---|---|---:|---|---|", file=out)
            for row in rows:
                print("| {case} | {engine} | {observed!r} | {kabal} | {all_valid} |".format(**row), file=out)
    found = disagreements(fixtures, rows)
    for message in found:
        print("MISMATCH", message, flush=True)
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:])))

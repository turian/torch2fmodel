"""Capture inputs and outputs of two real McGill temporal-spreading updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1] / "six-pairs"
sys.path.insert(0, str(SIX))
from alternatives import extract
from fixture import write_signal


def before(text, marker, hook):
    if text.count(marker) != 1:
        raise ValueError(f"Cannot locate unique probe point {marker!r}")
    return text.replace(marker, hook + "\n" + marker)


def install_probe(source, excitation=False):
    driver = source / "PQevalAudio.m"
    text = before(driver.read_text(), "        [MOVI(j+1), Fmem(j+1)] = PQeval",
                  "        global capture_start capture_channel;\n"
                  "        capture_start = StartS(1) + is - Nadv; capture_channel = j;")
    driver.write_text(text)
    core = source / "CB/PQeval.m"
    text = before(core.read_text(), "[Ehs(1,:), Fmem.TDS.Ef(1,:)]",
                  "global capture_signal; capture_signal = 0;")
    text = before(text, "[Ehs(2,:), Fmem.TDS.Ef(2,:)]", "capture_signal = 1;")
    text = before(text, "% Time domain smoothing\nfor", "capture_previous = Ef;")
    # PQ_timeSpread is the final local function in the pinned source. Observe
    # the actual persistent coefficient and updated arrays after its original loop.
    if not text.rstrip().endswith("Ehs(m+1) = max(Ef(m+1), Es(m+1));\nend"):
        raise ValueError("Unexpected end of PQ_timeSpread")
    text += """
global capture_start capture_channel capture_signal;
if capture_channel == 0 && (capture_start == 0 || capture_start == 1024)
    rows = [(0:Nc-1); a; Es; capture_previous; Ef; Ehs];
    fmt = sprintf('STATE_ROW %d %d ', capture_start, capture_signal);
    fid = fopen(getenv('TEMPORAL_ROWS'), 'at');
    assert(fid >= 0);
    fprintf(fid, [fmt '%d %.17g %.17g %.17g %.17g %.17g\\n'], rows);
    fclose(fid);
end
"""
    if excitation:
        marker = "Es(2,:) = PQSpreadCB (E(2,:), Version);"
        if text.count(marker) != 1:
            raise ValueError("Cannot locate unique frequency-spreading output")
        probe = (HERE.parent / "excitation/probe.m").read_text()
        text = text.replace(marker, marker + "\n" + probe)
    core.write_text(text)


def run(source, shims, env):
    proc = subprocess.run(["octave", "--quiet", "--no-gui", "--norc", "--path", shims,
                           HERE / "capture.m"], cwd=source, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-4000:])
    return proc.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-trace", type=Path, help="write the observed TSV to this path")
    parser.add_argument("--excitation", type=Path, help="also emit frequency-spreading checkpoints")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = extract("mcgill", tmp) / "PQevalAudio"
        shims = tmp / "shims"
        shims.mkdir()
        for name in ("wavread.m", "mcgill_compat.m"):
            shutil.copyfile(SIX / name, shims / name)
        (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
        (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
        ref, test = tmp / "ref.wav", tmp / "test.wav"
        write_signal(ref, False)
        write_signal(test, True)
        env = dict(os.environ, TEMPORAL_REF=str(ref), TEMPORAL_TEST=str(test),
                   TEMPORAL_MOVS=str(tmp / "movs.mat"), TEMPORAL_ROWS=str(tmp / "rows.txt"),
                   EXCITATION_ROWS=str(tmp / "excitation.txt"))
        plain = run(source, shims, env)
        install_probe(source, excitation=bool(args.excitation))
        tracked = run(source, shims, env)

        def movs(output):
            rows = [line for line in output.splitlines() if line.startswith("RESULT ")]
            if len(rows) != 1:
                raise ValueError("Expected one pair of full-precision MOVs")
            return rows[0]

        if movs(plain) != movs(tracked):
            raise ValueError("Full precision final MOVs changed under instrumentation")
        rows = [line.removeprefix("STATE_ROW ").split()
                for line in (tmp / "rows.txt").read_text().splitlines()]
        indices = [tuple(map(int, row[:3])) for row in rows]
        if indices != [(i, s, b) for i in (0, 1024) for s in (0, 1) for b in range(109)]:
            raise ValueError(f"Incomplete trace: {len(rows)} rows, beginning {indices[:2]}")
        receipt = "".join("\t".join(row) + "\n" for row in rows)
        if args.write_trace:
            args.write_trace.write_text(receipt)
        elif receipt != (HERE / "mcgill-v1r0.tsv").read_text():
            raise ValueError("McGill per-band trace differs from the committed fixture")
        if args.excitation:
            subprocess.run(["octave", "--quiet", "--no-gui", "--norc",
                            HERE.parent / "excitation/single_bins.m"],
                           env=dict(env, MCGILL_SOURCE=str(source)), check=True, timeout=60)
            shutil.copyfile(tmp / "excitation.txt", args.excitation)
        print(json.dumps({"preserved_all_mov_precursors": True, "full_precision_movs": movs(plain),
                          "frame_starts": [0, 1024], "signals": ["reference", "test"],
                          "channel": "left", "bands": 109, "rows": len(rows),
                          "trace_sha256": hashlib.sha256(receipt.encode()).hexdigest()}))


if __name__ == "__main__":
    main()

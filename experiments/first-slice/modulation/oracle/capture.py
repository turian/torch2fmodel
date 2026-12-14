"""Capture modulation in the original McGill driver on the synthetic preroll fixture."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
FIRST_SLICE = HERE.parents[1]
SIX = FIRST_SLICE.parent / "six-pairs"
sys.path.insert(0, str(SIX))
from alternatives import ARCHIVES, extract
sys.path.insert(0, str(FIRST_SLICE / "temporal"))
from fixture import write_signal


def insert(source, marker, before="", after=""):
    text = source.read_text()
    if text.count(marker) != 1:
        raise ValueError(f"Expected one {marker!r} in {source.name}")
    source.write_text(text.replace(marker, before + marker + after))


def instrument(source):
    insert(source / "PQevalAudio.m", "        [MOVI(j+1), Fmem(j+1)] = PQeval",
           before="        global oracle_frame oracle_relative oracle_channel;\n"
                  "        oracle_frame = is / Nadv - 1; oracle_relative = i; oracle_channel = j;\n")
    core = source / "CB/PQeval.m"
    insert(core, "[M, ERavg, Fmem.Env] = PQModPatt (Es, Fmem.Env);",
           before="oracle_incoming = Fmem.Env;\n")
    insert(core, "MOVI.MDiff = PQmovModDiffB (M, ERavg);",
           after="\nglobal oracle_frame oracle_relative oracle_channel;\n"
                 "observe(oracle_frame, oracle_relative, oracle_channel, Es, Ehs, "
                 "oracle_incoming, Fmem.Env, M, MOVI.MDiff);")
    insert(source / "MOV/PQavgMOVB.m", "Ndel = max (0, N500ms - Nwup);",
           after="\nglobal oracle_clock; oracle_clock(end+1,:) = [Nwup, Ndel];")


def native(source, shims, temp, mode):
    env = dict(os.environ, MODULATION_REF=str(temp / "ref.wav"),
               MODULATION_TEST=str(temp / "test.wav"), MODULATION_MODE=mode,
               MODULATION_DIR=str(temp))
    proc = subprocess.run(["octave", "--quiet", "--no-gui", "--norc", "--path", shims,
                           HERE / "native.m"], cwd=source, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if proc.returncode:
        raise RuntimeError(f"Octave {mode} run failed:\n{proc.stdout[-4000:]}")
    matches = re.findall(r"^FEATURE_BITS ([a-fA-F0-9]{16}) ([a-fA-F0-9]{16})$", proc.stdout, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected two native MOV bit strings in {mode}")
    return dict(zip(("adb", "avg_mod_diff1"), matches[0])), proc.stdout


def check_order(path, dimensions):
    count = 0
    with path.open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row, expected in itertools.zip_longest(reader, dimensions):
            if row is None or expected is None:
                raise ValueError(f"Missing or extra row in {path.name} at {count}")
            observed = tuple(int(v) for v in row[:len(expected)])
            if observed != expected:
                raise ValueError(f"{path.name} row {count}: {observed} != {expected}")
            count += 1
    return count


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(output):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = extract("mcgill", tmp) / "PQevalAudio"
        shims = tmp / "shims"
        shims.mkdir()
        for name in ("wavread.m", "mcgill_compat.m"):
            shutil.copyfile(SIX / name, shims / name)
        shutil.copyfile(HERE / "observe.m", shims / "observe.m")
        (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
        (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
        write_signal(tmp / "ref.wav", False)
        write_signal(tmp / "test.wav", True)
        prior = json.loads((FIRST_SLICE / "results/mcgill-trace-49228900211.json").read_text())["sustained"]
        if (digest(tmp / "ref.wav"), digest(tmp / "test.wav")) != (prior["reference_sha256"], prior["test_sha256"]):
            raise ValueError("Regenerated waveforms differ from the historical sustained fixture")
        pristine, _ = native(source, shims, tmp, "pristine")
        instrument(source)
        bands = tmp / "bands.tsv"
        rows = tmp / "rows.tsv"
        bands.write_text("frame\trelative_frame\tchannel\tstream\tband\tes\tehs\tin_ese\t"
                         "in_de\tin_eavg\tout_ese\tout_de\tout_eavg\tpattern\n")
        rows.write_text("frame\trelative_frame\tchannel\tmt1b\twt\n")
        observed, messages = native(source, shims, tmp, "observed")
        if observed != pristine:
            raise ValueError(f"Instrumentation changed the native feature bits: {pristine} to {observed}")
        clocks = re.findall(r"^MODULATION_CLOCK (\d+) (\d+)$", messages, re.M)
        if clocks != [("1", "23")]:
            raise ValueError(f"Unexpected observed modulation warmup and skip {clocks}")
        warmup, skip = map(int, clocks[0])
        channels = [(f, f-1, c) for f in range(25) for c in range(2)]
        n_channels = check_order(rows, channels)
        n_bands = check_order(bands, ((*key, s, b) for key in channels
                                      for s in range(2) for b in range(109)))
        receipt = dict(archive_sha256=ARCHIVES["mcgill"][0], reference_sha256=prior["reference_sha256"],
                       test_sha256=prior["test_sha256"], first_retained_frame=1,
                       first_eligible_frame=1 + skip, last_captured_frame=24,
                       warmup_argument=warmup, modulation_skip=skip, band_rows=n_bands,
                       channel_rows=n_channels, feature_bits=observed, pristine_feature_bits=pristine,
                       pristine_precursors_equal=True, bands_sha256=digest(bands), rows_sha256=digest(rows),
                       octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0])
        output.mkdir(parents=True, exist_ok=True)
        for path in (bands, rows):
            shutil.copyfile(path, output / path.name)
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)

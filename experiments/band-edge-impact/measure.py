"""Measure the effect of three tabulated band edges with the original Octave scorer."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "first-slice/mcgill"))
from trace import ARCHIVES, DATA, MANIFEST, SASSEC, SIX_PAIRS, extract, run

TABLE = Path("CB/PQCB.m")
NATIVE_HASH = "ef58f40de9251675aca364651ca9ef4ed925f246ecdeaf6cc2a44b0a4e28cbc4"
THREE_EDGE_HASH = "dfddf2393e9a1b31a7ea6dc0491f2d7def83b57a11f0c03d2279ae2878e641ce"
EDITS = [(b"933.113", b"933.119"), (b"3853.817", b"3853.348"), (b"4643.482", b"4616.482")]


def change_edges(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != NATIVE_HASH:
        raise ValueError("Unexpected original PQCB.m")
    for old, new in EDITS:
        if data.count(old) != 1:
            raise ValueError(f"Unexpected count of {old!r} in original table")
        data = data.replace(old, new)
    if hashlib.sha256(data).hexdigest() != THREE_EDGE_HASH:
        raise ValueError("Unexpected three-edge PQCB.m")
    path.write_bytes(data)


def stage_audio(folder):
    corpus = DATA / "SASSEC.zip"
    with corpus.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SASSEC:
            raise ValueError("SASSEC archive digest mismatch")
    with zipfile.ZipFile(corpus) as archive:
        for name in {case[role] for case in MANIFEST["cases"] for role in ("reference", "test")}:
            wav = archive.read("SASSEC/Signals/" + name)
            if hashlib.sha256(wav).hexdigest() != MANIFEST["sha256"][name]:
                raise ValueError(f"Unexpected waveform {name}")
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(wav)


def prepare_shims(source):
    shims = source.parent / "shims"
    shims.mkdir()
    for name in ("wavread.m", "mcgill_compat.m"):
        shutil.copyfile(SIX_PAIRS / name, shims / name)
    (shims / "PQModPatt.m").symlink_to(source / "Patt/PQmodPatt.m")
    (shims / "PQSpreadCB.m").symlink_to(source / "CB/PQspreadCB.m")
    return shims


def band_control(source):
    # Octave indices are one-based. The zero-based bin under test is 198, band 70.
    expr = ("addpath(genpath(pwd)); p = zeros(1,1025); p(199) = 1; "
            "g = PQgroupCB(p,'Basic'); printf('%.17g\\n',g(71));")
    return float(subprocess.check_output(
        ["octave", "--quiet", "--no-gui", "--norc", "--eval", expr], cwd=source, text=True))


def evaluate(source, shims, ref, test):
    bits = run(source, shims, ref, test, "original")["feature_bits"]
    adb, mod = (struct.unpack(">d", bytes.fromhex(word))[0] for word in bits)
    raw = 56.1345 / (1 + (-0.0282 * mod - 0.8628) ** 2) - 27.1451 * adb + 86.3515
    if not all(map(math.isfinite, (adb, mod, raw))):
        raise ValueError(f"Non-finite score for {ref}/{test}")
    return bits, dict(adb=adb, avg_mod_diff1=mod, raw=raw, clipped=min(100.0, max(0.0, raw)))


def measure(tmp):
    native = extract("mcgill", tmp) / "PQevalAudio"
    edited = tmp / "three-edge/PQevalAudio"
    shutil.copytree(native, edited)
    change_edges(edited / TABLE)
    original_shims, edited_shims = prepare_shims(native), prepare_shims(edited)
    control = [band_control(source) for source in (native, edited)]
    if not (0.0 < control[0] < 1.0 and control[1] == 1e-12):
        raise ValueError(f"Single-bin control failed: {control}")
    stage_audio(tmp)
    receipt = HERE.parent / "first-slice/results/mcgill-trace-49228900211.json"
    archive = {(r["reference"], r["test"]): r["original_reducer_bits"]
               for r in json.loads(receipt.read_text())["anchors"]}

    def compare(case):
        ref, test = case["reference"], case["test"]
        bits, baseline = evaluate(native, original_shims, tmp / ref, tmp / test)
        _, changed = evaluate(edited, edited_shims, tmp / ref, tmp / test)
        if bits != archive[ref, test] or f"{baseline['clipped']:.3f}" != case["target"]:
            raise ValueError(f"Historical anchor mismatch for {test}: {bits}, {baseline}")
        if ref == test and any(row["adb"] != 0 or row["avg_mod_diff1"] != 0 or row["clipped"] != 100
                               for row in (baseline, changed)):
            raise ValueError("Identity control failed")
        return dict(reference=ref, test=test, native=baseline, three_edges=changed,
                    delta={key: changed[key] - baseline[key] for key in baseline})

    with ThreadPoolExecutor(max_workers=3) as workers:
        pairs = list(workers.map(compare, MANIFEST["cases"]))
    return dict(octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
                mcgill_archive=ARCHIVES["mcgill"][0], sassec_archive=SASSEC,
                native_table=NATIVE_HASH, three_edge_table=THREE_EDGE_HASH,
                band_70_at_unit_bin_198=control, pairs=pairs)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        result = measure(Path(temp))
    print("BAND_EDGE_RESULT " + json.dumps(result, allow_nan=False), flush=True)

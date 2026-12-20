"""Observe the same mono PCM16 pairs with two pinned PQevalAudio drivers.

Pipe score-laws full-clip-inputs into this script on an Octave worker.
Only use a local McGill archive. Stage the changed driver in a disposable copy.
"""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "octave-fuzz"))
from mcgill import stage_mcgill

ORIGINAL = "4d6ab4f170a82a678b53aec5740bd2acec6337ac13dace368f46ff15fe4a304e"
ADAPTED = "bb41aad811eff5cbcbd72b9812a30c0b9e2f6ee0b080f81a8e08c729fb3cbf53"

# PQevalAudio prints rounded MOVs. Recover their full precision from its
# own stored precursors and cross-check the driver's displayed values.
OCTAVE = r"""
more off; fftw('threads', 1); fftw('planner', 'estimate');
addpath(genpath(pwd), '-end');
global MOVC PQopt;
for i = 0:(NUM_PAIRS - 1)
    r = sprintf('%d-reference.wav', i);
    d = sprintf('%d-estimate.wav', i);
    trace = evalc('PQevalAudio(r, d);');
    start = 0;
    if PQopt.DataBounds
        token = regexp(trace, 'PEAQ Data Boundaries: ([0-9]+) ', 'tokens', 'once');
        start = floor(str2double(token{1}) / 1024);
    endif
    m = PQavgMOVB(MOVC, 1, start);
    assert(strcmp(regexp(trace, 'ADBB:\s*(\S+)', 'tokens','once'){1}, sprintf('%g',m(5))));
    assert(strcmp(regexp(trace, 'AvgModDiff1B:\s*(\S+)', 'tokens','once'){1}, sprintf('%g',m(7))));
    printf('ROW %d %d %.17g %.17g\n', i, columns(MOVC.MDiff.Mt1B), m(7), m(5));
endfor
"""


def samples(pair, key):
    values = pair[key]
    if not isinstance(values, list) or not values or any(type(x) is not int for x in values):
        raise ValueError("Expected mono PCM16 samples")
    data = array("h", values)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def observe(archive, root, pairs, *, adapted):
    source, shims = stage_mcgill(archive, root)
    driver = source / "PQevalAudio.m"
    if adapted:
        data = driver.read_bytes()
        for old, new in ((b"PQopt.DataBounds = 1;", b"PQopt.DataBounds = 0;"),
                         (b"Lim = [Starts(1),", b"Lim = [StartS(1),")):
            if data.count(old) != 1:
                raise ValueError("Unexpected PQevalAudio driver")
            data = data.replace(old, new)
        driver.write_bytes(data)
    if sha256(driver.read_bytes()).hexdigest() != (ADAPTED if adapted else ORIGINAL):
        raise ValueError("Wrong driver digest")

    for i, pair in enumerate(pairs):
        for key, pcm in pair.items():
            with wave.open(str(source / f"{i}-{key}.wav"), "wb") as stream:
                stream.setparams((1, 2, 48_000, len(pcm) // 2, "NONE", "NONE"))
                stream.writeframes(pcm)
    result = subprocess.run(
        ["octave-cli", "--quiet", "--no-init-file", "--path", str(shims),
         "--eval", OCTAVE.replace("NUM_PAIRS", str(len(pairs)))],
        check=True, cwd=source, text=True, stdout=subprocess.PIPE, timeout=120,
    )
    rows = []
    for line in result.stdout.splitlines():
        if not line.startswith("ROW "):
            continue
        _, index, count, modulation, detection = line.split()
        if int(index) != len(rows):
            raise ValueError("Unexpected Octave row order")
        mod, adb = float(modulation), float(detection)
        # Apply the same published April 2020 calibration to both observations.
        raw = 56.1345 / (1 + (-0.0282 * mod - 0.8628) ** 2) - 27.1451 * adb + 86.3515
        pair = pairs[len(rows)]
        rows.append(dict(reference_sha256=sha256(pair["reference"]).hexdigest(),
                         estimate_sha256=sha256(pair["estimate"]).hexdigest(),
                         retained=int(count), avg_mod_diff_1b=mod, adb_b=adb,
                         raw=raw, clipped=min(100., max(0., raw))))
    if len(rows) != len(pairs):
        raise ValueError("Missing Octave observation")
    return rows


def main():
    archive = Path(sys.argv[1]).resolve(strict=True)
    pairs = []
    for line in sys.stdin:
        pair = json.loads(line)
        if pair.get("compare_schedules") is not True or pair.get("normalized"):
            raise ValueError("Expected a schedule comparison on PCM16")
        inputs = {key: samples(pair, key) for key in ("reference", "estimate")}
        if len(inputs["reference"]) != len(inputs["estimate"]):
            raise ValueError("Unequal sample counts")
        pairs.append(inputs)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = observe(archive, root / "historical", pairs, adapted=False)
        full = observe(archive, root / "adapted", pairs, adapted=True)
    for a, b in zip(old, full, strict=True):
        print(json.dumps(dict(profile="full_clip_audiolabs2020", historical=a, full_clip=b),
                         allow_nan=False))


if __name__ == "__main__":
    main()

"""Build the ordered six-pair operands and compare native physical-EOF reductions."""
import json
import math
from pathlib import Path
import struct
import wave


def score(words):
    adb, mod = (struct.unpack(">d", bytes.fromhex(word))[0] for word in words)
    raw = 56.1345 / (1 + (-0.0282 * mod - 0.8628) ** 2) - 27.1451 * adb + 86.3515
    if not all(math.isfinite(x) for x in (adb, mod, raw)):
        raise ValueError(f"Nonfinite reduced features: {words}")
    return {"adb": adb, "avg_mod_diff1": mod, "raw": raw, "clipped": min(100., max(0., raw))}


def analyze(tmp, case, historical, overlap, original, output, py_score):
    # The historical run includes a same-call native reduction on complete reads.
    native = historical["complete"]
    lengths = []
    for path in (case["reference"], case["test"]):
        with wave.open(str(tmp / path)) as wav:
            lengths.append(wav.getnframes())
    first, last = historical["driver_frame_limits"]
    start = overlap["driver_frame_limits"][0]
    historical_frames = list(range(first, last + 1))
    absolute = [i for i in historical_frames if all(i*1024 + 2048 <= n for n in lengths)]
    padding = [max(0, last*1024 + 2048 - n) for n in lengths]
    if (lengths != native["length"] or padding != native["final_padding"]
            or absolute != native["frames"] or historical["stored_frames"] != historical_frames):
        raise ValueError(f"Physical read classification disagrees with Octave for {case['test']}")
    earlier = (output / "overlap.tsv").read_text().splitlines()
    original_rows = (output / "historical.tsv").read_text().splitlines()
    if ([int(row.split("\t")[0]) for row in earlier] != list(range(start, last + 1))
            or earlier[first-start:] != original_rows):
        raise ValueError(f"Shared ordered binary64 operands differ in {case['test']}")
    if not any(padding) and native["feature_bits"] != original:
        raise ValueError("Complete-frame control changed features without removing any frame")
    if case["reference"] == case["test"] and score(native["feature_bits"])["clipped"] != 100.:
        raise ValueError("Identity control changed")
    return {
        "reference": case["reference"], "test": case["test"], "samples": lengths,
        "last_read_start": last*1024, "last_read_right_padding": padding,
        "historical": {"first": first, "last": last, "warmup": historical["averager_warmup_argument"],
                       "feature_bits": original},
        "earlier_start": {"first": start, "last": last, "warmup": overlap["averager_warmup_argument"],
                          "feature_bits": overlap["feature_bits"]},
        "complete_only": {"first": first, "last": absolute[-1],
                          "warmup": historical["averager_warmup_argument"], "feature_bits": native["feature_bits"]},
        "pyeval_clipped": py_score,
    }


def save(records, tmp, out, six):
    rows = ["case\tframe\tmt_left\tmt_right\twt_left\twt_right\tpc\tqc\n"]
    for i, case in enumerate(records):
        path = tmp / case["test"]  # One waveform can be a test as well as a reference.
        data = path.with_suffix(".trace") / "overlap.tsv"
        rows.extend(f"{i}\t{line}" for line in data.read_text().splitlines(keepends=True))
    out.mkdir(exist_ok=True, parents=True)
    tsv = out / "sassec-reducer-inputs.tsv"
    tsv.write_text("".join(rows))
    manifest = out / "sassec-reducer-arms.json"
    manifest.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    for path in (tsv, manifest):
        golden = six.parent / "first-slice/results" / path.name
        if golden.exists() and path.read_bytes() != golden.read_bytes():
            raise ValueError(f"Fresh native values differ from {golden}")
    # These inputs and arms are used by the Torch port; only state decisions get logged.
    print("EOF_ARMS " + json.dumps(records, allow_nan=False), flush=True)

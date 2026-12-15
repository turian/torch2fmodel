"""Compare Torch and native MOVs on all three observed policies for each SASSEC pair."""
import csv
import json
import math
import struct
from pathlib import Path

import torch

from torch2fmodel.reducers import adb_b, avg_mod_diff_1b


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def decode(word):
    return struct.unpack(">d", bytes.fromhex(word))[0]


def main():
    arms = json.loads((RESULTS / "sassec-reducer-arms.json").read_text())
    manifest = json.loads((HERE.parents[1] / "six-pairs/inputs.json").read_text())
    if [(a["reference"], a["test"]) for a in arms] != [(p["reference"], p["test"]) for p in manifest["cases"]]:
        raise ValueError("Mismatch in the ordered list of six reference/test signals")
    with (RESULTS / "sassec-reducer-inputs.tsv").open() as f:
        rows = iter(csv.reader(f, delimiter="\t"))
        if next(rows) != ["case", "frame", "mt_left", "mt_right", "wt_left", "wt_right", "pc", "qc"]:
            raise ValueError("Unexpected precursor columns")
        errors = [0., 0.]
        measurements = 0
        for i, case in enumerate(arms):
            start, end = case["earlier_start"]["first"], case["earlier_start"]["last"]
            operands = []
            for k in range(start, end + 1):
                row = next(rows, [])
                if len(row) != 8 or row[:2] != [str(i), str(k)]:
                    raise ValueError(f"Missing, repeated or reordered frame {k} in pair {i}")
                operands.append([decode(word) for word in row[2:]])
            matrix = torch.tensor(operands, dtype=torch.float64).T
            for name in ("historical", "earlier_start", "complete_only"):
                arm = case[name]
                if not start <= arm["first"] <= arm["last"] <= end:
                    raise ValueError(f"Invalid {name} retained interval in pair {i}")
                x = matrix[:, arm["first"]-start:arm["last"]-start+1]
                features = [adb_b(x[4], x[5]).item(),
                            avg_mod_diff_1b(x[:2], x[2:4], warmup_frames=arm["warmup"]).item()]
                for j, (actual, word) in enumerate(zip(features, arm["feature_bits"], strict=True)):
                    expected = decode(word)
                    if not math.isclose(actual, expected, rel_tol=0., abs_tol=1e-12):
                        raise ValueError(f"Pair {i}, {name}, MOV {j}: native={expected} torch={actual}")
                    errors[j] = max(errors[j], abs(actual - expected))
                    measurements += 1
        if next(rows, None) is not None:
            raise ValueError("Unexpected trailing precursor rows")
    print(f"Six-pair replay: {measurements} MOVs, max errors ADBB={errors[0]!r}, AvgModDiff1B={errors[1]!r}")


if __name__ == "__main__":
    main()

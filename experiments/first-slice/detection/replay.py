"""Compare supplied native Ehs rows with the Torch detector and ordered stereo pooling."""
import argparse
import json
from pathlib import Path
import struct

import torch

from torch2fmodel.detection import mcgill_detection, pool_detection


def read_row(lines, key, width):
    row = next(lines, "").split()
    if row[:len(key)] != key or len(row) != len(key) + width:
        raise ValueError(f"Expected {key} with {width} values; got {row[:len(key)]}")
    return [struct.unpack(">d", bytes.fromhex(word))[0] for word in row[len(key):]]


def compare(name, actual, expected, atol=0., rtol=0., operands=None):
    if actual.shape != expected.shape:
        raise ValueError(f"{name}: shape {actual.shape} vs native {expected.shape}")
    if actual.dtype == torch.bool or (atol == 0 and rtol == 0):
        unequal = actual != expected
    else:
        unequal = (~torch.isfinite(actual) | ~torch.isfinite(expected)
                   | ((actual - expected).abs() > atol + rtol * expected.abs()))
    if unequal.any():
        index = tuple(unequal.nonzero()[0].tolist())
        message = f"{name}: at {index} got {actual[index].item()}, expected {expected[index].item()}"
        if operands is not None:
            ref, test = (x[index].item() for x in operands)
            message += f"; Ehs reference {ref!r}, test {test!r}"
        raise ValueError(message)


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def frame(lines, label, number):
    values = [[read_row(lines, ["D", label, str(number), str(ch), str(band)], 8)
               for band in range(109)] for ch in range(2)]
    native = tensor(values)
    pc, qc = read_row(lines, ["P", label, str(number)], 2)
    ref, test, signed, level, sensitivity, trunc, probability, steps = native.unbind(-1)
    actual = mcgill_detection(ref, test)
    where = f"{label} frame {number}"
    # A pooled Pc or Qc mismatch has no single pair; every per-band comparison has passed by then.
    pair = (ref, test)
    for field, expected, atol, rtol in (
        ("signed_db", signed, 2e-12, 5e-13), ("level", level, 2e-12, 5e-13),
        ("sensitivity", sensitivity, 2e-12, 5e-13), ("trunc_db", trunc, 0., 0.),
        ("probability", probability, 2e-13, 0.), ("steps", steps, 2e-12, 1e-12),
        ("pc", tensor(pc), 5e-13, 0.), ("qc", tensor(qc), 1e-10, 1e-12),
    ):
        compare(f"{where} {field}", getattr(actual, field), expected, atol, rtol,
                None if field in ("pc", "qc") else pair)
    compare(where + " sign", actual.signed_db.sign(), signed.sign(), operands=pair)
    compare(where + " level branch", actual.level > 0, level > 0, operands=pair)
    inactive = level <= 0
    compare(where + " fallback", actual.sensitivity[inactive], torch.full_like(level[inactive], 1e30),
            operands=(ref[inactive], test[inactive]))
    for field, expected in (("probability", probability), ("steps", steps)):
        observed = getattr(actual, field)
        compare(f"{where} {field} winners/ties", observed == observed.amax(0), expected == expected.amax(0),
                operands=pair)
    compare(where + " detection", actual.pc > 0.5, tensor(pc) > 0.5)

    receipt = dict(frame=number, pc=pc, qc=qc, detected=pc > 0.5)
    if label == "direct":
        if not (probability[0, 0] > probability[1, 0] and steps[1, 0] > steps[0, 0]
                and signed[1, 0] == -2.5 and trunc[1, 0] == -2 and pc > 0.5):
            raise ValueError("Original McGill direct fixture failed the opposite-winner/−2.5 prediction")
        receipt["band0"] = [dict(zip(("ref", "test", "edb", "level", "s", "truncated", "p", "q"), row.tolist()))
                            for row in native[:, 0, :]]
    if label == "louder":
        wrong = 1 - 0.5 ** ((signed[0, 0] / sensitivity[0, 0]) ** 6)
        if not ((signed[:, 0] > 0).all() and 20.44 < level[0, 0] < 20.46
                and level[1, 0] < 0 and sensitivity[1, 0] == 1e30
                and 0.64 < probability[0, 0] < 0.66 and (wrong - probability[0, 0]) > 0.07):
            raise ValueError("The native positive-dB probe must distinguish exponent four from six")
        receipt["wrong_exponent_probability"] = wrong.item()
    return receipt


def replay(path):
    rows = path.read_text().splitlines()
    lines = iter(rows)
    wave = [frame(lines, "wave", number) for number in (1, 2)]
    features = read_row(lines, ["F"], 2)
    direct = frame(lines, "direct", 0)
    louder = frame(lines, "louder", 0)
    threshold = []
    for k, second in enumerate((0., 2**-53, 2**-52)):
        operand, pc, qc = read_row(lines, ["T", str(k)], 3)
        if operand != second or (pc > 0.5) != (k == 2):
            raise ValueError(f"Original pool at {operand} gave unexpected detection {pc}")
        probability = torch.zeros((2, 109), dtype=torch.float64)
        steps = torch.zeros_like(probability)
        probability[0, 0], probability[0, 1] = 0.5, operand
        steps[1, 1] = 1
        pooled = pool_detection(probability, steps)
        compare(f"threshold {k} probability", pooled.pc, tensor(pc))
        compare(f"threshold {k} steps", pooled.qc, tensor(qc))
        threshold.append(dict(second=second, pc=pc, qc=qc, detected=pc > 0.5))
    if next(lines, None) is not None:
        raise ValueError("Unexpected extra rows in native detector trace")
    # Every row was consumed above, so these are the per-channel band rows we compared.
    band_rows = sum(row.startswith("D ") for row in rows)
    return dict(wave=wave, features=features, direct=direct, louder=louder, pool=threshold,
                compared_band_rows=band_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print("::notice title=McGill detection oracle::" + json.dumps(replay(args.trace), allow_nan=False))

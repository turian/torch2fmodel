"""Replay original waveform rows and validate local derivatives on a fixed branch."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from torch2fmodel.reducers import adb_b, avg_mod_diff_1b
from torch2fmodel.score import score_from_features


def f64(values):
    return torch.tensor(values, dtype=torch.float64)


def fixture_value(fixture):
    if "x" in fixture:
        # Without a warmup count, mcgill.m prepends 24 zero frames and uses Nwup=0.
        x, w = map(f64, (fixture["x"], fixture["w"]))
        return avg_mod_diff_1b(x, w, warmup_frames=fixture.get("warmup", 24)).item()
    return adb_b(f64(fixture["p"]), f64(fixture["q"])).item()


def replay_octave(mcgill_dir):
    here = Path(__file__).resolve().parent
    fixtures = json.loads((here / "fixtures.json").read_text())
    cases = ("M1", "M2", "A1", "A2", "A3", "A4")
    if set(fixtures) != set(cases):
        raise ValueError("Frozen case inventory changed")
    # The additional M cases test the native empty and 0/0 branches, one mono input
    # and a warmup count past the 24-hop delay, where the delay stays at zero.
    fixtures["empty"] = {"x": [], "w": []}
    fixtures["zero_weight"] = {"x": [[1, 2], [3, 4]], "w": [[1, 1], [0, 0]]}
    fixtures["mono"] = {"x": [[2, 6]], "w": [[1, 3]], "kabal": 5}
    fixtures["late_warmup"] = {"x": [[2, 6], [4, 12]], "w": [[1, 3], [3, 1]], "warmup": 25,
                               "kabal": 5.5}
    extra = ("empty", "zero_weight", "mono", "late_warmup")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "cases.json"
        path.write_text(json.dumps(fixtures))
        for case in (*cases, *extra):
            original = float(subprocess.check_output([
                "octave-cli", "--quiet", "--no-init-file", "--no-site-file", "--no-history",
                str(here / "mcgill.m"), str(mcgill_dir), str(path), case,
            ], text=True).strip())
            fixture = fixtures[case]
            if case == "empty":
                blank = torch.empty(2, 0, dtype=torch.float64)
                actual = avg_mod_diff_1b(blank, blank, warmup_frames=24).item()
            else:
                actual = fixture_value(fixture)
            if case == "zero_weight":
                passed = math.isnan(original) and math.isnan(actual)
            else:
                expected = fixture.get("kabal", 0.)
                passed = (math.isclose(original, expected, abs_tol=1e-12, rel_tol=0.)
                          and math.isclose(actual, original, abs_tol=1e-12, rel_tol=0.))
            if not passed:
                raise ValueError(f"{case}: original {original!r}, Torch {actual!r}")
            print(f"{case}: original {original!r}, Torch {actual!r}")


def replay_waveform_receipt():
    root = Path(__file__).resolve().parents[2]
    source = root / "experiments/first-slice/results/mcgill-trace-49228900211.json"
    arms = json.loads(source.read_text())["sustained"]
    for key in ("historical", "include_frame_zero"):
        row = arms[key]
        modulation = avg_mod_diff_1b(f64(row["modulation"]), f64(row["weights"]),
                                     warmup_frames=row["averager_warmup_argument"])
        adb = adb_b(f64(row["pc"]), f64(row["qc"]))
        scores = score_from_features(modulation, adb)
        values = [modulation.item(), adb.item(), scores.raw.item(), scores.clipped.item()]
        reference = [row["avg_mod_diff1"], row["adb"], row["raw"], min(100., max(0., row["raw"]))]
        for name, actual, target in zip(("modulation", "adb", "raw", "clipped"), values, reference,
                                        strict=True):
            if not math.isclose(actual, target, abs_tol=1e-12, rel_tol=0.0):
                raise ValueError(f"{key} {name}: Torch {actual!r}, original {target!r}")
        print(f"{key}: {len(row['pc'])} frames, max absolute MOV/score error "
              f"{max(abs(a-b) for a, b in zip(values, reference)):.17g}")


def check_gradients():
    # One retained prefix is ineligible for modulation while its detection still counts.
    x = f64([[7, 2, 6], [9, 4, 12]]).requires_grad_()
    w = f64([[9, 1, 3], [8, 3, 1]]).requires_grad_()
    m = avg_mod_diff_1b(x, w, warmup_frames=23)
    dx, dw = torch.autograd.grad(m, (x, w))
    torch.testing.assert_close(dx, f64([[0, 1/8, 3/8], [0, 3/8, 1/8]]))
    torch.testing.assert_close(dw, f64([[0, -3/8, 1/8], [0, -2/8, 6/8]]))
    q = f64([2, 7, 4]).requires_grad_()
    a = adb_b(f64([0.75, 0.25, 0.875]), q)
    (dq,) = torch.autograd.grad(a, (q,))
    grad = 1 / (6 * math.log(10))
    torch.testing.assert_close(dq, f64([grad, 0, grad]))
    for p, expected in ((0.5, 0.), (0.75, -0.5)):
        zero = f64([0]).requires_grad_()
        output = adb_b(f64([p]), zero)
        (dz,) = torch.autograd.grad(output, (zero,))
        torch.testing.assert_close(output, f64(expected))
        torch.testing.assert_close(dz, f64([0]))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        replay_octave(Path(sys.argv[1]))
    else:
        replay_waveform_receipt()
        check_gradients()

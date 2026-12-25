"""Failure diagnostics of the experiment replays, on fabricated observations."""
import importlib.util
from pathlib import Path
import struct
import sys
import unittest

import torch

from torch2fmodel.detection import mcgill_detection

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(*values):
    return " ".join(struct.pack(">d", v).hex() for v in values)


class DetectorMismatch(unittest.TestCase):
    """Detector rows built from the Torch stage stand in for a native trace."""

    @classmethod
    def setUpClass(cls):
        cls.replay = load("detection_replay", "first-slice/detection/replay.py")

    def rows(self, wrong_probability_at=None):
        reference = torch.full((2, 109), 100.0, dtype=torch.float64)
        test = torch.full_like(reference, 90.0)
        reference[1, 3], test[1, 3] = 123.5, 45.25
        out = mcgill_detection(reference, test)
        lines = []
        for ch in range(2):
            for band in range(109):
                row = [x[ch, band].item() for x in (reference, test, out.signed_db, out.level, out.sensitivity,
                                                    out.trunc_db, out.probability, out.steps)]
                if (ch, band) == wrong_probability_at:
                    row[6] += 0.25
                lines.append(f"D wave 1 {ch} {band} {words(*row)}")
        lines.append(f"P wave 1 {words(out.pc.item(), out.qc.item())}")
        return iter(lines)

    def test_first_mismatch_names_the_input_excitation_pair(self):
        self.replay.frame(self.rows(), "wave", 1)
        with self.assertRaisesRegex(ValueError, r"wave frame 1 probability: at \(1, 3\) .*"
                                    r"Ehs reference 123\.5, test 45\.25"):
            self.replay.frame(self.rows((1, 3)), "wave", 1)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "the wheel probes read NumPy signals")
class WheelProbeMismatch(unittest.TestCase):
    def test_a_score_in_place_of_an_exception_label_is_a_mismatch(self):
        matched = load("matched", "wheel-probes/matched.py")
        header, *lines = (matched.HERE / "observed.tsv").read_text().splitlines()
        engines = header.split()
        rows = [line.split() for line in lines]
        engine, name = next((engine, row[0]) for column, engine in enumerate(engines) if column
                            for row in rows if row[column][0].isupper())
        column = engines.index(engine)

        def parse(word):
            try:
                return float(word)
            except ValueError:
                return word

        results = [(row[0], 50.0 if row[0] == name else parse(row[column])) for row in rows]
        with self.assertRaisesRegex(ValueError, f"{engine} {name} gave 50.0, expected "):
            matched.check(engine, results)


if __name__ == "__main__":
    unittest.main()

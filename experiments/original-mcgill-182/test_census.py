"""Exercise failure and reporting paths on a saturated synthetic identity."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from census import read_rows, score, summary, validate_row


class CensusTest(unittest.TestCase):
    def setUp(self):
        self.key = ("orig/control.wav", "orig/control.wav")
        self.case = dict(reference=self.key[0], test=self.key[1], target="100.000")
        self.expected = {self.key: self.case}
        self.signals = {self.key[0]: "d" * 64}
        bits = [struct.pack(">d", 0.).hex()] * 2
        self.row = dict(**self.case, feature_bits=bits, **score(bits), pcm_sha256=["d" * 64] * 2)

    def test_hidden_mov_change(self):
        self.assertEqual(self.row["clipped"], 100)
        validate_row(self.row, self.expected, self.signals)
        self.row["adb"] = 0.001  # A perturbation hidden by the saturation of this score.
        with self.assertRaisesRegex(ValueError, "Inconsistent full-precision"):
            validate_row(self.row, self.expected, self.signals)

    def test_checkpoint_duplicate_and_changed_profile(self):
        profile = {"octave": "known"}
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp, "partial.jsonl")
            f.write_text(json.dumps({"profile": profile}) + "\n" + json.dumps(self.row) + "\n")
            self.assertEqual(read_rows(f, profile, self.expected, self.signals), {self.key: self.row})
            with self.assertRaisesRegex(ValueError, "profile changed"):
                read_rows(f, {"octave": "other"}, self.expected, self.signals)
            with f.open("a") as stream:
                stream.write(json.dumps(self.row) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate checkpoint"):
                read_rows(f, profile, self.expected, self.signals)

    def test_measurement_completion_and_decimal_agreement(self):
        with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
            summary(self.expected, {})
        bits = [struct.pack(">d", 1.).hex(), self.row["feature_bits"][1]]
        row = dict(self.row, feature_bits=bits, **score(bits))
        validate_row(row, self.expected, self.signals)
        observed = summary(self.expected, {self.key: row})
        self.assertEqual(observed["pairs"], 1)
        self.assertEqual(observed["outside"], [self.key])
        self.assertEqual(observed["identities_exact"], 0)


if __name__ == "__main__":
    unittest.main()

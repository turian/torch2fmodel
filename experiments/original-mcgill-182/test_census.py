"""Exercise failure and reporting paths on a saturated synthetic identity."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from finalize import finalize
from census import read_rows, score, summary, validate_row


class CensusTest(unittest.TestCase):
    def setUp(self):
        self.key = ("orig/control.wav", "orig/control.wav")
        self.case = dict(reference=self.key[0], test=self.key[1], target="100.000")
        self.expected = {self.key: self.case}
        self.signals = {self.key[0]: "d" * 64}
        bits = [struct.pack(">d", 0.).hex()] * 2
        self.row = dict(**self.case, feature_bits=bits, **score(bits), pcm_sha256=["d" * 64] * 2)

    def test_finalize_in_published_order_without_losing_words(self):
        second = "orig/second.wav"
        other = dict(self.row, reference=second, test=second)
        self.signals[second] = self.signals[self.key[0]]
        self.expected[second, second] = dict(self.case, reference=second, test=second)
        profile = {"octave": "known"}
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp, "rows.jsonl")
            output = Path(tmp, "published.jsonl")

            def save(*rows):
                checkpoint.write_text("".join(json.dumps(r) + "\n" for r in ({"profile": profile}, *rows)))
                return finalize(checkpoint, output, profile, self.expected, self.signals)

            with self.assertRaisesRegex(ValueError, "Missing"):
                save(other)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                save(other, self.row, other)
            with self.assertRaisesRegex(ValueError, "Feature words"):
                save(other, dict(self.row, adb=-0.0))
            with self.assertRaisesRegex(ValueError, "Feature words"):
                save(other, dict(self.row, adb=False))
            self.assertFalse(output.exists())
            save(other, dict(reversed(self.row.items())))
            self.assertEqual(list(map(json.loads, output.read_text().splitlines())),
                             [{"profile": profile}, self.row, other])
            self.assertEqual(output.with_suffix(".sha256").read_text().strip(),
                             hashlib.sha256(output.read_bytes()).hexdigest())
            payload = output.read_bytes()
            output.unlink()
            output.with_suffix(".sha256").unlink()
            save(self.row, other)
            self.assertEqual(output.read_bytes(), payload)
            with self.assertRaises(FileExistsError):
                save(self.row, other)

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

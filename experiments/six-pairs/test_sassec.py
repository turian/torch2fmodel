"""Exercise the full-corpus acceptance gate on the archived Rust waveform scores."""
from decimal import localcontext
import json
import math
from pathlib import Path
import tempfile
import unittest

from compare import DATA, HERE, score_matches
from sassec import check_results, published_cases
from torch_sassec import ENGINE, compare_original, original_rows

ARCHIVE = HERE / "results/sassec-182-79007e9.jsonl"


class PublishedScoreRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = published_cases(DATA / "ReferenceNumbers.csv")
        cls.rows = [r for r in map(json.loads, ARCHIVE.read_text().splitlines()) if "score" in r]

    def test_historical_export(self):
        summary = check_results(ARCHIVE, self.cases)
        self.assertEqual((summary["pairs"], summary["matches"]), (182, 182))
        self.assertEqual(sum(r["reference"] == r["test"] for r in self.rows), 14)

    def test_native_waveform_export(self):
        result = HERE / "results/sassec-native-torch.jsonl"
        check_results(result, self.cases, engine=ENGINE)
        original = original_rows(self.cases)
        for line in result.read_text().splitlines():
            row = json.loads(line)
            if "score" in row:
                pair = (row["reference"], row["test"])
                compare_original(pair, dict(row, clipped=row["score"]), original[pair])

    def test_required_original_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            with self.assertRaises(FileNotFoundError):
                original_rows(self.cases, path)
            path.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Unexpected bytes"):
                original_rows(self.cases, path)
        with self.assertRaisesRegex(ValueError, "published order"):
            original_rows(self.cases[::-1])

    def test_other_engine_cannot_claim_the_rust_measurement(self):
        with self.assertRaisesRegex(ValueError, "Unexpected scorer or pair"):
            check_results(ARCHIVE, self.cases, engine="twof-mcgill-v1r0")

    def test_wrong_mov_cannot_hide_behind_an_unchanged_score(self):
        original = original_rows(self.cases)
        pair = (self.rows[0]["reference"], self.rows[0]["test"])
        expected = original[pair]
        compare_original(pair, expected, expected)
        wrong_adb = dict(expected, adb=expected["adb"] + 0.1)
        with self.assertRaisesRegex(ValueError, "adb native Torch"):
            compare_original(pair, wrong_adb, expected)

    def test_corrupt_exports(self):
        identity = next(i for i, r in enumerate(self.rows) if r["reference"] == r["test"])
        interior = next(i for i, r in enumerate(self.rows) if r["reference"] != r["test"])
        # The saved success flags remain true in every mutated numerical row.
        mutations = [
            ("missing", self.rows[:-1], "Missing scores"),
            ("duplicate replacing another pair", [self.rows[1], *self.rows[1:]], "Duplicate score"),
        ]
        for name, index, fields, message in (
            ("unknown path", interior, {"test": "different.wav"}, "Unexpected scorer or pair"),
            ("changed target", interior, {"target": "0.000"}, "Incorrect target"),
            ("wrong engine", interior, {"engine": "other"}, "Unexpected scorer or pair"),
            ("interior over half unit", interior,
             {"score": float(self.rows[interior]["target"]) + 0.00075}, "Historical score regression"),
            ("identity close to 100", identity, {"score": 99.9999}, "Historical score regression"),
        ):
            changed = self.rows.copy()
            changed[index] = dict(changed[index], **fields)
            mutations.append((name, changed, message))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            for name, changed, message in mutations:
                with self.subTest(mutation=name):
                    path.write_text("".join(json.dumps(r) + "\n" for r in changed))
                    with self.assertRaisesRegex(ValueError, message):
                        check_results(path, self.cases)

    def test_published_interval_includes_both_exact_ties(self):
        tie = 0.0625
        neighbors = (math.nextafter(tie, -math.inf), tie, math.nextafter(tie, math.inf))
        # The same exactly representable endpoint is an upper or lower limit.
        # A consumer running under a short decimal context must get the same decisions.
        with localcontext() as context:
            context.prec = 9
            for target, expected in (("0.062", [True, True, False]), ("0.063", [False, True, True])):
                case = dict(reference="ref", test="test", target=target)
                with self.subTest(target=target):
                    self.assertEqual([score_matches(case, value)[0] for value in neighbors], expected)
        # The historical six-pair formatted-decimal gate resolves this tie to even.
        self.assertEqual(format(tie, ".3f"), "0.062")

    def test_nonrepresentable_decimal_endpoints(self):
        case = dict(reference="ref", test="test", target="60.000")
        # Both literals print as exact decimal limits, but both binary64 values are outside.
        for outside in (59.9995, 60.0005):
            with self.subTest(outside=outside):
                self.assertEqual(score_matches(case, outside), (False, True))
                self.assertEqual(score_matches(case, math.nextafter(outside, 60.)), (True, True))

    def test_exact_identity_and_its_neighbors(self):
        case = dict(reference="ref", test="ref", target="100.000")
        for observed in (math.nextafter(100., -math.inf), 100., math.nextafter(100., math.inf)):
            with self.subTest(observed=observed):
                self.assertEqual(score_matches(case, observed), (observed == 100., True))

    def test_original_budgets_and_clipping_decisions(self):
        pair = ("ref", "test")
        expected = dict(avg_mod_diff1=0., adb=0., raw=4e-8, clipped=4e-8, pcm_sha256=["refhash", "testhash"])
        for field, budget in (("avg_mod_diff1", 1e-8), ("adb", 1e-9), ("raw", 4e-8), ("clipped", 4e-8)):
            with self.subTest(field=field):
                limit = expected[field] + budget
                compare_original(pair, dict(expected, **{field: limit}), expected)
                outside = math.nextafter(limit, math.inf)
                with self.assertRaisesRegex(ValueError, f"{field} native Torch"):
                    compare_original(pair, dict(expected, **{field: outside}), expected)
        for endpoint, away in ((0., -math.inf), (0., math.inf), (100., -math.inf), (100., math.inf)):
            exact = dict(expected, raw=endpoint, clipped=endpoint)
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "clipping decisions"):
                compare_original(pair, dict(exact, raw=math.nextafter(endpoint, away)), exact)
        with self.assertRaisesRegex(ValueError, "decoded PCM hashes"):
            compare_original(pair, dict(expected, pcm_sha256=expected["pcm_sha256"][::-1]), expected)

    def test_nonfinite_feature_on_both_sides_is_rejected(self):
        pair = ("ref", "test")
        expected = dict(avg_mod_diff1=0., adb=0., raw=100., clipped=100., pcm_sha256=["r", "t"])
        for field in ("avg_mod_diff1", "adb", "raw", "clipped"):
            with self.subTest(field=field):
                corrupt = dict(expected, **{field: math.inf})
                with self.assertRaisesRegex(ValueError, f"nonfinite {field}"):
                    compare_original(pair, corrupt, corrupt)


class SuppliedNumbers(unittest.TestCase):
    """Controls on supplied numbers, which need no published corpus."""

    def test_published_budget_stays_decimal(self):
        case = dict(reference="ref", test="test", target="0.000")
        # The binary64 literal lies above decimal 0.0005. Converting the tolerance
        # itself to binary64 would let it pass.
        self.assertEqual(score_matches(case, 0.0005), (False, True))
        self.assertEqual(score_matches(case, math.nextafter(0.0005, 0.)), (True, True))

    def test_original_budgets_are_absolute_on_both_sides(self):
        pair = ("ref", "test")
        budgets = dict(avg_mod_diff1=1e-8, adb=1e-9, raw=4e-8, clipped=4e-8)
        expected = dict(avg_mod_diff1=20., adb=3., raw=50., clipped=50., pcm_sha256=["r", "t"])
        for field, budget in budgets.items():
            for sign in (-1, 1):
                with self.subTest(field=field, sign=sign):
                    inside = expected[field] + sign * 0.9 * budget
                    compare_original(pair, dict(expected, **{field: inside}), expected)
                    outside = expected[field] + sign * 1.1 * budget
                    # The default relative tolerance of math.isclose would accept this.
                    self.assertTrue(math.isclose(outside, expected[field]))
                    with self.assertRaisesRegex(ValueError, f"{field} native Torch"):
                        compare_original(pair, dict(expected, **{field: outside}), expected)


if __name__ == "__main__":
    unittest.main()

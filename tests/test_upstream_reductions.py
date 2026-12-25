"""The upstream reducer measurement must fail on a wrong reading. It reads research/."""
import importlib.util
import json
import unittest
from pathlib import Path


class MeasurementGate(unittest.TestCase):
    """The upstream measurement requires one published reading from both engines."""

    def test_wrong_profile_and_engine_disagreement_fail(self):
        folder = Path(__file__).resolve().parents[1] / "research/upstream-mov-reductions"
        spec = importlib.util.spec_from_file_location("upstream_measure", folder / "measure.py")
        measure = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(measure)
        fixtures = json.loads((folder / "fixtures.json").read_text())

        def rows(changes):
            return [dict(case=case, engine=engine,
                         observed=changes.get((case, engine), fixture["kabal"]))
                    for case, fixture in fixtures.items() for engine in measure.ENGINES]

        self.assertEqual(measure.disagreements(fixtures, rows({})), [])
        # Both engines taking the other reading on A3 agree, but fail the profile.
        other = fixtures["A3"]["all_valid"]
        found = measure.disagreements(fixtures, rows({("A3", e): other for e in measure.ENGINES}))
        self.assertEqual([message.split(":")[0] for message in found], ["A3 McGill", "A3 PyEvalAudio"])
        # Both values pass the profile budget, so only direct agreement can see this.
        found = measure.disagreements(fixtures, rows({("M2", "PyEvalAudio"): 5.5 + 1e-9}))
        self.assertEqual([message.split(":")[0] for message in found], ["M2"])


if __name__ == "__main__":
    unittest.main()

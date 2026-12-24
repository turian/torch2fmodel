"""The six-pair export must describe only the run that wrote it, on artificial inputs."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest import mock

COMPARE = Path(__file__).resolve().parents[1] / "experiments/six-pairs/compare.py"


class SixPairExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data, self.out = Path(tmp.name, "data"), Path(tmp.name, "out")
        self.data.mkdir()
        self.out.mkdir()
        with mock.patch.dict(os.environ, DEVBOX_DATA_DIR=str(self.data), DEVBOX_OUT_DIR=str(self.out)):
            # run_path returns a copy, so we patch the globals that main() reads.
            self.module = runpy.run_path(str(COMPARE))["main"].__globals__
        self.cases = [dict(reference="a.wav", test="a.wav", target="100.000"),
                      dict(reference="a.wav", test="b.wav", target="50.000")]
        self.module["MANIFEST"] = dict(revisions={}, cases=self.cases, sha256={
            name: hashlib.sha256(b"x").hexdigest()
            for name in ("input.wav", "audioeval-rs/lib.rs", "PyEvalAudio/main.py")})
        (self.data / "input.wav").write_bytes(b"x")

    def stage(self, engine, source):
        (self.data / engine).mkdir()
        (self.data / engine / source).write_bytes(b"x")

    def rows(self):
        return [json.loads(line) for line in (self.out / "results.jsonl").read_text().splitlines()]

    def test_hash_failure_leaves_no_earlier_result(self):
        (self.out / "results.jsonl").write_text('{"engine": "audioeval-rs", "score": 100}\n')
        (self.data / "input.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input hash mismatch: input.wav"):
            self.module["main"]()
        self.assertEqual((self.out / "results.jsonl").read_text(), "")

    def test_unstaged_engine_and_missing_runtime_differ(self):
        self.stage("audioeval-rs", "lib.rs")

        def no_runtime(tmp):
            raise FileNotFoundError("cargo or rustc unavailable on devbox")

        self.module["run_rust"] = no_runtime
        with self.assertRaises(SystemExit):
            self.module["main"]()
        rows = self.rows()
        self.assertEqual({r["engine"]: r["status"] for r in rows if "status" in r},
                         {"audioeval-rs": "BLOCKED", "PyEvalAudio": "NOT_STAGED"})
        for key in ("project_revision", "python", "platform", "rustc", "cargo"):
            self.assertIn(key, rows[0])

    def test_staged_engine_with_changed_source_stops_the_run(self):
        self.stage("audioeval-rs", "lib.rs")
        (self.data / "audioeval-rs/lib.rs").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input hash mismatch: audioeval-rs/lib.rs"):
            self.module["main"]()

    def test_summary_counts_matched_and_attempted(self):
        self.stage("audioeval-rs", "lib.rs")
        self.stage("PyEvalAudio", "main.py")

        def both(tmp):
            for case, value in zip(self.cases, (100.0, 49.0)):
                self.module["score"]("audioeval-rs", case, value)

        def one_then_fail(tmp):
            self.module["score"]("PyEvalAudio", self.cases[0], 100.0)
            raise ValueError("stopped")

        self.module["run_rust"], self.module["run_python"] = both, one_then_fail
        with self.assertRaises(SystemExit):
            self.module["main"]()
        self.assertEqual(self.rows()[-1], {"summary": {
            "audioeval-rs": {"cases": 2, "attempted": 2, "matched": 1},
            "PyEvalAudio": {"cases": 2, "attempted": 1, "matched": 1}}})


if __name__ == "__main__":
    unittest.main()

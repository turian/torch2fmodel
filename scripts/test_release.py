"""Check pause, resume and refusal paths with the publisher's archive controls."""
import contextlib
import io
import unittest
from unittest.mock import patch

import release
from publish_candidate import digest
import test_publish_candidate


class Release(unittest.TestCase):
    def setUp(self):
        self.data = test_publish_candidate.Handoff()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.data.qual_run["html_url"] = "https://github.com/turian/torch2fmodel/actions/runs/12"
        self.artifact = self.data.artifact
        self.artifact["expires_at"] = "expiry"
        self.inventory = {"total_count": 1, "artifacts": [self.artifact]}

    def read(self, mode="private"):
        responses = [self.data.qual_run, {"total_count": 2, "jobs": self.data.jobs},
                     self.inventory, self.artifact]
        with patch("release.api", side_effect=responses), contextlib.redirect_stdout(io.StringIO()):
            return release.inspect_run(self.data.sha, 12, mode)

    def test_resume(self):
        self.data.qualify()
        bundle = (self.data.tmp / "bundle.zip").read_bytes()
        self.artifact["digest"] = "sha256:" + digest(bundle)
        self.data.qual_run["status"] = "in_progress"
        self.assertEqual(self.read(), 3)
        self.data.qual_run["status"] = "completed"
        with patch("release.subprocess.run", side_effect=lambda cmd, stdout, check: stdout.write(bundle)):
            self.assertEqual(self.read(), 0)
            with self.assertRaisesRegex(ValueError, "ODAQ"):
                self.read("public")

    def test_block_incomplete(self):
        self.inventory["total_count"] = 2
        self.assertEqual(self.read(), 2)
        self.inventory["total_count"] = 1
        self.artifact["expired"] = True
        self.assertEqual(self.read(), 2)

    def test_wrong_revision_or_branch(self):
        for key, value in (("head_sha", "a" * 40), ("head_branch", "test")):
            with patch.dict(self.data.qual_run, {key: value}), self.assertRaisesRegex(ValueError, "main"):
                self.read()


if __name__ == "__main__":
    unittest.main()

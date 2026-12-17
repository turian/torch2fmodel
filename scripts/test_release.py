"""Check pause, resume and refusal paths with the publisher's archive controls."""
import contextlib
import io
import json
import subprocess
import unittest
from unittest.mock import patch

import release
from publish_candidate import PROJECT, digest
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

    def read(self, mode="private", **kwargs):
        responses = [self.data.qual_run, {"total_count": len(self.data.jobs), "jobs": self.data.jobs},
                     self.inventory, self.artifact]
        output = io.StringIO()
        with patch("release.api", side_effect=responses), contextlib.redirect_stdout(output):
            code = release.inspect_run(self.data.sha, 12, mode, **kwargs)
        self.last_output = output.getvalue()
        return code

    def test_resume(self):
        self.data.qualify()
        bundle = (self.data.tmp / "bundle.zip").read_bytes()
        self.artifact["digest"] = "sha256:" + digest(bundle)
        self.data.qual_run["status"] = "in_progress"
        self.assertEqual(self.read(), 3)
        self.data.qual_run["status"] = "completed"
        with patch("release.subprocess.run", side_effect=lambda cmd, stdout, check: stdout.write(bundle)):
            self.assertEqual(self.read(), 0)
            # Public mode without hosted ODAQ and without an off-GitHub receipt must fail closed.
            with self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
                self.read("public")
            # Private mode must reject an off-GitHub ODAQ receipt ref.
            with self.assertRaisesRegex(ValueError, "only valid for public mode"):
                self.read("private", odaq_receipt_ref="7" * 40)

        # Public bundle with hosted ODAQ job succeeding passes.
        self.data.manifest["mode"] = "public"
        public_bundle = self.data.bundle().read_bytes()
        self.artifact["digest"] = "sha256:" + digest(public_bundle)
        hosted_odaq = dict(self.data.jobs[0], name="ODAQ full-reference replay / ODAQ original-driver comparison")
        with patch.object(self.data, "jobs", [*self.data.jobs, hosted_odaq]), \
             patch("release.subprocess.run", side_effect=lambda cmd, stdout, check: stdout.write(public_bundle)):
            self.assertEqual(self.read("public"), 0)

        # Public bundle with skipped hosted ODAQ passes ONLY with a verified off-GitHub schema-2 receipt.
        skipped_odaq = dict(self.data.jobs[0], name="ODAQ full-reference replay", conclusion="skipped")
        odaq_ref = "7" * 40
        receipt_bytes, receipt_sha = test_publish_candidate.canonical_receipt_pair(self.data.make_odaq_receipt())
        receipt_files = {
            f"results/{PROJECT}/{self.data.version}/odaq.json": receipt_bytes,
            f"results/{PROJECT}/{self.data.version}/odaq.sha256": receipt_sha,
        }
        def run_with_verifier(returncode, stderr=""):
            def dispatch(cmd, *, stdout=None, check=False, capture_output=False, text=False):
                if stdout is not None:
                    stdout.write(public_bundle)
                    return subprocess.CompletedProcess(cmd, 0)
                return subprocess.CompletedProcess(cmd, returncode, stdout="PASS\n" if returncode == 0 else "", stderr=stderr)
            return dispatch

        with patch.object(self.data, "jobs", [*self.data.jobs, skipped_odaq]), \
             patch("publish_candidate.fetch_verifier_file", side_effect=lambda ref, path: receipt_files[path]), \
             patch("subprocess.run", side_effect=run_with_verifier(0)):
            self.assertEqual(
                self.read("public", odaq_receipt_ref=odaq_ref, odaq_verifier_bin="/fake/replay_odaq"),
                0,
            )
            summary_line = [line for line in self.last_output.splitlines() if line.startswith("{")][-1]
            summary = json.loads(summary_line)
            self.assertEqual(summary["odaq_receipt_ref"], odaq_ref)
            self.assertEqual(summary["odaq_receipt_sha256"], digest(receipt_bytes))

        # Failing pinned verifier rejects the off-GitHub receipt in release.py too.
        with patch.object(self.data, "jobs", [*self.data.jobs, skipped_odaq]), \
             patch("publish_candidate.fetch_verifier_file", side_effect=lambda ref, path: receipt_files[path]), \
             patch("subprocess.run", side_effect=run_with_verifier(1, "receipt verdict")), \
             self.assertRaisesRegex(ValueError, "Pinned replay_odaq --verify-receipt failed"):
            self.read("public", odaq_receipt_ref=odaq_ref, odaq_verifier_bin="/fake/replay_odaq")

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

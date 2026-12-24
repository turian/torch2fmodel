"""Check pause, resume and refusal paths with the publisher's archive controls."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import release
from publish_candidate import PROJECT, ROOT, digest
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
                self.read("private", odaq_receipt_ref=f"{'7' * 40}:{'8' * 64}")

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
        odaq_pin = f"{odaq_ref}:{digest(receipt_bytes)}"
        def run_with_verifier(returncode, stderr=""):
            def dispatch(cmd, *, stdout=None, check=False, capture_output=False, text=False, env=None):
                if stdout is not None:
                    stdout.write(public_bundle)
                    return subprocess.CompletedProcess(cmd, 0)
                return subprocess.CompletedProcess(cmd, returncode, stdout="PASS\n" if returncode == 0 else "", stderr=stderr)
            return dispatch

        with patch.object(self.data, "jobs", [*self.data.jobs, skipped_odaq]), \
             patch("publish_candidate.require_on_verifier_main"), \
             patch("publish_candidate.fetch_verifier_file", side_effect=lambda ref, path: receipt_files[path]), \
             patch("subprocess.run", side_effect=run_with_verifier(0)):
            self.assertEqual(
                self.read("public", odaq_receipt_ref=odaq_pin, odaq_verifier_bin="/fake/replay_odaq"),
                0,
            )
            summary_line = [line for line in self.last_output.splitlines() if line.startswith("{")][-1]
            summary = json.loads(summary_line)
            self.assertEqual(summary["odaq_receipt_ref"], odaq_ref)
            self.assertEqual(summary["odaq_receipt_sha256"], digest(receipt_bytes))

        # Failing pinned verifier rejects the off-GitHub receipt in release.py too.
        with patch.object(self.data, "jobs", [*self.data.jobs, skipped_odaq]), \
             patch("publish_candidate.require_on_verifier_main"), \
             patch("publish_candidate.fetch_verifier_file", side_effect=lambda ref, path: receipt_files[path]), \
             patch("subprocess.run", side_effect=run_with_verifier(1, "receipt verdict")), \
             self.assertRaisesRegex(ValueError, "Pinned replay_odaq --verify-receipt failed"):
            self.read("public", odaq_receipt_ref=odaq_pin, odaq_verifier_bin="/fake/replay_odaq")

        # A hand-edited record with a matching sidecar passes the reader but not the supplied digest.
        edited = json.loads(receipt_bytes)
        edited["timings_s"]["total_s"] += 1.0
        edited_bytes, edited_sha = test_publish_candidate.canonical_receipt_pair(edited)
        receipt_files = dict(zip(receipt_files, (edited_bytes, edited_sha)))
        with patch.object(self.data, "jobs", [*self.data.jobs, skipped_odaq]), \
             patch("publish_candidate.require_on_verifier_main"), \
             patch("publish_candidate.fetch_verifier_file", side_effect=lambda ref, path: receipt_files[path]), \
             patch("subprocess.run", side_effect=run_with_verifier(0)):
            with self.assertRaisesRegex(ValueError, "differs from the supplied"):
                self.read("public", odaq_receipt_ref=odaq_pin, odaq_verifier_bin="/fake/replay_odaq")
            with self.assertRaisesRegex(ValueError, "COMMIT:SHA256"):
                self.read("public", odaq_receipt_ref=odaq_ref, odaq_verifier_bin="/fake/replay_odaq")

    def test_acquire_then_require_odaq(self):
        self.data.manifest["mode"] = "public"
        bundle = self.data.bundle().read_bytes()
        self.artifact["digest"] = "sha256:" + digest(bundle)
        caller = dict(self.data.jobs[0], name=release.ODAQ_CALLER_JOB, conclusion="skipped")
        with patch("release.subprocess.run", side_effect=lambda cmd, stdout, check: stdout.write(bundle)):
            with self.assertRaisesRegex(ValueError, "explicitly skipped"):
                self.read("public", acquire_only=True)
            self.data.jobs.append(caller)
            self.assertEqual(self.read("public", acquire_only=True), 0)
            self.assertNotIn("PASS", self.last_output)
            summary = json.loads(self.last_output.splitlines()[1])
            self.assertIs(summary["promotion_ready"], False)
            self.assertEqual(summary["odaq"], "pending")
            self.assertEqual(summary["files"], self.data.hashes)
            self.assertEqual((summary["artifact_id"], summary["artifact_sha256"]), (13, digest(bundle)))
            with self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
                self.read("public")
            with self.assertRaisesRegex(ValueError, "Acquisition requires public"):
                self.read("private", acquire_only=True)
            for option in ("odaq_receipt_ref", "prior_fresh_odaq_version", "odaq_verifier_bin"):
                with self.subTest(option=option), self.assertRaisesRegex(ValueError, "without ODAQ"):
                    self.read("public", acquire_only=True, **{option: "a"*40})
            for target, change in ((caller, {"run_attempt": 2}), (caller, {"conclusion": "failure"}),
                                   (self.data.jobs[0], {"status": "in_progress"}),
                                   (self.artifact, {"digest": "sha256:" + "0"*64}),
                                   (self.data.qual_run, {"head_repository": {"full_name": "other"}})):
                with self.subTest(change=change), patch.dict(target, change), self.assertRaises(ValueError):
                    self.read("public", acquire_only=True)
        for target, change in ((self.data.manifest, {"mode": "private"}),
                               (self.data.manifest["verifier"], {"revision": "a"*40})):
            with patch.dict(target, change):
                bundle = self.data.bundle().read_bytes()
                self.artifact["digest"] = "sha256:" + digest(bundle)
                with patch("release.subprocess.run", side_effect=lambda cmd, stdout, check: stdout.write(bundle)), \
                     self.assertRaises(ValueError):
                    self.read("public", acquire_only=True)

    def test_reader_only_reads(self):
        self.data.qualify()
        bundle = (self.data.tmp / "bundle.zip").read_bytes()
        self.artifact["digest"] = "sha256:" + digest(bundle)
        run = "repos/turian/torch2fmodel/actions/runs/12"
        responses = {run: self.data.qual_run,
                     f"{run}/attempts/1/jobs?per_page=100": dict(total_count=len(self.data.jobs), jobs=self.data.jobs),
                     f"{run}/artifacts?per_page=100": self.inventory,
                     "repos/turian/torch2fmodel/actions/artifacts/13": self.artifact}
        commands = []

        def check_output(cmd, **kwargs):
            commands.append(cmd)
            if cmd[0] == "git":
                return f'[project]\nversion = "{self.data.version}"\n'.encode()
            return json.dumps(responses[cmd[2]]).encode()

        def download(cmd, *, stdout, check):
            commands.append(cmd)
            stdout.write(bundle)

        with patch("subprocess.check_output", side_effect=check_output), \
             patch("subprocess.run", side_effect=download), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(release.inspect_run(self.data.sha, 12, "private"), 0)
        self.assertEqual(len(commands), 6)
        for command in commands:
            # A bare endpoint is a GET. A dispatch needs a method, a field or another subcommand.
            if command[0] == "gh":
                self.assertEqual((command[:2], len(command)), (["gh", "api"], 3), command)
            else:
                self.assertEqual(command[:2], ["git", "show"])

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


def runbook_block(marker):
    """Return the one shell block in the release runbook that contains marker."""
    text = (ROOT / "docs/release.md").read_text()
    block, = [b for b in re.findall(r"^```sh\n(.*?)^```$", text, re.M | re.S) if marker in b]
    return block


class Runbook(unittest.TestCase):
    def run_block(self, marker, gh_output, **env):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "output").write_text(gh_output)
            gh = Path(tmp) / "gh"
            gh.write_text(f'#!/bin/sh\ncat "{tmp}/output"\n')
            gh.chmod(0o755)
            return subprocess.run(["bash", "-c", "set -euo pipefail\n" + runbook_block(marker)], capture_output=True,
                                  text=True, env=dict(PATH=f"{tmp}:{os.environ['PATH']}", repo="r", commit="c", **env))

    def test_lost_run_id_is_recovered_only_when_unambiguous(self):
        row = dict(databaseId=5, headBranch="main")
        other = dict(databaseId=6, headBranch="topic")
        for rows, found in (([row], True), ([row, other], True), ([], False), ([other], False),
                            ([row, dict(row, databaseId=7)], False)):
            with self.subTest(rows=rows):
                result = self.run_block("gh run list -R", json.dumps(rows), workflow="publish.yml",
                                        window="a..b", ref="main")
                self.assertEqual(result.returncode == 0, found, result.stderr)
                if found:
                    self.assertEqual(json.loads(result.stdout), row)

    def test_runbook_dispatch_inputs_are_declared(self):
        text = (ROOT / "docs/release.md").read_text().replace("\\\n", " ")
        dispatches = re.findall(r"^gh workflow run (\S+\.yml) (.*)$", text, re.M)
        self.assertEqual([name for name, _ in dispatches], ["release-qualification.yml", "publish.yml"])
        for workflow, arguments in dispatches:
            source = (ROOT / ".github/workflows" / workflow).read_text()
            names = " ".join(re.findall(r"-f (\w+)=", arguments))
            for inputs, declared in ((names, True), (names + " absent", False), ("options", False)):
                with self.subTest(workflow=workflow, inputs=inputs):
                    result = self.run_block('gh workflow view "${workflow', source, workflow=workflow, inputs=inputs)
                    self.assertEqual(result.returncode == 0, declared, result.stderr)

    def test_publisher_ci_runs_for_what_its_controls_read(self):
        paths = (ROOT / ".github/workflows/publish.yml").read_text().partition("workflow_dispatch:")[0]
        for path in ("uv.lock", "docs/release.md", "scripts/check_dist.py", "scripts/check_installed.py",
                     ".github/actions/locked-python/**"):
            self.assertIn(f"- '{path}'", paths)


if __name__ == "__main__":
    unittest.main()

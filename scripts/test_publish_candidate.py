"""Positive and negative handoff controls, without any upload credentials."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import zipfile

import publish_candidate
from publish_candidate import PROJECT, REPO, WORKFLOW, check_run, digest, fetch_served, filenames, unpack, validate_index


class Handoff(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.dest = self.tmp / "dist"
        self.dest.mkdir()
        self.version = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]["version"]
        self.sha = "f" * 40
        self.commit_version = self.version

        def git_show(cmd, *, cwd):
            self.assertEqual(cmd, ["git", "show", f"{self.sha}:pyproject.toml"])
            self.assertEqual(cwd, publish_candidate.ROOT)
            return f'[project]\nversion = "{self.commit_version}"\n'.encode()

        self.enterContext(patch("subprocess.check_output", side_effect=git_show))
        self.names = filenames(self.version)
        control = os.getenv("CONTROL_ARCHIVES")
        self.files = {n: (Path(control) / n).read_bytes() if control else n.encode() for n in self.names}
        self.hashes = {n: digest(data) for n, data in self.files.items()}
        self.evidence = dict(schema=1, commit=self.sha, version=self.version, artifacts=self.hashes,
                             reference_cpu={"status": "passed"})
        self.manifest = dict(schema_version=1, repository=REPO, source_sha=self.sha, run_id=12, run_attempt=1,
                             distribution=PROJECT, version=self.version, mode="private",
                             verifier=dict(repository="turian/verify2fmodel", revision="b" * 40,
                                           workflow=".github/workflows/verify-candidate.yml", job="Independent verifier"),
                             artifacts={n: {"sha256": self.hashes[n], "size": len(self.files[n])} for n in self.names})
        self.qual_run = dict(id=12, repository={"full_name": REPO}, head_repository={"full_name": REPO},
                             head_sha=self.sha, head_branch="main", path=WORKFLOW, event="workflow_dispatch",
                             status="completed", conclusion="success", run_attempt=1)
        self.artifact = dict(id=13, name="qualified-dist", expired=False, digest="sha256:" + "a"*64,
                             workflow_run={"id": 12, "head_sha": self.sha})
        self.jobs = [dict(name=n, status="completed", conclusion="success", run_attempt=1)
                     for n in ("Independent verifier / Replay installed archives", "Qualify distributions")]

    def bundle(self):
        archive = self.tmp / "bundle.zip"
        evidence = json.dumps(self.evidence).encode()
        self.manifest["evidence_sha256"] = digest(evidence)
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, data in self.files.items():
                bundle.writestr(name, data)
            bundle.writestr("qualification.json", json.dumps(self.manifest))
            bundle.writestr("evidence.json", evidence)
            bundle.writestr("checksums.sha256", "".join(f"{h}  {n}\n" for n, h in self.hashes.items()))
        return archive

    def qualify(self, *, expected_digest=None, mode="private"):
        archive = self.bundle()
        return unpack(archive, expected_digest or digest(archive.read_bytes()), self.dest, sha=self.sha, run_id=12,
                      attempt=1, version=self.version, mode=mode)

    def test_accept_exact_pair(self):
        if target := os.getenv("CONTROL_OUTPUT"):
            self.dest = Path(target)
            self.dest.mkdir()
        self.assertEqual(self.qualify(), self.hashes)
        for name in self.names:
            self.assertEqual((self.dest / name).read_bytes(), self.files[name])

    def test_same_size_substitution_keeps_original_manifest(self):
        for name in self.names:
            original = self.files[name]
            changed = bytes([original[0] ^ 1]) + original[1:]
            with self.subTest(name=name), patch.dict(self.files, {name: changed}):
                self.assertEqual(len(changed), self.manifest["artifacts"][name]["size"])
                self.assertNotEqual(changed, original)
                with self.assertRaisesRegex(ValueError, "Corrupt") as error:
                    self.qualify()
                self.assertIn(name, str(error.exception))

    def test_wrong_bundle_hash(self):
        with self.assertRaisesRegex(ValueError, "bundle SHA-256"):
            self.qualify(expected_digest="0"*64)

    def test_missing_archive(self):
        del self.files[self.names[1]]
        with self.assertRaisesRegex(ValueError, "exactly two"):
            self.qualify()

    def test_wrong_version_commit_or_run_attempt(self):
        for key, value in (("version", "different"), ("source_sha", "c"*40), ("run_attempt", 2)):
            with self.subTest(key=key), patch.dict(self.manifest, {key: value}):
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    self.qualify()

    def test_private_qualification_cannot_promote(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.qualify(mode="public")

    def test_missing_evidence(self):
        self.evidence["reference_cpu"] = {"status": "unmeasured"}
        with self.assertRaisesRegex(ValueError, "Missing passing CPU evidence"):
            self.qualify()

    def check_jobs(self, mode="private"):
        check_run(self.qual_run, self.artifact, self.jobs, sha=self.sha, run_id=12, artifact_id=13,
                  archive_hash="a"*64, version=self.version, mode=mode)

    def test_actions_provenance(self):
        for mode in ("private", "public"):
            self.check_jobs(mode)
            for target, values in ((self.qual_run, {"path": ".github/workflows/other.yml"}),
                                   (self.qual_run, {"conclusion": "failure"}), (self.artifact, {"expired": True}),
                                   (self.artifact, {"workflow_run": {"id": 11, "head_sha": self.sha}}),
                                   (self.jobs[0], {"conclusion": "skipped"}), (self.jobs[0], {"conclusion": "failure"}),
                                   (self.jobs[1], {"conclusion": "failure"}), (self.jobs[1], {"run_attempt": 0})):
                with self.subTest(mode=mode, values=values), patch.dict(target, values):
                    with self.assertRaises(ValueError):
                        self.check_jobs(mode)
            for index in range(len(self.jobs)):
                with self.subTest(mode=mode, missing=self.jobs[index]["name"]), \
                     patch.object(self, "jobs", [job for i, job in enumerate(self.jobs) if i != index]):
                    with self.assertRaisesRegex(ValueError, "Missing or unsuccessful"):
                        self.check_jobs(mode)

    def test_public_release_allows_skipped_hosted_odaq_and_fails_closed_if_hosted_fails(self):
        # Standard public qualification uses include_odaq=false (ODAQ runs off GitHub Actions).
        self.check_jobs("public")
        caller_job = dict(self.jobs[0], name="ODAQ full-reference replay", conclusion="skipped")
        with patch.object(self, "jobs", [*self.jobs, caller_job]):
            self.check_jobs("public")
            for change in ({"conclusion": "failure"}, {"conclusion": "cancelled"},
                           {"status": "in_progress"}, {"run_attempt": 0}):
                with self.subTest(caller_change=change), patch.dict(caller_job, change), \
                     self.assertRaisesRegex(ValueError, "ODAQ full-reference replay"):
                    self.check_jobs("public")
        # If include_odaq=true was explicitly requested, the hosted ODAQ job must succeed.
        job = dict(self.jobs[0], name="ODAQ full-reference replay / ODAQ original-driver comparison")
        self.jobs.append(job)
        self.check_jobs("public")
        for mode in ("public", "private"):
            for change in ({"conclusion": "failure"}, {"conclusion": "cancelled"},
                           {"conclusion": "skipped"}, {"status": "in_progress"}, {"run_attempt": 0}):
                with self.subTest(mode=mode, change=change), patch.dict(job, change), \
                     self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
                    self.check_jobs(mode)

    def qualification_api(self):
        attempt = self.qual_run["run_attempt"]
        self.qual_run["html_url"] = f"https://github.com/{REPO}/actions/runs/12"
        self.artifact["expires_at"] = "expiry"
        responses = {
            "actions/runs/12": self.qual_run,
            f"actions/runs/12/attempts/{attempt}/jobs?per_page=100": dict(total_count=len(self.jobs), jobs=self.jobs),
            "actions/runs/12/artifacts?per_page=100": dict(total_count=1, artifacts=[self.artifact]),
            "actions/artifacts/13": self.artifact,
        }
        self.enterContext(patch("publish_candidate.api", side_effect=responses.__getitem__))
        return responses

    def download(self, cmd, *, stdout, check):
        self.assertTrue(check)
        self.assertEqual(cmd, ["gh", "api", f"repos/{REPO}/actions/artifacts/13/zip"])
        stdout.write((self.tmp / "bundle.zip").read_bytes())

    def test_resume_requires_success_and_bundle_from_current_attempt(self):
        self.qual_run["run_attempt"] = 2
        for job in self.jobs:
            job["run_attempt"] = 2
        self.qualification_api()
        reader = Path(__file__).with_name("release.py")
        argv = [str(reader), "--ref", self.sha, "--run", "12", "--mode", "private"]
        self.enterContext(patch.object(sys, "argv", argv))
        download = self.enterContext(patch("subprocess.run", side_effect=self.download))

        def resume(code, message):
            output = StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as result:
                runpy.run_path(str(reader), run_name="__main__")
            self.assertEqual(result.exception.code, code, output.getvalue())
            self.assertIn(message, output.getvalue())

        def set_bundle(attempt):
            self.manifest["run_attempt"] = attempt
            self.artifact["digest"] = "sha256:" + digest(self.bundle().read_bytes())

        set_bundle(2)
        with patch.dict(self.qual_run, conclusion="failure"):
            resume(1, "FAIL failure")
        with patch.object(self, "commit_version", f"{int(self.version.split('.')[0]) + 1}.0.0"):
            resume(1, "Checkout version differs from selected commit")
        download.assert_not_called()
        resume(0, "PASS private archive handoff")
        set_bundle(1)
        resume(1, "Qualification disagrees")

    def test_public_preflight(self):
        root = self.tmp / "checkout"
        root.mkdir()
        for name in ("pyproject.toml", "scripts"):
            (root / name).symlink_to(publish_candidate.ROOT / name)
        self.manifest["mode"] = "public"
        self.jobs.append(dict(self.jobs[0], name="ODAQ full-reference replay", conclusion="skipped"))
        archive_hash = digest(self.bundle().read_bytes())
        self.artifact["digest"] = "sha256:" + archive_hash
        tag = f"v{self.version}"
        target = dict(type="commit", sha=self.sha)
        owner = dict(type="User", reviewer={"login": "turian"})
        other = dict(type="User", reviewer={"login": "other"})
        rule = dict(type="required_reviewers", reviewers=[owner])
        environment = dict(protection_rules=[rule], deployment_branch_policy={"custom_branch_policies": True})
        policy = dict(type="tag", name=tag)
        policies = dict(total_count=1, branch_policies=[policy])
        self.qualification_api().update({
            "git/ref/heads/main": {"object": {"sha": self.sha}},
            f"git/ref/tags/{tag}": {"object": target},
            "environments/pypi": environment,
            "environments/pypi/deployment-branch-policies": policies,
        })
        output = self.tmp / "output"
        env = dict(VERSION=self.version, MODE="public", GITHUB_SHA=self.sha, GITHUB_REF=f"refs/tags/{tag}",
                   GITHUB_REPOSITORY=REPO, QUALIFICATION_RUN="12", ARTIFACT_ID="13", ARCHIVE_SHA256=archive_hash,
                   RUNNER_TEMP=str(self.tmp), GITHUB_OUTPUT=str(output), GITHUB_STEP_SUMMARY=str(self.tmp / "summary"))
        real_archives = os.getenv("CONTROL_ARCHIVES")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.object(publish_candidate, "ROOT", root))
        self.enterContext(patch.object(sys, "argv", ["publish_candidate.py", "preflight"]))
        commands = self.enterContext(patch("publish_candidate.subprocess"))
        index = self.enterContext(patch("publish_candidate.urlopen"))

        for fixture, change, reason in (
            (os.environ, {"GITHUB_REF": "refs/heads/main"}, "exact release tag"),
            (target, {"sha": "c" * 40}, "exact release tag"),
            (environment, {"protection_rules": []}, "release reviewer"),
            (rule, {"reviewers": []}, "release reviewer"),
            (rule, {"reviewers": [other]}, "release reviewer"),
            (rule, {"reviewers": [owner, other]}, "release reviewer"),
            (environment["deployment_branch_policy"], {"custom_branch_policies": False}, "restricted to this release tag"),
            (policy, {"name": "v*"}, "restricted to this release tag"),
            (policy, {"type": "branch"}, "restricted to this release tag"),
            (policies, {"total_count": 2}, "restricted to this release tag"),
        ):
            with self.subTest(change=change), patch.dict(fixture, change), self.assertRaisesRegex(ValueError, reason):
                publish_candidate.main()
        index.assert_not_called()
        # Both an empty release and a partial upload are existing versions.
        for urls in ([], [dict(filename=self.names[0])]):
            existing = dict(info=dict(name=PROJECT, version=self.version), urls=urls)
            index.return_value = BytesIO(json.dumps(existing).encode())
            with self.subTest(urls=urls), self.assertRaisesRegex(ValueError, "Release already exists"):
                publish_candidate.main()
        self.assertEqual(index.call_args.args[0], f"https://pypi.org/pypi/{PROJECT}/{self.version}/json")
        index.side_effect = self.enterContext(HTTPError("", 503, "Unavailable", {}, None))
        with self.assertRaises(HTTPError):
            publish_candidate.main()
        commands.run.assert_not_called()
        self.assertFalse(output.exists())

        def run(cmd, *, check, stdout=None):
            if stdout is not None:
                self.download(cmd, stdout=stdout, check=check)
            else:
                self.assertTrue(check)
                self.assertEqual(cmd, [sys.executable, "-I", str(root / "scripts/check_dist.py"),
                                       "--mode", "public", "--dist-dir", str(root / "dist")])
                if real_archives:
                    subprocess.run(cmd, check=True)

        commands.run.side_effect = run
        index.side_effect = self.enterContext(HTTPError("", 404, "Absent", {}, None))
        with redirect_stdout(StringIO()):
            publish_candidate.main()
        self.assertEqual(commands.run.call_count, 2)
        source, wheel = self.names
        self.assertEqual(output.read_text().splitlines(),
                         [f"source_hash={self.hashes[source]}", f"wheel_hash={self.hashes[wheel]}"])

    def test_served_files(self):
        entries = [dict(filename=n, yanked=False, digests={"sha256": h},
                        url=f"https://files.pythonhosted.org/packages/{n}") for n, h in self.hashes.items()]
        validate_index(entries, self.hashes)
        with self.assertRaisesRegex(ValueError, "PyPI serves"):
            validate_index(entries[:1], self.hashes)
        with patch.dict(entries[0], {"digests": {"sha256": "bad"}}):
            with self.assertRaisesRegex(ValueError, "Unexpected PyPI"):
                validate_index(entries, self.hashes)
        with patch("publish_candidate.pypi_files", return_value=entries), \
             patch("publish_candidate.urlopen", return_value=BytesIO(b"changed served bytes")):
            with self.assertRaisesRegex(ValueError, "Served bytes differ"):
                fetch_served(self.version, self.hashes, self.tmp / "download")


if __name__ == "__main__":
    unittest.main()

"""Positive and negative handoff controls, without any upload credentials."""
import json
import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch
import zipfile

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

    def qualify(self, *, expected_digest=None, mode="private"):
        archive = self.tmp / "bundle.zip"
        evidence = json.dumps(self.evidence).encode()
        self.manifest["evidence_sha256"] = digest(evidence)
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, data in self.files.items():
                bundle.writestr(name, data)
            bundle.writestr("qualification.json", json.dumps(self.manifest))
            bundle.writestr("evidence.json", evidence)
            bundle.writestr("checksums.sha256", "".join(f"{h}  {n}\n" for n, h in self.hashes.items()))
        return unpack(archive, expected_digest or digest(archive.read_bytes()), self.dest, sha=self.sha, run_id=12,
                      attempt=1, version=self.version, mode=mode)

    def test_accept_exact_pair(self):
        if target := os.getenv("CONTROL_OUTPUT"):
            self.dest = Path(target)
            self.dest.mkdir()
        self.assertEqual(self.qualify(), self.hashes)
        for name in self.names:
            self.assertEqual((self.dest / name).read_bytes(), self.files[name])

    def test_changed_archive(self):
        self.files[self.names[0]] += b"!"
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.qualify()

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
        self.check_jobs()
        for target, values in ((self.qual_run, {"path": ".github/workflows/other.yml"}),
                               (self.qual_run, {"conclusion": "failure"}), (self.artifact, {"expired": True}),
                               (self.artifact, {"workflow_run": {"id": 11, "head_sha": self.sha}}),
                               (self.jobs[0], {"conclusion": "skipped"}), (self.jobs[1], {"run_attempt": 0})):
            with self.subTest(values=values), patch.dict(target, values):
                with self.assertRaises(ValueError):
                    self.check_jobs()

    def test_public_release_requires_real_odaq_replay(self):
        with self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
            self.check_jobs("public")
        job = dict(self.jobs[0], name="ODAQ full-reference replay / ODAQ original-driver comparison")
        self.jobs.append(job)
        self.check_jobs("public")
        with patch.dict(job, {"conclusion": "skipped"}), self.assertRaisesRegex(ValueError, "ODAQ"):
            self.check_jobs("public")

    def test_served_files(self):
        entries = [dict(filename=n, yanked=False, digests={"sha256": h},
                        url=f"https://files.pythonhosted.org/packages/{n}") for n, h in self.hashes.items()]
        validate_index(entries, self.hashes)
        with self.assertRaisesRegex(ValueError, "PyPI serves"):
            validate_index(entries[:1], self.hashes)
        with patch.dict(entries[0], {"digests": {"sha256": "bad"}}):
            with self.assertRaisesRegex(ValueError, "Unexpected PyPI"):
                validate_index(entries, self.hashes)
        from io import BytesIO
        with patch("publish_candidate.pypi_files", return_value=entries), \
             patch("publish_candidate.urlopen", return_value=BytesIO(b"changed served bytes")):
            with self.assertRaisesRegex(ValueError, "Served bytes differ"):
                fetch_served(self.version, self.hashes, self.tmp / "download")


if __name__ == "__main__":
    unittest.main()

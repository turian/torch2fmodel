"""Positive and negative handoff controls, without any upload credentials."""
import base64
import copy
from contextlib import nullcontext, redirect_stdout
from http.client import IncompleteRead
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
from unittest.mock import Mock, patch
from urllib.error import HTTPError
import zipfile

import publish_candidate
from publish_candidate import (
    PINNED_OBSERVER_SHA,
    PINNED_VERIFIER_SHA,
    PROJECT,
    REPO,
    SERVED_POLL_DELAYS,
    WORKFLOW,
    check_run,
    digest,
    fetch_served,
    filenames,
    unpack,
    validate_index,
    verify_odaq_receipt,
    verify_off_github_odaq,
)

# The files that the pinned verifier lists in MCGILL_FILES.
MCGILL_FILES = {
    "experiments/first-slice/mcgill/PQtraceState.m":
        "c97b787ec8d2664c917b40b3e19b95756c08115a00f2c5856711aa9b50456761",
    "experiments/first-slice/mcgill/capture_reductions.m":
        "597ea73da278fc02460c361b7c2e6a8ea2f53efd3ab97031e6e236b1a2da6ff9",
    "experiments/first-slice/mcgill/eof.py":
        "8a711afaf18b80239bc613b7e37926c5f0441628321bbad3c7393e7de7609ba0",
    "experiments/first-slice/mcgill/probe.py":
        "136af720b5c448de9119b0cc172d47c74b0e7ab56a35158af87906868358d953",
    "experiments/first-slice/mcgill/trace.m":
        "17846287d50c3cbeaa970a13e50191b855bba911dc7510ca51f6a9bb919ee81d",
    "experiments/first-slice/mcgill/trace.py":
        "e5694e810dddb1c447606bb9d280f1b94eb0ec6e82c95c9d7033ddf493dc1099",
    "experiments/frozen-challenge/evaluate.py":
        "a77e849e1c98b1e358307bc918c8fc56e986665a8954c388d3f760469f6c2238",
    "experiments/frozen-challenge/inputs.py":
        "e8235b9dd4f5349ee1ae1e47331dba0a7dc9f8766002e229032484cb3b829959",
    "experiments/six-pairs/alternatives.py":
        "15ab52596ba495bd68281f2365fa3c36724022d0d35b1429979fa2b2d4daaf86",
    "experiments/six-pairs/boundary.py":
        "b13c3fb96ed7b16a9e3c1382711a17f5a613503f5e06479e3f9992bc11f9d50d",
    "experiments/six-pairs/compare.py":
        "bc97fc13bdea58e177755b1e22d555945363348a3c785087604b0be6f3693d53",
    "experiments/six-pairs/inputs.json":
        "26ceca51b6b3509e443de5ffafcc693df76b89d08dc198f4a334906c1e0f20ab",
    "experiments/six-pairs/mcgill_compat.m":
        "75e022edba8c9bd99e91524a76b5122562f30a05967268432bf05d5f7dddec83",
    "experiments/six-pairs/stage.py":
        "8d4c5a6b488d9ef71ff1705be85257429cdf4c8431b2fde33bdd9dde3d332f8a",
    "experiments/six-pairs/wavread.m":
        "5365e39dc719c0a21507c90780e5300ce87912e84c19a014a65ce2699463ac07",
    "experiments/verification/odaq_original.py":
        "615a4476ca92bbddf81df304e245095d82c6e47dd8c8d9bed04df278f38e6182",
    "mcgill.tar.gz":
        "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a",
    "reader.py":
        "0a48b80c61e71ab6cda813679a7c699a1bc679565fdb717f8be33a63c7ee37c3",
}


def canonical_receipt_pair(receipt):
    data = (json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")
    sidecar = f"{digest(data)}  odaq.json\n".encode("ascii")
    return data, sidecar


def verifier_repo(files, status="behind"):
    """Stand in for `gh api` on a verifier commit that exists, whether or not main contains it."""
    def gh(cmd):
        if cmd[:2] != ["gh", "api"]:
            raise AssertionError(f"Unexpected command: {cmd}")
        endpoint = cmd[2].removeprefix("repos/turian/verify2fmodel/")
        if endpoint.startswith("compare/heads/main..."):
            return json.dumps({"status": status}).encode()
        path = endpoint.removeprefix("contents/").partition("?ref=")[0]
        return json.dumps(dict(type="file", encoding="base64",
                               content=base64.b64encode(files[path]).decode())).encode()
    return gh


def ok_subprocess_run(*args, **kwargs):
    return subprocess.CompletedProcess(args[0], 0, stdout="PASS\n", stderr="")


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
                             verifier=dict(repository="turian/verify2fmodel", revision=PINNED_VERIFIER_SHA,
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

    def prior_version(self):
        major, minor, patch = (int(part) for part in self.version.split("."))
        if patch > 0:
            return f"{major}.{minor}.{patch - 1}"
        if minor > 0:
            return f"{major}.{minor - 1}.0"
        return f"{major - 1}.0.0"

    def make_odaq_receipt(self, *, version=None, source_sha=None, wheel_sha256=None, sdist_sha256=None,
                          mode="public", provenance="fresh", answers_sha256=None,
                          verifier_sha=PINNED_VERIFIER_SHA, observer_sha=PINNED_OBSERVER_SHA):
        ver = version or self.version
        src = source_sha or self.sha
        sdist_name, wheel_name = filenames(ver)
        sdist_hash = sdist_sha256 or self.hashes[self.names[0]]
        wheel_hash = wheel_sha256 or self.hashes[self.names[1]]
        zero = {"adb_b": 0.0, "avg_mod_diff_1b": 0.0, "clipped": 0.0, "raw": 0.0}
        orig_peak = {"adb_b": 4.4e-16, "avg_mod_diff_1b": 3.5e-14, "clipped": 2.8e-14, "raw": 2.8e-14}
        cpu_peak = {"adb_b": 4.4e-16, "avg_mod_diff_1b": 1.4e-14, "clipped": 1.4e-14, "raw": 1.4e-14}
        mcgill_sha = "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a"
        manifest_sha = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d"
        hist_sha = "f22e46423100923636dc121b35275674caaffcab"
        hub_rev = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
        if provenance == "fresh":
            mcgill = {
                "answers_sha256": answers_sha256,
                "archive_sha256": mcgill_sha,
                "fresh_pairs": 194,
                "provenance": "fresh",
                "reused_pairs": 0,
            }
        else:
            mcgill = {
                "answers_sha256": answers_sha256 or ("e" * 64),
                "archive_sha256": mcgill_sha,
                "fresh_pairs": 4,
                "provenance": provenance,
                "reused_pairs": 190,
            }
        if mcgill["answers_sha256"]:
            mcgill |= {"answers_cpu_model": "AMD EPYC-Milan Processor", "files_sha256": dict(MCGILL_FILES)}
        return {
            "budgets": {"adb_b": 1e-09, "avg_mod_diff_1b": 1e-08, "clipped": 4e-08, "raw": 4e-08},
            "candidate": {
                "distribution": PROJECT,
                "mode": mode,
                "repository": REPO,
                "sdist_filename": sdist_name,
                "sdist_sha256": sdist_hash,
                "source_sha": src,
                "verifier_sha": verifier_sha,
                "version": ver,
                "wheel_filename": wheel_name,
                "wheel_sha256": wheel_hash,
            },
            "distinct_pcm_pairs": 194,
            "historical_product_sha": hist_sha,
            "manifest_sha256": manifest_sha,
            "maximum_absolute_error_between_cpu_modes": cpu_peak,
            "maximum_absolute_error_between_cpu_modes_by_condition": {
                "DE": cpu_peak, "LP": zero, "PE": zero, "SH": zero, "TM": zero, "UN": zero,
            },
            "maximum_absolute_error_from_original": orig_peak,
            "maximum_absolute_error_from_original_by_condition": {
                "DE": orig_peak, "LP": zero, "PE": zero, "SH": zero, "TM": zero, "UN": zero,
            },
            "mcgill": mcgill,
            "observer_sha": observer_sha,
            "odaq_source": {
                "dataset": "turian/ODAQ-Collection",
                "manifest_sha256": manifest_sha,
                "revision": hub_rev,
            },
            "profile": "mcgill-v1r0-basic",
            "references": 22,
            "retained_frames": 121191,
            "runtime": {
                "arch": "x86_64",
                "cpu_cores": 32,
                "cpu_model": "AMD EPYC-Milan Processor",
                "ffmpeg": "6.1.1",
                "mcgill_archive_sha256": mcgill_sha,
                "observer_revision": hist_sha,
                "octave": "9.4.0",
                "os": "linux",
                "python": "3.12.12",
                "thread_limits": {
                    "MKL_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
                "torch": "2.13.0+cpu",
                "workers": 32,
            },
            "schema_version": 2,
            "source_sha": src,
            "study": "ODAQ-v1-BSU-full",
            "timings_s": {
                "acquire_s": 12.5,
                "cpu_s": 42.0,
                "mcgill_s": 310.25,
                "replay_s": 355.0,
                "setup_s": 8.0,
                "total_s": 375.5,
            },
            "trials": 210,
            "trials_by_condition": {"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28},
            "verdict": "PASS",
            "verifier_sha": verifier_sha,
        }

    def check_jobs(self, mode="private", *, has_odaq_receipt=False):
        check_run(self.qual_run, self.artifact, self.jobs, sha=self.sha, run_id=12, artifact_id=13,
                  archive_hash="a"*64, version=self.version, mode=mode, has_odaq_receipt=has_odaq_receipt)

    def test_actions_provenance(self):
        for mode, has_receipt in (("private", False), ("public", True)):
            self.check_jobs(mode, has_odaq_receipt=has_receipt)
            for target, values in ((self.qual_run, {"path": ".github/workflows/other.yml"}),
                                   (self.qual_run, {"conclusion": "failure"}), (self.artifact, {"expired": True}),
                                   (self.artifact, {"workflow_run": {"id": 11, "head_sha": self.sha}}),
                                   (self.jobs[0], {"conclusion": "skipped"}), (self.jobs[0], {"conclusion": "failure"}),
                                   (self.jobs[1], {"conclusion": "failure"}), (self.jobs[1], {"run_attempt": 0})):
                with self.subTest(mode=mode, values=values), patch.dict(target, values):
                    with self.assertRaises(ValueError):
                        self.check_jobs(mode, has_odaq_receipt=has_receipt)
            for index in range(len(self.jobs)):
                with self.subTest(mode=mode, missing=self.jobs[index]["name"]), \
                     patch.object(self, "jobs", [job for i, job in enumerate(self.jobs) if i != index]):
                    with self.assertRaisesRegex(ValueError, "Missing or unsuccessful"):
                        self.check_jobs(mode, has_odaq_receipt=has_receipt)

    def test_public_release_requires_odaq_evidence_and_fails_closed_if_hosted_fails(self):
        # Public promotion without an off-GitHub receipt MUST still require hosted ODAQ.
        with self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
            self.check_jobs("public")
        caller_job = dict(self.jobs[0], name="ODAQ full-reference replay", conclusion="skipped")
        with patch.object(self, "jobs", [*self.jobs, caller_job]):
            with self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
                self.check_jobs("public")
            # With an off-GitHub receipt, a skipped hosted ODAQ caller is allowed...
            self.check_jobs("public", has_odaq_receipt=True)
            # ...but any non-skipped/non-success caller state still fails closed.
            for change in ({"conclusion": "failure"}, {"conclusion": "cancelled"},
                           {"status": "in_progress"}, {"run_attempt": 0}):
                with self.subTest(caller_change=change), patch.dict(caller_job, change), \
                     self.assertRaisesRegex(ValueError, "ODAQ full-reference replay"):
                    self.check_jobs("public", has_odaq_receipt=True)
        # If include_odaq=true was requested, the hosted ODAQ job satisfies public mode when successful...
        job = dict(self.jobs[0], name="ODAQ full-reference replay / ODAQ original-driver comparison")
        self.jobs.append(job)
        self.check_jobs("public")
        self.check_jobs("public", has_odaq_receipt=True)
        # ...and fails closed if it failed, cancelled, skipped, or ran on another attempt.
        for mode, has_receipt in (("public", False), ("public", True), ("private", False)):
            for change in ({"conclusion": "failure"}, {"conclusion": "cancelled"},
                           {"conclusion": "skipped"}, {"status": "in_progress"}, {"run_attempt": 0}):
                with self.subTest(mode=mode, has_receipt=has_receipt, change=change), patch.dict(job, change), \
                     self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
                    self.check_jobs(mode, has_odaq_receipt=has_receipt)

    def test_off_github_odaq_receipt_controls(self):
        sdist_hash = self.hashes[self.names[0]]
        wheel_hash = self.hashes[self.names[1]]
        fresh = self.make_odaq_receipt()
        fresh_bytes, fresh_sha = canonical_receipt_pair(fresh)

        def check(receipt_bytes, sha_bytes, **kwargs):
            params = dict(
                version=self.version,
                source_sha=self.sha,
                wheel_sha256=wheel_hash,
                sdist_sha256=sdist_hash,
                mode="public",
                verifier_cmd=["fake-replay-odaq"],
                expected_sha256=digest(receipt_bytes),
            )
            if kwargs.get("prior_fresh_receipt"):
                params["prior_fresh_sha256"] = digest(kwargs["prior_fresh_receipt"][0])
            params.update(kwargs)
            return verify_odaq_receipt(receipt_bytes, sha_bytes, **params)

        with patch("publish_candidate.subprocess.run", side_effect=ok_subprocess_run) as run_mock:
            verified_digest, parsed = check(fresh_bytes, fresh_sha)
            self.assertEqual(verified_digest, digest(fresh_bytes))
            self.assertEqual(parsed["verdict"], "PASS")
            self.assertEqual(run_mock.call_count, 1)

            # Missing or tampered sidecar / receipt bytes must fail.
            for label, r_bytes, s_bytes, pattern in (
                ("missing_receipt", b"", fresh_sha, "Missing ODAQ receipt"),
                ("missing_sidecar", fresh_bytes, b"", "Missing ODAQ receipt"),
                ("wrong_digest", fresh_bytes, f"{'0' * 64}  odaq.json\n".encode(), "sidecar mismatch"),
                ("wrong_filename", fresh_bytes, f"{digest(fresh_bytes)}  other.json\n".encode(), "sidecar mismatch"),
                ("missing_lf", fresh_bytes, fresh_sha.rstrip(b"\n"), "sidecar format"),
                ("extra_line", fresh_bytes, fresh_sha + fresh_sha, "sidecar format"),
            ):
                with self.subTest(sidecar=label), self.assertRaisesRegex(ValueError, pattern):
                    check(r_bytes, s_bytes)

            # Mutated receipt fields must fail with matching reasons.
            mutations = (
                ("wrong_schema", lambda r: r.__setitem__("schema_version", 1), "schema_version"),
                ("wrong_verdict", lambda r: r.__setitem__("verdict", "FAIL"), "verdict"),
                ("wrong_version", lambda r: r["candidate"].__setitem__("version", "9.9.9"), "version mismatch"),
                ("wrong_top_source_sha", lambda r: r.__setitem__("source_sha", "1" * 40), "source_sha mismatch"),
                ("wrong_cand_source_sha", lambda r: r["candidate"].__setitem__("source_sha", "1" * 40), "source_sha mismatch"),
                ("wrong_wheel_sha256", lambda r: r["candidate"].__setitem__("wheel_sha256", "2" * 64), "wheel_sha256 mismatch"),
                ("wrong_sdist_sha256", lambda r: r["candidate"].__setitem__("sdist_sha256", "3" * 64), "sdist_sha256 mismatch"),
                ("wrong_mode", lambda r: r["candidate"].__setitem__("mode", "private"), "candidate mode"),
                ("wrong_verifier_sha", lambda r: r.__setitem__("verifier_sha", "4" * 40), "verifier_sha mismatch"),
                ("wrong_cand_verifier_sha", lambda r: r["candidate"].__setitem__("verifier_sha", "4" * 40), "verifier_sha mismatch"),
                ("wrong_observer_sha", lambda r: r.__setitem__("observer_sha", "5" * 40), "observer_sha mismatch"),
                ("bad_provenance", lambda r: r["mcgill"].__setitem__("provenance", "cached"), "provenance"),
            )
            for label, mutate, pattern in mutations:
                mutated = json.loads(fresh_bytes.decode("utf-8"))
                mutate(mutated)
                m_bytes, m_sha = canonical_receipt_pair(mutated)
                with self.subTest(mutation=label), self.assertRaisesRegex(ValueError, pattern):
                    check(m_bytes, m_sha)

            # An edited record with a rewritten sidecar is consistent; only the supplied digest rejects it.
            edited = json.loads(fresh_bytes)
            edited["timings_s"]["total_s"] += 1.0
            run_mock.reset_mock()
            with self.assertRaisesRegex(ValueError, "differs from the supplied"):
                check(*canonical_receipt_pair(edited), expected_sha256=digest(fresh_bytes))
            run_mock.assert_not_called()

            # Unexpected prior receipt passed for a fresh receipt must fail.
            with self.assertRaisesRegex(ValueError, "Unexpected prior fresh ODAQ receipt"):
                check(fresh_bytes, fresh_sha, prior_fresh_receipt=(fresh_bytes, fresh_sha),
                      prior_fresh_version=self.prior_version())

            # Reused answers policy: require an earlier passing fresh receipt with identical answers_sha256.
            answers_pin = "d" * 64
            prior_ver = self.prior_version()
            reused = self.make_odaq_receipt(provenance="reused", answers_sha256=answers_pin)
            reused_bytes, reused_sha = canonical_receipt_pair(reused)
            prior_fresh = self.make_odaq_receipt(version=prior_ver, provenance="fresh", answers_sha256=answers_pin)
            prior_bytes, prior_sha = canonical_receipt_pair(prior_fresh)

            # Reused with matching valid earlier fresh receipt passes and verifies both receipts.
            run_mock.reset_mock()
            check(reused_bytes, reused_sha, prior_fresh_receipt=(prior_bytes, prior_sha),
                  prior_fresh_version=prior_ver)
            self.assertEqual(["--saved-answers" in call.args[0] for call in run_mock.call_args_list], [False, True])

            # The earlier run may have used another observer commit, but not another McGill file.
            moved = copy.deepcopy(prior_fresh)
            moved["observer_sha"] = "1" * 40
            moved_pair = canonical_receipt_pair(moved)
            check(reused_bytes, reused_sha, prior_fresh_receipt=moved_pair, prior_fresh_version=prior_ver)
            for name in MCGILL_FILES:
                changed = copy.deepcopy(moved)
                changed["mcgill"]["files_sha256"][name] = "0" * 64
                with self.subTest(file=name), self.assertRaisesRegex(ValueError, f"files changed.*: {name}$"):
                    check(reused_bytes, reused_sha, prior_fresh_receipt=canonical_receipt_pair(changed),
                          prior_fresh_version=prior_ver)
            unnamed = copy.deepcopy(moved)
            del unnamed["mcgill"]["files_sha256"]
            with self.assertRaisesRegex(ValueError, "Missing ODAQ receipt files_sha256"):
                check(reused_bytes, reused_sha, prior_fresh_receipt=canonical_receipt_pair(unnamed),
                      prior_fresh_version=prior_ver)
            # This release's own receipt still needs the pinned observer commit.
            ours_moved = copy.deepcopy(reused)
            ours_moved["observer_sha"] = "1" * 40
            with self.assertRaisesRegex(ValueError, "observer_sha mismatch"):
                check(*canonical_receipt_pair(ours_moved), prior_fresh_receipt=moved_pair,
                      prior_fresh_version=prior_ver)

            # The earlier fresh receipt needs its own supplied digest.
            for pin in (None, "0" * 64):
                with self.subTest(prior_pin=pin), self.assertRaisesRegex(ValueError, "differs from the supplied"):
                    check(reused_bytes, reused_sha, prior_fresh_receipt=(prior_bytes, prior_sha),
                          prior_fresh_version=prior_ver, prior_fresh_sha256=pin)

            # Reused without earlier fresh receipt fails.
            with self.assertRaisesRegex(ValueError, "earlier fresh ODAQ receipt"):
                check(reused_bytes, reused_sha)

            # Reused with same or newer prior version fails.
            with self.assertRaisesRegex(ValueError, "must precede"):
                check(reused_bytes, reused_sha, prior_fresh_receipt=(prior_bytes, prior_sha),
                      prior_fresh_version=self.version)

            # Reused with mismatched answers_sha256 fails.
            bad_answers = self.make_odaq_receipt(version=prior_ver, provenance="fresh", answers_sha256="c" * 64)
            with self.assertRaisesRegex(ValueError, "answers_sha256 does not match"):
                check(reused_bytes, reused_sha, prior_fresh_receipt=canonical_receipt_pair(bad_answers),
                      prior_fresh_version=prior_ver)

            # Reused with non-fresh prior receipt fails.
            prior_reused = self.make_odaq_receipt(version=prior_ver, provenance="reused", answers_sha256=answers_pin)
            with self.assertRaisesRegex(ValueError, "mcgill.provenance == 'fresh'"):
                check(reused_bytes, reused_sha, prior_fresh_receipt=canonical_receipt_pair(prior_reused),
                      prior_fresh_version=prior_ver)

            # Reused with failing prior verdict fails.
            prior_fail = self.make_odaq_receipt(version=prior_ver, provenance="fresh", answers_sha256=answers_pin)
            prior_fail["verdict"] = "FAIL"
            with self.assertRaisesRegex(ValueError, "passing schema_version 2"):
                check(reused_bytes, reused_sha, prior_fresh_receipt=canonical_receipt_pair(prior_fail),
                      prior_fresh_version=prior_ver)

            # Reused with tampered prior sidecar fails.
            with self.assertRaisesRegex(ValueError, "sidecar mismatch"):
                check(reused_bytes, reused_sha,
                      prior_fresh_receipt=(prior_bytes, f"{'0' * 64}  odaq.json\n".encode()),
                      prior_fresh_version=prior_ver)

        # Pinned replay_odaq --verify-receipt exiting non-zero must fail closed.
        failing_run = lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="receipt budgets")
        with patch("publish_candidate.subprocess.run", side_effect=failing_run), \
             self.assertRaisesRegex(ValueError, "Pinned replay_odaq --verify-receipt failed"):
            check(fresh_bytes, fresh_sha)

        # Missing file on verify2fmodel raises ValueError cleanly.
        with patch("publish_candidate.require_on_verifier_main"), \
             patch("publish_candidate.subprocess.check_output",
                   side_effect=subprocess.CalledProcessError(1, ["gh", "api"])), \
             self.assertRaisesRegex(ValueError, "Missing turian/verify2fmodel file"):
            verify_off_github_odaq("9" * 40, expected_sha256=digest(fresh_bytes), version=self.version, source_sha=self.sha,
                                   wheel_sha256=wheel_hash, sdist_sha256=sdist_hash,
                                   mode="public", verifier_cmd=["fake-replay-odaq"])

    def test_receipt_commit_must_be_on_verifier_main(self):
        receipt, sidecar = canonical_receipt_pair(self.make_odaq_receipt())
        base = f"results/{PROJECT}/{self.version}"
        files = {f"{base}/odaq.json": receipt, f"{base}/odaq.sha256": sidecar}

        def verify(ref="9" * 40):
            return verify_off_github_odaq(ref, expected_sha256=digest(receipt), version=self.version, source_sha=self.sha,
                                          wheel_sha256=self.hashes[self.names[1]],
                                          sdist_sha256=self.hashes[self.names[0]],
                                          mode="public", verifier_cmd=["fake-replay-odaq"])

        # The same valid receipt is served for every status, so only the branch check can reject it.
        with patch("publish_candidate.subprocess.run", side_effect=ok_subprocess_run) as run:
            for status in ("behind", "identical"):
                with self.subTest(status=status), \
                     patch("publish_candidate.subprocess.check_output", side_effect=verifier_repo(files, status)):
                    self.assertEqual(verify()[0], digest(receipt))
            run.reset_mock()
            for status in ("ahead", "diverged", None):
                with self.subTest(status=status), \
                     patch("publish_candidate.subprocess.check_output", side_effect=verifier_repo(files, status)), \
                     self.assertRaisesRegex(ValueError, "is not on main"):
                    verify()
            with patch("publish_candidate.subprocess.check_output",
                       side_effect=subprocess.CalledProcessError(1, ["gh", "api"])), \
                 self.assertRaisesRegex(ValueError, "Could not compare"):
                verify()
            with self.assertRaisesRegex(ValueError, "40-character"):
                verify("main")
            run.assert_not_called()

    def test_reused_answers_need_the_retained_fresh_receipt(self):
        pin, prior_version = "d" * 64, self.prior_version()
        receipt, sidecar = canonical_receipt_pair(self.make_odaq_receipt(provenance="reused", answers_sha256=pin))
        base = f"results/{PROJECT}"
        ours = {f"{base}/{self.version}/odaq.json": receipt, f"{base}/{self.version}/odaq.sha256": sidecar}

        def at(folder, answers_sha256=pin, provenance="fresh", mode="public", more_files=()):
            made = self.make_odaq_receipt(
                version=prior_version, provenance=provenance, answers_sha256=answers_sha256, mode=mode)
            made["mcgill"]["files_sha256"] |= dict(more_files)
            prior = canonical_receipt_pair(made)
            return prior[0], {f"{folder}/odaq.json": prior[0], f"{folder}/odaq.sha256": prior[1]}

        def verify(prior, files):
            with patch("publish_candidate.subprocess.run", side_effect=ok_subprocess_run), \
                 patch("publish_candidate.subprocess.check_output",
                       side_effect=verifier_repo({**ours, **files}, "identical")):
                return verify_off_github_odaq(
                    "9" * 40, expected_sha256=digest(receipt), version=self.version, source_sha=self.sha,
                    wheel_sha256=self.hashes[self.names[1]], sdist_sha256=self.hashes[self.names[0]],
                    mode="public", verifier_cmd=["fake-replay-odaq"],
                    prior_fresh_version=prior_version, prior_fresh_sha256=digest(prior))[0]

        self.assertEqual(verify(*at("results/mcgill-answers")), digest(receipt))
        # The record of the released version did not save these answers, so it cannot vouch for them.
        with self.assertRaises(KeyError):
            verify(*at(f"{base}/{prior_version}"))
        with self.assertRaisesRegex(ValueError, "answers_sha256 does not match"):
            verify(*at("results/mcgill-answers", answers_sha256="c" * 64))
        with self.assertRaisesRegex(ValueError, "must have mcgill.provenance == 'fresh'"):
            verify(*at("results/mcgill-answers", provenance="reused"))
        with self.assertRaisesRegex(ValueError, "candidate identity mismatch"):
            verify(*at("results/mcgill-answers", mode="private"))
        with self.assertRaisesRegex(ValueError, "changed since the prior fresh ODAQ receipt: only-there.m"):
            verify(*at("results/mcgill-answers", more_files={"only-there.m": "a" * 64}))

    def test_verifier_process_gets_only_path(self):
        # Run a real child process: it fails if it can see anything beyond PATH.
        script = self.tmp / "verifier.py"
        script.write_text("import os, sys\n"
                          "extra = set(os.environ) - {'PATH', 'LC_CTYPE', '__CF_USER_TEXT_ENCODING'}\n"
                          "sys.exit(f'extra environment: {sorted(extra)}' if extra or 'PATH' not in os.environ else 0)\n")
        with patch.dict(os.environ, {"GH_TOKEN": "placeholder", "UNRELATED": "1"}):
            publish_candidate.run_odaq_verifier(b"{}", b"", [sys.executable, "-I", str(script)])

    def test_real_pinned_odaq_verifier_binary(self):
        verifier_bin = os.getenv("ODAQ_VERIFIER_BIN")
        if not verifier_bin:
            self.skipTest("ODAQ_VERIFIER_BIN not set")
        sdist_hash = self.hashes[self.names[0]]
        wheel_hash = self.hashes[self.names[1]]
        answers_pin = "d" * 64
        prior_ver = self.prior_version()

        fresh_bytes, fresh_sha = canonical_receipt_pair(self.make_odaq_receipt())
        verify_odaq_receipt(fresh_bytes, fresh_sha, version=self.version, source_sha=self.sha,
                            wheel_sha256=wheel_hash, sdist_sha256=sdist_hash, mode="public",
                            verifier_cmd=[verifier_bin], expected_sha256=digest(fresh_bytes))

        reused_bytes, reused_sha = canonical_receipt_pair(
            self.make_odaq_receipt(provenance="reused", answers_sha256=answers_pin)
        )
        # The run that saved the answers may have used an earlier observer commit.
        for observer_sha in (PINNED_OBSERVER_SHA, "1" * 40):
            prior_bytes, prior_sha = canonical_receipt_pair(self.make_odaq_receipt(
                version=prior_ver, provenance="fresh", answers_sha256=answers_pin, observer_sha=observer_sha))
            verify_odaq_receipt(reused_bytes, reused_sha, version=self.version, source_sha=self.sha,
                                wheel_sha256=wheel_hash, sdist_sha256=sdist_hash, mode="public",
                                verifier_cmd=[verifier_bin], prior_fresh_receipt=(prior_bytes, prior_sha),
                                prior_fresh_version=prior_ver, expected_sha256=digest(reused_bytes),
                                prior_fresh_sha256=digest(prior_bytes))

        # Even a consistent receipt and sidecar must fail with the legacy driver.
        legacy = self.make_odaq_receipt()
        legacy["historical_product_sha"] = "491f4d35d0210c5cdd0daead2003980547bd8a46"
        legacy["runtime"]["observer_revision"] = legacy["historical_product_sha"]
        legacy_bytes, legacy_sha = canonical_receipt_pair(legacy)
        with self.assertRaisesRegex(ValueError, "receipt historical_product_sha"):
            verify_odaq_receipt(legacy_bytes, legacy_sha, expected_sha256=digest(legacy_bytes), version=self.version, source_sha=self.sha,
                                wheel_sha256=wheel_hash, sdist_sha256=sdist_hash, mode="public",
                                verifier_cmd=[verifier_bin])

        # Non-canonical pretty-printed JSON with a matching sidecar must be rejected by replay_odaq.
        pretty_bytes = (json.dumps(self.make_odaq_receipt(), indent=2, sort_keys=True) + "\n").encode("ascii")
        pretty_sha = f"{digest(pretty_bytes)}  odaq.json\n".encode("ascii")
        with self.assertRaisesRegex(ValueError, "Pinned replay_odaq --verify-receipt failed"):
            verify_odaq_receipt(pretty_bytes, pretty_sha, expected_sha256=digest(pretty_bytes), version=self.version, source_sha=self.sha,
                                wheel_sha256=wheel_hash, sdist_sha256=sdist_hash, mode="public",
                                verifier_cmd=[verifier_bin])

        # Receipt exceeding error budgets must be rejected by replay_odaq.
        over_budget = self.make_odaq_receipt()
        over_budget["maximum_absolute_error_from_original"]["raw"] = 1.0
        over_budget["maximum_absolute_error_from_original_by_condition"]["DE"]["raw"] = 1.0
        over_bytes, over_sha = canonical_receipt_pair(over_budget)
        with self.assertRaisesRegex(ValueError, "Pinned replay_odaq --verify-receipt failed"):
            verify_odaq_receipt(over_bytes, over_sha, expected_sha256=digest(over_bytes), version=self.version, source_sha=self.sha,
                                wheel_sha256=wheel_hash, sdist_sha256=sdist_hash, mode="public",
                                verifier_cmd=[verifier_bin])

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
        odaq_receipt_ref = "7" * 40
        receipt_bytes, receipt_sha = canonical_receipt_pair(self.make_odaq_receipt())
        odaq_receipt_pin = f"{odaq_receipt_ref}:{digest(receipt_bytes)}"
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
                   RUNNER_TEMP=str(self.tmp), GITHUB_OUTPUT=str(output), GITHUB_STEP_SUMMARY=str(self.tmp / "summary"),
                   ODAQ_RECEIPT_REF=odaq_receipt_pin, ODAQ_VERIFIER_BIN="/fake/replay_odaq")
        real_archives = os.getenv("CONTROL_ARCHIVES")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.object(publish_candidate, "ROOT", root))
        self.enterContext(patch.object(sys, "argv", ["publish_candidate.py", "preflight"]))
        commands = self.enterContext(patch("publish_candidate.subprocess"))
        index = self.enterContext(patch("publish_candidate.urlopen"))
        receipt_files = {
            f"results/{PROJECT}/{self.version}/odaq.json": receipt_bytes,
            f"results/{PROJECT}/{self.version}/odaq.sha256": receipt_sha,
        }
        commands.CalledProcessError = subprocess.CalledProcessError
        commands.check_output.side_effect = verifier_repo(receipt_files)

        for fixture, change, reason in (
            (os.environ, {"GITHUB_REF": "refs/heads/main"}, "exact release tag"),
            (os.environ, {"GITHUB_REF": "refs/tags/v0.0.0"}, "exact release tag"),
            (os.environ, {"PRIOR_FRESH_ODAQ_VERSION": self.prior_version(), "ODAQ_RECEIPT_REF": ""},
             "PRIOR_FRESH_ODAQ_VERSION requires ODAQ_RECEIPT_REF"),
            (os.environ, {"ODAQ_RECEIPT_REF": odaq_receipt_ref}, "COMMIT:SHA256"),
            (os.environ, {"PRIOR_FRESH_ODAQ_VERSION": self.prior_version()}, "VERSION:SHA256"),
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

        # Public preflight with skipped hosted ODAQ and NO off-GitHub receipt must fail closed.
        index.side_effect = self.enterContext(HTTPError("", 404, "Absent", {}, None))
        with patch.dict(os.environ, {"ODAQ_RECEIPT_REF": "", "ODAQ_VERIFIER_BIN": ""}), \
             self.assertRaisesRegex(ValueError, "ODAQ original-driver comparison"):
            publish_candidate.main()

        def run(cmd, *, check=False, stdout=None, capture_output=False, text=False, env=None):
            if stdout is not None:
                self.download(cmd, stdout=stdout, check=check)
            elif cmd[0] == "/fake/replay_odaq":
                self.assertEqual(cmd[1], "--verify-receipt")
                self.assertEqual(cmd[3], "--receipt-sha256")
                return subprocess.CompletedProcess(cmd, 0, stdout="PASS\n", stderr="")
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
        self.assertEqual(commands.run.call_count, 3)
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
             patch("publish_candidate.urlopen", return_value=BytesIO(b"changed served bytes")) as opened, \
             patch("publish_candidate.time.sleep") as sleeper:
            with self.assertRaisesRegex(ValueError, "Served bytes differ"):
                fetch_served(self.version, self.hashes, self.tmp / "download")
        self.assertEqual(opened.call_count, 1)  # Wrong bytes are never fetched again.
        sleeper.assert_not_called()

    def test_a_served_file_is_fetched_again_only_after_a_network_or_server_error(self):
        name = self.names[0]
        entry = dict(filename=name, yanked=False, digests={"sha256": self.hashes[name]},
                     url=f"https://files.pythonhosted.org/packages/{name}")
        hashes = {name: self.hashes[name]}
        server_error, absent = (self.enterContext(HTTPError("", code, "", {}, None)) for code in (503, 404))
        cut = self.enterContext(BytesIO())
        cut.read = Mock(side_effect=IncompleteRead(b"part", 9))
        good, wrong = BytesIO(self.files[name]), BytesIO(b"changed served bytes")
        for case, (replies, failure, fetches) in enumerate((
            ((TimeoutError(), server_error, good), None, 3),
            ((cut, BytesIO(self.files[name])), None, 2),
            ((ConnectionResetError(), wrong, good), ValueError, 2),
            ((absent, good), HTTPError, 1),
            ((TimeoutError(), TimeoutError(), TimeoutError(), good), TimeoutError, 3),
        )):
            destination = self.tmp / f"retry-{case}"
            with self.subTest(case=case), \
                    patch("publish_candidate.pypi_files", side_effect=[IncompleteRead(b""), [entry]]), \
                    patch("publish_candidate.urlopen", side_effect=replies) as opened, \
                    patch("publish_candidate.time.sleep"), redirect_stdout(StringIO()), \
                    self.assertRaises(failure) if failure else nullcontext():
                fetch_served(self.version, hashes, destination)
            self.assertEqual(opened.call_count, fetches)
            self.assertEqual((destination / name).exists(), failure is None)

    def test_served_retry_window_handles_fastly_negative_cache(self):
        self.assertGreaterEqual(sum(SERVED_POLL_DELAYS), 180)
        self.assertTrue(all(step > 0 for step in SERVED_POLL_DELAYS))
        self.assertEqual(list(SERVED_POLL_DELAYS), sorted(SERVED_POLL_DELAYS))
        entries = [dict(filename=n, yanked=False, digests={"sha256": h},
                        url=f"https://files.pythonhosted.org/packages/{n}") for n, h in self.hashes.items()]

        def open_served(url, *, timeout):
            name = url.rsplit("/", 1)[-1]
            return BytesIO(self.files[name])

        # Survive negative-cache 404s past the old 30s window and partial visibility before succeeding.
        delayed = [None] * 8 + [entries[:1], entries]
        dest = self.tmp / "served-ok"
        with patch("publish_candidate.pypi_files", side_effect=delayed), \
             patch("publish_candidate.urlopen", side_effect=open_served), \
             patch("publish_candidate.time.sleep") as sleeper, \
             redirect_stdout(StringIO()):
            fetch_served(self.version, self.hashes, dest)
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], list(SERVED_POLL_DELAYS[:9]))
        for name, content in self.files.items():
            self.assertEqual((dest / name).read_bytes(), content)

        # Exhausting the full window fails closed without sleeping after the final attempt.
        with patch("publish_candidate.pypi_files", return_value=None) as polled, \
             patch("publish_candidate.time.sleep") as sleeper, \
             redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "PyPI serves"):
                fetch_served(self.version, self.hashes, self.tmp / "served-timeout")
        self.assertEqual(polled.call_count, len(SERVED_POLL_DELAYS) + 1)
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], list(SERVED_POLL_DELAYS))

        # Temporary server errors and timeouts are retried until the files appear.
        server_error = self.enterContext(HTTPError("", 503, "Unavailable", {}, None))
        with patch("publish_candidate.pypi_files", side_effect=[server_error, TimeoutError(), entries]), \
             patch("publish_candidate.urlopen", side_effect=open_served), \
             patch("publish_candidate.time.sleep") as sleeper, \
             redirect_stdout(StringIO()):
            fetch_served(self.version, self.hashes, self.tmp / "served-recovered")
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], list(SERVED_POLL_DELAYS[:2]))

        # An outage that outlasts the window fails with the server's error.
        with patch("publish_candidate.pypi_files", side_effect=server_error), \
             patch("publish_candidate.time.sleep") as sleeper, \
             redirect_stdout(StringIO()):
            with self.assertRaises(HTTPError):
                fetch_served(self.version, self.hashes, self.tmp / "served-503")
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], list(SERVED_POLL_DELAYS))

        # Any other HTTP error propagates at once.
        forbidden = self.enterContext(HTTPError("", 403, "Forbidden", {}, None))
        with patch("publish_candidate.pypi_files", side_effect=forbidden), \
             patch("publish_candidate.time.sleep") as sleeper:
            with self.assertRaises(HTTPError):
                fetch_served(self.version, self.hashes, self.tmp / "served-403")
        sleeper.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Read a main-branch qualification and print a resumable receipt. Never dispatch or publish."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import zipfile

from publish_candidate import (
    ODAQ_CALLER_JOB,
    ODAQ_JOB,
    REPO,
    ROOT,
    WORKFLOW,
    api,
    check_candidate,
    check_run,
    filenames,
    parse_odaq_pins,
    require,
    unpack,
    verify_off_github_odaq,
)


def inspect_run(sha, run_id, mode, *, acquire_only=False, odaq_receipt_ref="", prior_fresh_odaq_version="", odaq_verifier_bin=""):
    require(re.fullmatch("[0-9a-f]{40}", sha) and run_id > 0, "Use a full commit and positive run ID")
    odaq_receipt_ref = odaq_receipt_ref.strip()
    prior_fresh_odaq_version = prior_fresh_odaq_version.strip()
    if acquire_only:
        require(mode == "public" and not any([odaq_receipt_ref, prior_fresh_odaq_version, odaq_verifier_bin]),
                "Acquisition requires public mode without ODAQ receipt options")
    if prior_fresh_odaq_version:
        require(bool(odaq_receipt_ref), "prior-fresh-odaq-version requires odaq-receipt-ref")
    if odaq_receipt_ref:
        require(mode == "public", "odaq-receipt-ref is only valid for public mode")
        odaq_receipt_ref, odaq_sha256, prior_fresh_odaq_version, prior_sha256 = parse_odaq_pins(
            odaq_receipt_ref, prior_fresh_odaq_version)
    endpoint = f"actions/runs/{run_id}"
    run = api(endpoint)
    require(run["head_sha"] == sha and run["path"] == WORKFLOW and run["head_branch"] == "main"
            and run["event"] == "workflow_dispatch", "Expected the selected qualification on main")
    attempt = run["run_attempt"]
    print(f"{mode} qualification {run['html_url']}/attempts/{attempt} at {sha}")
    if run["status"] != "completed":
        print("PENDING", run["status"])
        return 3
    if run["conclusion"] != "success":
        print("FAIL", run["conclusion"])
        return 1

    jobs = api(f"{endpoint}/attempts/{attempt}/jobs?per_page=100")
    artifacts = api(f"{endpoint}/artifacts?per_page=100")
    matches = [a for a in artifacts["artifacts"] if a["name"] == "qualified-dist"]
    if (len(matches) != 1 or matches[0]["expired"] or jobs["total_count"] != len(jobs["jobs"])
            or artifacts["total_count"] != len(artifacts["artifacts"])):
        print("BLOCKED incomplete inventory or missing, expired or ambiguous qualified-dist")
        return 2

    artifact_id = matches[0]["id"]
    artifact = api(f"actions/artifacts/{artifact_id}")
    digest = artifact["digest"].removeprefix("sha256:")
    metadata = subprocess.check_output(["git", "show", f"{sha}:pyproject.toml"], cwd=ROOT)
    version = tomllib.loads(metadata.decode("utf-8"))["project"]["version"]
    checkout_version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    require(checkout_version == version, "Checkout version differs from selected commit")
    provenance = dict(sha=sha, run_id=run_id, artifact_id=artifact_id, archive_hash=digest, version=version)
    if acquire_only:
        check_candidate(run, artifact, jobs["jobs"], **provenance)
        require([job["conclusion"] for job in jobs["jobs"] if job["name"] in {ODAQ_CALLER_JOB, ODAQ_JOB}]
                == ["skipped"], "Acquisition requires an explicitly skipped hosted ODAQ caller")
    else:
        check_run(run, artifact, jobs["jobs"], **provenance, mode=mode, has_odaq_receipt=bool(odaq_receipt_ref))
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "qualified.zip"
        with archive.open("xb") as output:
            subprocess.run(["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip"],
                           stdout=output, check=True)
        hashes = unpack(archive, digest, Path(tmp), sha=sha, run_id=run_id, attempt=attempt,
                        version=version, mode=mode)
    summary = dict(mode=mode, version=version, commit=sha, qualification_run=run_id,
                   attempt=attempt, artifact_id=artifact_id, artifact_sha256=digest,
                   expires=artifact["expires_at"], files=hashes)
    if acquire_only:
        print(json.dumps(dict(summary, purpose="candidate_acquisition", odaq="pending", promotion_ready=False),
                         sort_keys=True))
        print("CANDIDATE ONLY — ODAQ evidence required before public handoff")
        return 0
    if odaq_receipt_ref:
        verifier_bin = (odaq_verifier_bin or os.environ.get("ODAQ_VERIFIER_BIN", "")).strip()
        require(bool(verifier_bin),
                "Set --odaq-verifier-bin or ODAQ_VERIFIER_BIN to verify an off-GitHub ODAQ receipt")
        source, wheel = filenames(version)
        odaq_digest, _ = verify_off_github_odaq(
            odaq_receipt_ref,
            version=version,
            source_sha=sha,
            wheel_sha256=hashes[wheel],
            sdist_sha256=hashes[source],
            mode=mode,
            verifier_cmd=[verifier_bin],
            expected_sha256=odaq_sha256,
            prior_fresh_version=prior_fresh_odaq_version,
            prior_fresh_sha256=prior_sha256,
        )
        summary["odaq_receipt_ref"] = odaq_receipt_ref
        summary["odaq_receipt_sha256"] = odaq_digest
        if prior_fresh_odaq_version:
            summary["prior_fresh_odaq_version"] = prior_fresh_odaq_version
    print(json.dumps(summary, sort_keys=True))
    print(f"PASS {mode} archive handoff")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="reviewed 40-character commit")
    parser.add_argument("--run", required=True, type=int, help="release-qualification.yml run ID")
    parser.add_argument("--mode", required=True, choices=("private", "public"))
    parser.add_argument("--acquire-only", action="store_true",
                        help="read the public candidate for off-GitHub ODAQ replay without qualifying promotion")
    parser.add_argument("--odaq-receipt-ref", default="",
                        help="COMMIT:SHA256: turian/verify2fmodel commit with off-GitHub schema-2 odaq.json and odaq.sha256, "
                             "and the SHA-256 of odaq.json saved from the devbox run")
    parser.add_argument("--prior-fresh-odaq-version", default="",
                        help="VERSION:SHA256: earlier version whose fresh ODAQ receipt in results/mcgill-answers "
                             "shares answers_sha256, and the SHA-256 recorded for it then")
    parser.add_argument("--odaq-verifier-bin", default="",
                        help="path to pinned verify2fmodel replay_odaq binary (defaults to ODAQ_VERIFIER_BIN)")
    args = parser.parse_args()
    try:
        raise SystemExit(inspect_run(
            args.ref,
            args.run,
            args.mode,
            acquire_only=args.acquire_only,
            odaq_receipt_ref=args.odaq_receipt_ref,
            prior_fresh_odaq_version=args.prior_fresh_odaq_version,
            odaq_verifier_bin=args.odaq_verifier_bin,
        ))
    except (OSError, subprocess.CalledProcessError) as exc:
        print("BLOCKED", exc)
        raise SystemExit(2)
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print("FAIL", exc)
        raise SystemExit(1)

"""Check the release handoff before promotion and fetch the exact served distributions."""
import argparse
import base64
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

REPO = "turian/torch2fmodel"
VERIFIER_REPO = "turian/verify2fmodel"
PROJECT = "torch2fmodel"
WORKFLOW = ".github/workflows/release-qualification.yml"
ODAQ_JOB = "ODAQ full-reference replay / ODAQ original-driver comparison"
ODAQ_CALLER_JOB = "ODAQ full-reference replay"
PINNED_VERIFIER_SHA = "e1bc1f938d107897760f4f14222044ca47377552"
PINNED_OBSERVER_SHA = "904aae7d8a3f5460416ad3545c662005d7a37809"
ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def api(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{endpoint}"]))


def filenames(version):
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:rc[1-9][0-9]*)?", version), "Unexpected release version")
    base = f"{PROJECT}-{version}"
    return (f"{base}.tar.gz", f"{base}-py3-none-any.whl")


def parse_release_version(version):
    require(isinstance(version, str)
            and bool(re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version)),
            f"Expected strict X.Y.Z release version, got {version!r}")
    return tuple(int(part) for part in version.split("."))


def parse_odaq_pins(receipt_pin, prior_pin):
    """Split COMMIT:SHA256 and the optional earlier VERSION:SHA256.

    Each digest is that of odaq.json as the dispatcher saved it from the devbox run. It must not be
    copied from the verify2fmodel commit, whose record and sidecar can be edited together.
    """
    ref, _, receipt_sha256 = receipt_pin.partition(":")
    require(re.fullmatch("[0-9a-f]{40}", ref) and re.fullmatch("[0-9a-f]{64}", receipt_sha256),
            "Expected the ODAQ receipt as COMMIT:SHA256 (40 and 64 hex characters)")
    prior_version, _, prior_sha256 = prior_pin.partition(":")
    if prior_pin:
        parse_release_version(prior_version)
        require(re.fullmatch("[0-9a-f]{64}", prior_sha256), "Expected the prior fresh ODAQ receipt as VERSION:SHA256")
    return ref, receipt_sha256, prior_version, prior_sha256


def require_on_verifier_main(ref):
    """Accept only a commit already merged into the verifier's main branch."""
    require(re.fullmatch("[0-9a-f]{40}", ref), "Expected a 40-character verify2fmodel commit SHA")
    try:
        raw = subprocess.check_output(["gh", "api", f"repos/{VERIFIER_REPO}/compare/heads/main...{ref}"])
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Could not compare {VERIFIER_REPO} commit {ref} with main") from error
    # GitHub reports a commit contained in main as "behind", or "identical" at its tip.
    status = json.loads(raw).get("status")
    require(status in ("behind", "identical"),
            f"{VERIFIER_REPO} commit {ref} is not on main (compare status {status!r})")


def fetch_verifier_file(ref, rel_path):
    require(re.fullmatch("[0-9a-f]{40}", ref), "Expected a 40-character verify2fmodel commit SHA")
    try:
        raw = subprocess.check_output(["gh", "api", f"repos/{VERIFIER_REPO}/contents/{rel_path}?ref={ref}"])
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Missing {VERIFIER_REPO} file {rel_path} at {ref}") from error
    payload = json.loads(raw)
    require(isinstance(payload, dict) and payload.get("type") == "file"
            and payload.get("encoding") == "base64" and isinstance(payload.get("content"), str),
            f"Unexpected {VERIFIER_REPO} content for {rel_path} at {ref}")
    return base64.b64decode(payload["content"])


def check_receipt_sidecar(receipt_bytes, sha256_bytes, filename="odaq.json"):
    require(bool(receipt_bytes) and bool(sha256_bytes), "Missing ODAQ receipt or SHA-256 sidecar")
    actual = digest(receipt_bytes)
    try:
        text = sha256_bytes.decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError("Invalid ODAQ receipt SHA-256 sidecar encoding") from error
    lines = text.splitlines()
    require(len(lines) == 1 and text.endswith("\n"), "Invalid ODAQ receipt SHA-256 sidecar format")
    expected, sep, recorded_name = lines[0].partition("  ")
    require(sep == "  " and expected == actual and recorded_name == filename,
            "ODAQ receipt SHA-256 sidecar mismatch")
    return actual


def run_odaq_verifier(receipt_bytes, sha256_bytes, verifier_cmd, *options):
    require(bool(verifier_cmd), "Missing pinned verify2fmodel replay_odaq verifier command")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        receipt_path = tmp_dir / "odaq.json"
        sha256_path = tmp_dir / "odaq.sha256"
        receipt_path.write_bytes(receipt_bytes)
        sha256_path.write_bytes(sha256_bytes)
        cmd = [*verifier_cmd, "--verify-receipt", str(receipt_path), "--receipt-sha256", str(sha256_path),
               *options]
        # The offline receipt check reads only its two files, so pass nothing beyond PATH.
        result = subprocess.run(cmd, capture_output=True, text=True, env={"PATH": os.environ.get("PATH", os.defpath)})
        detail = (result.stderr or result.stdout or "").strip()
        require(result.returncode == 0,
                f"Pinned replay_odaq --verify-receipt failed (exit {result.returncode}): {detail}")


def verify_odaq_receipt(receipt_bytes, sha256_bytes, *, version, source_sha, wheel_sha256, sdist_sha256,
                        mode, verifier_cmd, expected_sha256, prior_fresh_receipt=None, prior_fresh_version=None,
                        prior_fresh_sha256=None,
                        expected_verifier_sha=PINNED_VERIFIER_SHA, expected_observer_sha=PINNED_OBSERVER_SHA):
    require(mode == "public", "Off-GitHub ODAQ receipt verification applies only to public mode")
    sdist_name, wheel_name = filenames(version)
    receipt_digest = check_receipt_sidecar(receipt_bytes, sha256_bytes)
    require(receipt_digest == expected_sha256,
            f"ODAQ receipt SHA-256 {receipt_digest} differs from the supplied {expected_sha256}")
    try:
        receipt = json.loads(receipt_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid ODAQ receipt JSON") from error
    require(isinstance(receipt, dict), "ODAQ receipt must be a JSON object")
    require(receipt.get("schema_version") == 2,
            f"Expected ODAQ receipt schema_version 2, got {receipt.get('schema_version')!r}")
    require(receipt.get("verdict") == "PASS",
            f"Expected ODAQ receipt verdict PASS, got {receipt.get('verdict')!r}")
    require(receipt.get("verifier_sha") == expected_verifier_sha,
            f"ODAQ receipt verifier_sha mismatch: expected {expected_verifier_sha}")
    require(receipt.get("observer_sha") == expected_observer_sha,
            f"ODAQ receipt observer_sha mismatch: expected {expected_observer_sha}")
    require(receipt.get("source_sha") == source_sha,
            f"ODAQ receipt source_sha mismatch: expected {source_sha}")

    candidate = receipt.get("candidate")
    require(isinstance(candidate, dict), "Missing ODAQ receipt candidate metadata")
    require(candidate.get("repository") == REPO and candidate.get("distribution") == PROJECT,
            "ODAQ receipt candidate repository or distribution mismatch")
    require(candidate.get("mode") == "public",
            f"Expected public ODAQ receipt candidate mode, got {candidate.get('mode')!r}")
    require(candidate.get("version") == version,
            f"ODAQ receipt candidate version mismatch: expected {version}")
    require(candidate.get("source_sha") == source_sha,
            f"ODAQ receipt candidate source_sha mismatch: expected {source_sha}")
    require(candidate.get("verifier_sha") == expected_verifier_sha,
            f"ODAQ receipt candidate verifier_sha mismatch: expected {expected_verifier_sha}")
    require(candidate.get("wheel_filename") == wheel_name and candidate.get("sdist_filename") == sdist_name,
            "ODAQ receipt candidate filenames mismatch")
    require(candidate.get("wheel_sha256") == wheel_sha256,
            f"ODAQ receipt wheel_sha256 mismatch: expected {wheel_sha256}")
    require(candidate.get("sdist_sha256") == sdist_sha256,
            f"ODAQ receipt sdist_sha256 mismatch: expected {sdist_sha256}")

    mcgill = receipt.get("mcgill")
    require(isinstance(mcgill, dict), "Missing ODAQ receipt mcgill provenance")
    provenance = mcgill.get("provenance")
    require(provenance in ("fresh", "reused"),
            f"Unexpected ODAQ receipt mcgill provenance: {provenance!r}")

    run_odaq_verifier(receipt_bytes, sha256_bytes, verifier_cmd)

    if provenance == "fresh":
        require(prior_fresh_version is None and prior_fresh_receipt is None,
                "Unexpected prior fresh ODAQ receipt for a fresh ODAQ receipt")
    else:
        answers_sha256 = mcgill.get("answers_sha256")
        require(isinstance(answers_sha256, str) and bool(re.fullmatch("[0-9a-f]{64}", answers_sha256)),
                "Reused ODAQ receipt must pin a 64-hex answers_sha256")
        require(prior_fresh_receipt is not None and prior_fresh_version is not None,
                "Reused ODAQ receipt requires an earlier fresh ODAQ receipt with matching answers_sha256")
        require(parse_release_version(prior_fresh_version) < parse_release_version(version),
                f"Prior fresh ODAQ version {prior_fresh_version} must precede {version}")
        prior_bytes, prior_sha_bytes = prior_fresh_receipt
        prior_digest = check_receipt_sidecar(prior_bytes, prior_sha_bytes)
        require(prior_digest == prior_fresh_sha256,
                f"Prior fresh ODAQ receipt SHA-256 {prior_digest} differs from the supplied {prior_fresh_sha256}")
        try:
            prior = json.loads(prior_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid prior fresh ODAQ receipt JSON") from error
        require(isinstance(prior, dict), "Prior fresh ODAQ receipt must be a JSON object")
        require(prior.get("schema_version") == 2 and prior.get("verdict") == "PASS",
                "Prior fresh ODAQ receipt must be a passing schema_version 2 receipt")
        prior_candidate = prior.get("candidate")
        require(isinstance(prior_candidate, dict) and prior_candidate.get("mode") == "public"
                and prior_candidate.get("version") == prior_fresh_version
                and prior_candidate.get("repository") == REPO
                and prior_candidate.get("distribution") == PROJECT,
                "Prior fresh ODAQ receipt candidate identity mismatch")
        prior_mcgill = prior.get("mcgill")
        require(isinstance(prior_mcgill, dict) and prior_mcgill.get("provenance") == "fresh",
                "Prior ODAQ receipt must have mcgill.provenance == 'fresh'")
        require(prior_mcgill.get("answers_sha256") == answers_sha256,
                "Prior fresh ODAQ receipt answers_sha256 does not match reused receipt")
        files, prior_files = mcgill.get("files_sha256"), prior_mcgill.get("files_sha256")
        require(isinstance(files, dict) and isinstance(prior_files, dict), "Missing ODAQ receipt files_sha256")
        changed = sorted(name for name in files.keys() | prior_files.keys()
                         if files.get(name) != prior_files.get(name))
        require(not changed, f"McGill files changed since the prior fresh ODAQ receipt: {', '.join(changed)}")
        # The commits that held those files may differ, so the verifier checks the files instead.
        run_odaq_verifier(prior_bytes, prior_sha_bytes, verifier_cmd, "--saved-answers")

    return receipt_digest, receipt


def verify_off_github_odaq(odaq_receipt_ref, *, version, source_sha, wheel_sha256, sdist_sha256, mode,
                           verifier_cmd, expected_sha256, prior_fresh_version="", prior_fresh_sha256=""):
    require(mode == "public", "Off-GitHub ODAQ receipt is only valid for public mode")
    parse_release_version(version)
    require_on_verifier_main(odaq_receipt_ref)
    base = f"results/{PROJECT}/{version}"
    receipt_bytes = fetch_verifier_file(odaq_receipt_ref, f"{base}/odaq.json")
    sha256_bytes = fetch_verifier_file(odaq_receipt_ref, f"{base}/odaq.sha256")
    prior_receipt = None
    prior_ver = prior_fresh_version or None
    if prior_ver is not None:
        parse_release_version(prior_ver)
        # This fresh run saved the reused answers. It may have followed the release of its version,
        # whose own record cannot change, so verify2fmodel keeps it in a folder of its own.
        prior_base = "results/mcgill-answers"
        prior_receipt = (
            fetch_verifier_file(odaq_receipt_ref, f"{prior_base}/odaq.json"),
            fetch_verifier_file(odaq_receipt_ref, f"{prior_base}/odaq.sha256"),
        )
    return verify_odaq_receipt(
        receipt_bytes,
        sha256_bytes,
        version=version,
        source_sha=source_sha,
        wheel_sha256=wheel_sha256,
        sdist_sha256=sdist_sha256,
        mode=mode,
        verifier_cmd=verifier_cmd,
        expected_sha256=expected_sha256,
        prior_fresh_receipt=prior_receipt,
        prior_fresh_version=prior_ver,
        prior_fresh_sha256=prior_fresh_sha256,
    )


def check_run(run, artifact, jobs, *, sha, run_id, artifact_id, archive_hash, version, mode,
              has_odaq_receipt=False):
    require(mode in ("private", "public"), "Invalid qualification mode")
    check_candidate(run, artifact, jobs, sha=sha, run_id=run_id, artifact_id=artifact_id,
                    archive_hash=archive_hash, version=version)
    if mode == "public" and not has_odaq_receipt:
        require(any(job["name"] == ODAQ_JOB for job in jobs), f"Missing {ODAQ_JOB} on this attempt")


def check_candidate(run, artifact, jobs, *, sha, run_id, artifact_id, archive_hash, version):
    """Check acquisition provenance, including any hosted jobs that actually ran."""
    require(type(run["run_attempt"]) is int and run["run_attempt"] > 0, "Invalid qualification attempt")
    require(run["id"] == run_id and run["repository"]["full_name"] == REPO
            and run["head_repository"]["full_name"] == REPO and run["head_sha"] == sha
            and run["head_branch"] in {"main", f"v{version}"}
            and run["path"] == WORKFLOW and run["event"] in {"workflow_dispatch", "push"}
            and run["status"] == "completed" and run["conclusion"] == "success",
            "Expected a successful qualification of this revision on main or its release tag")
    require(artifact["id"] == artifact_id and artifact["name"] == "qualified-dist" and not artifact["expired"]
            and artifact["digest"] == "sha256:" + archive_hash and artifact["workflow_run"]["id"] == run_id
            and artifact["workflow_run"]["head_sha"] == sha, "Wrong or expired qualification artifact")
    required_jobs = ["Independent verifier / Replay installed archives", "Qualify distributions"]
    for name in required_jobs:
        matches = [job for job in jobs if job["name"] == name]
        require(len(matches) == 1 and matches[0]["conclusion"] == "success" and matches[0]["status"] == "completed"
                and matches[0]["run_attempt"] == run["run_attempt"], f"Missing or unsuccessful {name} on this attempt")
    # If a hosted ODAQ job is present on the run, always require it to have succeeded on this attempt.
    odaq_matches = [job for job in jobs if job["name"] == ODAQ_JOB]
    if odaq_matches:
        require(len(odaq_matches) == 1 and odaq_matches[0]["conclusion"] == "success"
                and odaq_matches[0]["status"] == "completed"
                and odaq_matches[0]["run_attempt"] == run["run_attempt"],
                f"Unsuccessful {ODAQ_JOB} on this attempt")
    odaq_caller = [job for job in jobs if job["name"] == ODAQ_CALLER_JOB]
    if odaq_caller:
        require(len(odaq_caller) == 1 and odaq_caller[0]["status"] == "completed"
                and odaq_caller[0]["conclusion"] in {"skipped", "success"}
                and odaq_caller[0]["run_attempt"] == run["run_attempt"],
                f"Unexpected {ODAQ_CALLER_JOB} state on this attempt")



def unpack(data, archive_hash, destination, *, sha, run_id, attempt, version, mode):
    require(digest(data.read_bytes()) == archive_hash, "Qualified bundle SHA-256 mismatch")
    names = filenames(version)
    with zipfile.ZipFile(data) as bundle:
        require(sorted(bundle.namelist()) == sorted([*names, "qualification.json", "evidence.json", "checksums.sha256"]),
                "Qualified artifact must contain exactly two distributions, checksums, qualification and evidence")
        manifest = json.loads(bundle.read("qualification.json"))
        expected = dict(schema_version=1, repository=REPO, source_sha=sha, run_id=run_id, run_attempt=attempt,
                        distribution=PROJECT, version=version, mode=mode)
        require(all(manifest.get(k) == v for k, v in expected.items()), "Qualification disagrees with requested release")
        verifier = manifest["verifier"]
        require(verifier["repository"] == "turian/verify2fmodel" and verifier["job"] == "Independent verifier"
                and verifier["workflow"] == ".github/workflows/verify-candidate.yml"
                and verifier["revision"] == PINNED_VERIFIER_SHA, "Expected pinned independent verifier")
        artifacts = manifest["artifacts"]
        require(set(artifacts) == set(names), "Wrong qualified distribution names")
        hashes = {}
        for name in names:
            content = bundle.read(name)
            hashes[name] = digest(content)
            require(artifacts[name] == {"size": len(content), "sha256": hashes[name]}, f"Corrupt {name}")
            (destination / name).write_bytes(content)
        evidence_bytes = bundle.read("evidence.json")
        require(manifest["evidence_sha256"] == digest(evidence_bytes), "Evidence hash mismatch")
        evidence = json.loads(evidence_bytes)
        require(evidence["schema"] == 1 and evidence["commit"] == sha and evidence["version"] == version
                and evidence["artifacts"] == hashes and evidence["reference_cpu"]["status"] == "passed",
                "Missing passing CPU evidence for the exact revision and files")
        checksums = "".join(f"{hashes[name]}  {name}\n" for name in names)
        require(bundle.read("checksums.sha256") == checksums.encode("ascii"), "Distribution checksums mismatch")
    return hashes


def tag_commit(version):
    obj = api(f"git/ref/tags/v{version}")["object"]
    if obj["type"] == "tag":
        obj = api(f"git/tags/{obj['sha']}")["object"]
    require(obj["type"] == "commit", "Expected a release tag pointing to a commit")
    return obj["sha"]


def pypi_files(version):
    """Return the file list, reserving None for an HTTP 404."""
    try:
        with urlopen(f"https://pypi.org/pypi/{PROJECT}/{version}/json", timeout=30) as response:
            info = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    require(info["info"]["name"] == PROJECT and info["info"]["version"] == version, "Unexpected PyPI release identity")
    require(isinstance(info["urls"], list), "Unexpected PyPI file list")
    return info["urls"]


def validate_index(files, hashes):
    names = [entry["filename"] for entry in files]
    require(sorted(names) == sorted(hashes), f"PyPI serves {names}, expected {list(hashes)}")
    for entry in files:
        name = entry["filename"]
        url = urlparse(entry["url"])
        require(not entry["yanked"] and entry["digests"]["sha256"] == hashes[name]
                and url.scheme == "https" and url.netloc == "files.pythonhosted.org"
                and url.path.rsplit("/", 1)[-1] == name, f"Unexpected PyPI file or digest: {name}")


# Allow Fastly negative-cache 404s from the pre-upload probe to expire (>180s window).
SERVED_POLL_DELAYS = (5, 5, 5, 5, 10, 10, 10, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15)


def fetch_file(url):
    """Download one served file, and try twice more after a network or server error."""
    for delay in (5, 10, None):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (OSError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code < 500 or delay is None:
                raise
            print("Retrying a download after an error:", error, flush=True)
            time.sleep(delay)


def fetch_served(version, hashes, destination):
    # Allow the immutable release list to propagate past Fastly's negative-cache 404 TTL.
    # Retry server errors and timeouts too, and report the last one if they outlast the window.
    for attempt in range(len(SERVED_POLL_DELAYS) + 1):
        try:
            files = pypi_files(version) or []
        except (OSError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code < 500 or attempt == len(SERVED_POLL_DELAYS):
                raise
            print("Retrying after a PyPI error:", error, flush=True)
            files = []
        print("Visible PyPI files:", [e["filename"] for e in files], flush=True)
        if len(files) >= len(hashes) or attempt == len(SERVED_POLL_DELAYS):
            break
        time.sleep(SERVED_POLL_DELAYS[attempt])
    validate_index(files, hashes)
    destination.mkdir()
    for entry in files:
        name = entry["filename"]
        content = fetch_file(entry["url"])
        # We check the hash once, outside the retries, so that wrong bytes fail at once.
        require(digest(content) == hashes[name], f"Served bytes differ for {name}")
        (destination / name).write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "served"))
    args = parser.parse_args()
    env = os.environ
    version = env["VERSION"]
    source, wheel = filenames(version)
    dest = ROOT / "dist"
    if args.action == "served":
        fetch_served(version, {source: env["SOURCE_HASH"], wheel: env["WHEEL_HASH"]}, dest)
        return
    run_id, artifact_id = int(env["QUALIFICATION_RUN"]), int(env["ARTIFACT_ID"])
    sha, archive_hash, mode = env["GITHUB_SHA"], env["ARCHIVE_SHA256"], env["MODE"]
    odaq_receipt_ref = env.get("ODAQ_RECEIPT_REF", "").strip()
    prior_fresh_version = env.get("PRIOR_FRESH_ODAQ_VERSION", "").strip()
    odaq_verifier_bin = env.get("ODAQ_VERIFIER_BIN", "").strip()
    require(re.fullmatch("[a-f0-9]{64}", archive_hash) and mode in ("private", "public"), "Invalid dispatch inputs")
    if prior_fresh_version:
        require(bool(odaq_receipt_ref), "PRIOR_FRESH_ODAQ_VERSION requires ODAQ_RECEIPT_REF")
    if odaq_receipt_ref:
        require(mode == "public", "ODAQ_RECEIPT_REF is only valid for public mode")
        odaq_receipt_ref, odaq_sha256, prior_fresh_version, prior_sha256 = parse_odaq_pins(
            odaq_receipt_ref, prior_fresh_version)
    require(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"] == version,
            "Version does not match checked out source")
    require(env["GITHUB_REPOSITORY"] == REPO and api("git/ref/heads/main")["object"]["sha"] == sha,
            "Dispatch requires the current reviewed main revision")
    if mode == "public":
        require(env["GITHUB_REF"] == f"refs/tags/v{version}" and tag_commit(version) == sha,
                "Select the exact release tag at dispatch")
        environment = api("environments/pypi")
        require(any(rule["type"] == "required_reviewers" and rule["reviewers"]
                    and all(r["type"] == "User" and r["reviewer"]["login"] == "turian" for r in rule["reviewers"])
                    for rule in environment["protection_rules"]), "Expected the pypi release reviewer")
        policies = api("environments/pypi/deployment-branch-policies")
        require(environment["deployment_branch_policy"]["custom_branch_policies"]
                and policies["total_count"] == 1
                and [(p["type"], p["name"]) for p in policies["branch_policies"]] == [("tag", f"v{version}")],
                "Expected the pypi environment restricted to this release tag")
        files = pypi_files(version)
        if files is not None:
            raise ValueError(f"Release already exists: {[entry['filename'] for entry in files]}")
    run = api(f"actions/runs/{run_id}")
    jobs = api(f"actions/runs/{run_id}/attempts/{run['run_attempt']}/jobs?per_page=100")
    require(jobs["total_count"] == len(jobs["jobs"]), "Incomplete job list")
    check_run(run, api(f"actions/artifacts/{artifact_id}"), jobs["jobs"], sha=sha, run_id=run_id,
              artifact_id=artifact_id, archive_hash=archive_hash, version=version, mode=mode,
              has_odaq_receipt=bool(odaq_receipt_ref))
    archive = Path(env["RUNNER_TEMP"]) / "qualified.zip"
    with archive.open("xb") as output:
        subprocess.run(["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip"], stdout=output, check=True)
    dest.mkdir()
    hashes = unpack(archive, archive_hash, dest, sha=sha, run_id=run_id, attempt=run["run_attempt"],
                    version=version, mode=mode)
    odaq_receipt_digest = None
    if odaq_receipt_ref:
        require(bool(odaq_verifier_bin), "ODAQ_VERIFIER_BIN is required to verify an off-GitHub ODAQ receipt")
        odaq_receipt_digest, _ = verify_off_github_odaq(
            odaq_receipt_ref,
            version=version,
            source_sha=sha,
            wheel_sha256=hashes[wheel],
            sdist_sha256=hashes[source],
            mode=mode,
            verifier_cmd=[odaq_verifier_bin],
            expected_sha256=odaq_sha256,
            prior_fresh_version=prior_fresh_version,
            prior_fresh_sha256=prior_sha256,
        )
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/check_dist.py"), "--mode", mode,
                    "--dist-dir", str(dest)], check=True)
    with open(env["GITHUB_OUTPUT"], "a") as out:
        print(f"source_hash={hashes[source]}\nwheel_hash={hashes[wheel]}", file=out)
    print(f"Qualified {REPO} {sha} for {mode}: {hashes}")
    with open(env["GITHUB_STEP_SUMMARY"], "a") as out:
        print(f"Qualified `{PROJECT}=={version}` at `{sha}` from run {run_id}, attempt {run['run_attempt']}.", file=out)
        for name, value in hashes.items():
            print(f"- `{name}` SHA-256 `{value}`", file=out)
        if odaq_receipt_digest:
            print(f"- Off-GitHub ODAQ receipt `{VERIFIER_REPO}@{odaq_receipt_ref}` SHA-256 `{odaq_receipt_digest}`",
                  file=out)


if __name__ == "__main__":
    main()

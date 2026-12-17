"""Check the release handoff before promotion and fetch the exact served distributions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

REPO = "turian/torch2fmodel"
PROJECT = "torch2fmodel"
WORKFLOW = ".github/workflows/release-qualification.yml"
ODAQ_JOB = "ODAQ full-reference replay / ODAQ original-driver comparison"
ODAQ_CALLER_JOB = "ODAQ full-reference replay"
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


def check_run(run, artifact, jobs, *, sha, run_id, artifact_id, archive_hash, version, mode):
    require(mode in ("private", "public"), "Invalid qualification mode")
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
    # Public ODAQ runs off GitHub Actions on a fast worker unless include_odaq=true was requested;
    # if a hosted ODAQ job is present on the run, require it to have succeeded on this attempt.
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
                and re.fullmatch("[0-9a-f]{40}", verifier["revision"]), "Expected pinned independent verifier")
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


def fetch_served(version, hashes, destination):
    # Briefly allow the immutable release list to propagate after the registry accepts the upload.
    for poll in range(6):
        files = pypi_files(version) or []
        print("Visible PyPI files:", [e["filename"] for e in files], flush=True)
        if len(files) >= len(hashes) or poll == 5:
            break
        time.sleep(5)
    validate_index(files, hashes)
    destination.mkdir()
    for entry in files:
        name = entry["filename"]
        with urlopen(entry["url"], timeout=30) as response:
            content = response.read()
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
    require(re.fullmatch("[a-f0-9]{64}", archive_hash) and mode in ("private", "public"), "Invalid dispatch inputs")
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
              artifact_id=artifact_id, archive_hash=archive_hash, version=version, mode=mode)
    archive = Path(env["RUNNER_TEMP"]) / "qualified.zip"
    with archive.open("xb") as output:
        subprocess.run(["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip"], stdout=output, check=True)
    dest.mkdir()
    hashes = unpack(archive, archive_hash, dest, sha=sha, run_id=run_id, attempt=run["run_attempt"],
                    version=version, mode=mode)
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/check_dist.py"), "--mode", mode,
                    "--dist-dir", str(dest)], check=True)
    with open(env["GITHUB_OUTPUT"], "a") as out:
        print(f"source_hash={hashes[source]}\nwheel_hash={hashes[wheel]}", file=out)
    print(f"Qualified {REPO} {sha} for {mode}: {hashes}")
    with open(env["GITHUB_STEP_SUMMARY"], "a") as out:
        print(f"Qualified `{PROJECT}=={version}` at `{sha}` from run {run_id}, attempt {run['run_attempt']}.", file=out)
        for name, value in hashes.items():
            print(f"- `{name}` SHA-256 `{value}`", file=out)


if __name__ == "__main__":
    main()

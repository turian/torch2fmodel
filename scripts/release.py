"""Read a main-branch qualification and print a resumable receipt. Never dispatch or publish."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import zipfile

from publish_candidate import REPO, ROOT, WORKFLOW, api, check_run, require, unpack


def inspect_run(sha, run_id, mode):
    require(re.fullmatch("[0-9a-f]{40}", sha) and run_id > 0, "Use a full commit and positive run ID")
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
    check_run(run, artifact, jobs["jobs"], sha=sha, run_id=run_id, artifact_id=artifact_id,
              archive_hash=digest, version=version, mode=mode)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "qualified.zip"
        with archive.open("xb") as output:
            subprocess.run(["gh", "api", f"repos/{REPO}/actions/artifacts/{artifact_id}/zip"],
                           stdout=output, check=True)
        hashes = unpack(archive, digest, Path(tmp), sha=sha, run_id=run_id, attempt=attempt,
                        version=version, mode=mode)
    print(json.dumps(dict(mode=mode, version=version, commit=sha, qualification_run=run_id,
                          attempt=attempt, artifact_id=artifact_id, artifact_sha256=digest,
                          expires=artifact["expires_at"], files=hashes), sort_keys=True))
    print(f"PASS {mode} archive handoff")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="reviewed 40-character commit")
    parser.add_argument("--run", required=True, type=int, help="release-qualification.yml run ID")
    parser.add_argument("--mode", required=True, choices=("private", "public"))
    args = parser.parse_args()
    try:
        raise SystemExit(inspect_run(args.ref, args.run, args.mode))
    except (OSError, subprocess.CalledProcessError) as exc:
        print("BLOCKED", exc)
        raise SystemExit(2)
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print("FAIL", exc)
        raise SystemExit(1)

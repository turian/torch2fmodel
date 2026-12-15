"""Bind the two tested archives and CPU evidence to this qualification job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tomllib


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def qualify(dist, evidence_file, manifest_hash, mode, verifier):
    repository, workflow = "turian/verify2fmodel", ".github/workflows/verify-candidate.yml"
    ref, _, revision = verifier.partition("@")
    if ref != f"{repository}/{workflow}" or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected an exact revision of the independent verifier")
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    name, version = project["name"], project["version"]
    archives = (f"{name}-{version}.tar.gz", f"{name}-{version}-py3-none-any.whl")
    if {p.name for p in dist.iterdir()} != {*archives, "checksums.sha256"}:
        raise ValueError("Handoff requires the original sdist, wheel and checksums")
    manifest = dist / "checksums.sha256"
    if sha256(manifest) != manifest_hash:
        raise ValueError("Archive manifest differs from the original build output")
    digests = {filename: sha256(dist / filename) for filename in archives}
    if manifest.read_bytes() != "".join(f"{h}  {p}\n" for p, h in digests.items()).encode("ascii"):
        raise ValueError("An archive differs from the tested bytes")

    source = os.environ["GITHUB_SHA"]
    evidence = json.loads(evidence_file.read_bytes())
    if (evidence["commit"] != source or evidence["version"] != version
            or evidence["artifacts"] != digests or evidence["build_manifest_sha256"] != manifest_hash):
        raise ValueError("The CPU evidence belongs to another commit or distribution")
    if evidence["reference_cpu"]["status"] != "passed" or evidence["environment"]["private_rehearsal"] is not (mode == "private"):
        raise ValueError("The CPU qualification did not pass for this metadata profile")
    return {
        "schema_version": 1,
        "repository": os.environ["GITHUB_REPOSITORY"],
        "source_sha": source,
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "distribution": name,
        "version": version,
        "mode": mode,
        "artifacts": {p: {"size": (dist / p).stat().st_size, "sha256": h} for p, h in digests.items()},
        "evidence_sha256": sha256(evidence_file),
        "verifier": {"repository": repository, "revision": revision, "workflow": workflow, "job": "Independent verifier"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--mode", choices=("private", "public"), required=True)
    parser.add_argument("--verifier", required=True)
    args = parser.parse_args()
    record = qualify(args.dist, args.evidence, args.manifest_sha256, args.mode, args.verifier)
    shutil.copyfile(args.evidence, args.dist / "evidence.json")
    (args.dist / "qualification.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for filename, info in record["artifacts"].items():
            kind = "wheel" if filename.endswith(".whl") else "sdist"
            print(f"{kind}_sha256={info['sha256']}", file=out)
        print(f"verifier_sha={record['verifier']['revision']}", file=out)
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()

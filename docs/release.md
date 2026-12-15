# Qualify one release

We published [0.9.0](https://pypi.org/project/torch2fmodel/0.9.0/) and
[verified both downloads and the installed wheel](https://github.com/turian/torch2fmodel/issues/142).
The [release tracker](https://github.com/turian/torch2fmodel/issues/138)
records that completed run.

For each new version, open a release issue. Review the README, package
description, citation, changelog and examples before freezing the files.
Check the exact tag allowed by the GitHub `pypi` environment before starting
qualification. The initial policy allows only `v0.9.0`.
Save the reviewed commit, mode and qualification run URL on the new issue. Run each block separately. Stop on a failed command.

## Start once on reviewed main

```sh
set -eu
repo=turian/torch2fmodel
commit=$(git rev-parse HEAD)
test "$commit" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
test -z "$(git status --porcelain)"
uv --no-config run --no-project --python 3.12 --script scripts/citation.py --check
gh workflow view release-qualification.yml -R "$repo" --ref "$commit" --yaml
```

Check the [archive handoff](https://github.com/turian/torch2fmodel/pull/235) and [ODAQ input](https://github.com/turian/verify2fmodel/issues/54) exist at this commit. Choose **one** dispatch matching the reviewed metadata. Public qualification requires permitted noncommercial research and the full ODAQ comparison.

```sh
gh workflow run release-qualification.yml -R "$repo" --ref main -f mode=private
```

```sh
gh workflow run release-qualification.yml -R "$repo" --ref main -f mode=public -f include_odaq=true
```

## Resume by run ID

```sh
gh run view "${run:?qualification run ID}" -R turian/torch2fmodel
uv --no-config run --no-project --python 3.12 python scripts/release.py --ref "${commit:?reviewed SHA}" \
  --run "$run" --mode "${mode:?private or public}"
```

Copy the receipt to the [release record](https://github.com/turian/torch2fmodel/issues/141). We check the attempt, verifier, archive hashes and public ODAQ job. Exit 0 passes this handoff, 1 fails, 2 is blocked, 3 is pending. Retry the reader on pending. Requalify after expiry (one day), a changed commit or changed bytes.

For a private rehearsal only, check installation again with the same receipt.

```sh
gh workflow run publish.yml -R turian/torch2fmodel --ref main -f mode=private \
  -f version="${version:?from receipt}" -f qualification_run="$run" \
  -f artifact_id="${artifact_id:?from receipt}" -f artifact_sha256="${artifact_sha256:?ZIP digest}"
```

## Optional hardware checkpoint

An agent reserves [one approved worker](performance.md#comparable-release-measurements) per measurement, checks the allocation, runs the benchmark or [CUDA checks](../experiments/cuda/README.md), saves the profile, hashes and result, then confirms teardown even on failure. Without an allocation we record the measurement as unavailable.

```sh
gh run download "$run" -R turian/torch2fmodel -n qualified-dist -D "${dest:?new directory}"
uv run --no-project python experiments/cuda/modal_wheel.py --wheel "$dest"/*.whl \
  --sha256 "${wheel_sha256:?from receipt}" --commit "$commit"  # stage only
```

## Promote only after separate approval

For public promotion we require independent review, approval of both hashes, the protected environment, Trusted Publisher and the approved tag at the same commit. Use the **qualification** run ID and **ZIP** digest. [The publisher](../.github/workflows/publish.yml) verifies both PyPI downloads and tests the installed wheel. A partial upload stops here for reconciliation.

```sh
gh workflow run publish.yml -R turian/torch2fmodel --ref "v${version:?approved version}" \
  -f mode=public -f version="$version" -f qualification_run="$run" \
  -f artifact_id="${artifact_id:?from receipt}" -f artifact_sha256="${artifact_sha256:?ZIP digest}"
```

Resume with the returned publisher run ID. Require both successful upload and reinstall for public release.

```sh
gh run watch "${promotion_run:?publisher run ID}" -R turian/torch2fmodel --exit-status
gh run view "$promotion_run" -R turian/torch2fmodel --json jobs --jq '.jobs[] | [.name,.conclusion]'
```

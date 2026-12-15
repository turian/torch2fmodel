# Release torch2fmodel and verify2fmodel together

We use one version for both tags and keep the original verifier revision and
distribution digests in the [paired record](https://github.com/turian/verify2fmodel/issues/106#issuecomment-7746161510).
We require separate authorization for publication.

## Complete the existing 0.9.0 pair

The [0.9.0 files](https://pypi.org/project/torch2fmodel/0.9.0/) and Torch tag
already exist. We can add GitHub notes without rebuilding, moving the tag
or uploading again. For [this release](https://github.com/turian/torch2fmodel/issues/268)
we stop after this section. First verify the existing target and
[qualified hashes](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0).

```sh
set -eu
repo=turian/torch2fmodel
tag=v0.9.0
commit=db8aaf3b7fcc9f891ed99d7ac1905360dbef516f
test "$commit" = "$(gh api "repos/$repo/commits/refs/tags/$tag" --jq .sha)"
gh run view 49541653586 -R "$repo" --attempt 1 --json headSha,conclusion,url
gh release list -R "$repo"
```

Once the [verifier procedure](https://github.com/turian/verify2fmodel/pull/119)
lands, complete its checks and release. Review the [changelog](../CHANGELOG.md)
and link the matching verifier release, original evidence, limitations and PyPI
files in the Torch notes. Only if the Torch GitHub Release is missing and its
publication is approved, use the existing tag.

```sh
test "${verify_release:?approved Verify SHA}" = "$(gh api "repos/turian/verify2fmodel/commits/refs/tags/$tag" --jq .sha)"
gh release view "$tag" -R turian/verify2fmodel --json url,isDraft,body
test -s "${notes:?approved Torch notes}"
gh release create "$tag" -R "$repo" --verify-tag --title "$tag" --notes-file "$notes"
gh release view "$tag" -R "$repo" --json url,tagName,isDraft,publishedAt,body
```

## Prepare the next pair

We use 0.9.1 as an example. Choose the next approved version on the release
issue. Keep main at the reviewed commit through the PyPI reinstall.

- The agent schedules hosted CPU and verifier checks, decides which claims
  need dedicated CPU or GPU runs and books approved capacity before the
  one-day artifact window. We stop on any failed or missing gate.
- Match Torch metadata and lock, Verify Cargo, lock and root Lake versions, citations, dates and notes.
  Check examples, limitations and evidence links in README and the rendered
  package description built from `PACKAGE.md`.
- If [the observers](https://github.com/turian/torch2fmodel/pull/272) have landed, review their version guards. Review 0.9.0 constants in `scripts/release_evidence.py`, both CUDA wheel
  scripts and Verify's bundle and RECORD checks. Ensure the version mutation
  in `scripts/test_check_dist.py` still changes bytes. Keep historical fixtures.
- Check both reusable workflows pin the same Verify SHA that accepts the new version.
  Record the [observer SHA](https://github.com/turian/torch2fmodel/pull/272)
  separately when [Verify replay](https://github.com/turian/verify2fmodel/pull/118)
  uses it. Never infer a pin from a PR head.

## Qualify once on reviewed Torch main

Run blocks separately on a warm devbox with authenticated `gh` and `uv`.
Before public qualification verify main protection, owner-confirmed Trusted
Publishing for `publish.yml` and protected `pypi` with sole reviewer `turian`.
Require exactly one policy for the new tag. Update stale policy through review.

```sh
set -eu
repo=turian/torch2fmodel
version=0.9.1
tag=v$version
test "$(git rev-parse HEAD)" = "${commit:?reviewed Torch SHA}"
test -z "$(git status --porcelain)"
test "$commit" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
uv --no-config run --no-project --python 3.12 --script scripts/citation.py --check
gh workflow view release-qualification.yml -R "$repo" --ref "$commit" --yaml
gh workflow view publish.yml -R "$repo" --ref "$commit" --yaml
gh api "repos/$repo/environments/pypi/deployment-branch-policies" --jq '.branch_policies[] | [.type,.name]'
```

Choose by metadata. Public requires permitted noncommercial research and
[full ODAQ](https://github.com/turian/torch2fmodel/issues/264) on all 210 trials
with this wheel. Private requires `Private :: Do Not Upload`.

```sh
case "${mode:?public or private}" in
  public) odaq=true ;;
  private) odaq=false ;;
  *) exit 1 ;;
esac
gh workflow run release-qualification.yml -R "$repo" --ref main \
  -f mode="$mode" -f include_odaq="$odaq"
```

Save mode, SHA, UTC time and URL. For a missing ID after either workflow
dispatch, recover before retrying. The list identifies candidates by SHA and time. Check the run details
against the saved dispatch. Stop if the match is ambiguous.

```sh
gh run list -R "$repo" -w "${workflow:?workflow filename}" -e workflow_dispatch \
  --commit "$commit" --created "${window:?UTC start..end}" --json databaseId,attempt,headBranch,headSha,url
```

## Resume with the qualification ID

```sh
test "$(git rev-parse HEAD)" = "$commit"
gh run view "${run:?qualification ID}" -R "$repo"
uv --no-config run --no-project --python 3.12 python scripts/release.py \
  --ref "$commit" --run "$run" --mode "$mode"
```

Retry only the reader on pending (3). Stop on failure (1) or blocked (2).
On pass (0), record JSON, attempt URL, both source SHAs and independent
and applicable ODAQ receipt hashes on the release issue. Match `qualification.json` to both verifier pins. Requalify on expiry,
changed SHA or bytes. Review each new attempt.

```sh
dest=$(mktemp -d)
gh run download "$run" -R "$repo" -n qualified-dist -D "$dest"
cat "$dest/qualification.json"
(cd "$dest" && sha256sum --check checksums.sha256)
```

For [timing](performance.md#comparable-release-measurements) or [CUDA](../experiments/cuda/README.md)
use that wheel, one measurement per worker. Save profile, hashes, harness SHA,
result and teardown even on failure. Without hardware report unmeasured.
The following command only stages CUDA inputs.

```sh
uv run --no-project python experiments/cuda/modal_wheel.py --wheel "$dest"/*.whl \
  --sha256 "${wheel_sha256:?wheel digest}" --commit "$commit"
```

## Publish the paired GitHub Releases only after approval

Private rehearsals skip to preflight. For public releases run both
[Verify gates](https://github.com/turian/verify2fmodel/blob/main/docs/release.md)
at the final Verify SHA (`verify_release`). Test the archive and pinned public Lake dependency
with an independent consumer. Cross-link notes with commands, hashes, scope,
failures and the original qualification SHA even if Verify advanced.

After independent review and the operator's approval of both SHAs, notes and file
hashes, recheck gates. Push the Torch tag first so Verify can check the
matching tag before publication.
On interruption, resume only missing steps. Never replace a tag.

```sh
test "$mode" = public
test -s "${notes:?approved Torch notes}"
test "$commit" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
uv run --no-project --python 3.12 python -c 'import sys,tomllib; sys.exit(tomllib.load(open("pyproject.toml","rb"))["project"]["version"] != sys.argv[1])' "$version"
TZ=UTC git tag -a "$tag" "$commit" -m "$tag"
git push "https://github.com/$repo.git" "refs/tags/$tag"
test "$commit" = "$(gh api "repos/$repo/commits/refs/tags/$tag" --jq .sha)"
```

After [the verifier procedure](https://github.com/turian/verify2fmodel/pull/119) lands, follow it for the public consumer checks, annotated tag and
GitHub Release of source, Lake and cleared evidence. Keep Verify off PyPI
and crates.io. Check the matching revision before publishing the Torch notes.

```sh
test "${verify_release:?approved Verify SHA}" = "$(gh api "repos/turian/verify2fmodel/commits/refs/tags/$tag" --jq .sha)"
gh release create "$tag" -R "$repo" --verify-tag --title "$tag" --notes-file "$notes"
gh release view "$tag" -R "$repo" --json url,tagName,isDraft,publishedAt,body
gh release view "$tag" -R turian/verify2fmodel --json url,tagName,isDraft,publishedAt,body
```

## Promote Torch to PyPI separately

For public upload require the operator's separate approval for this commit and both hashes.
Recheck protection, publisher, tag, main, unused version and receipt. Use
the qualification ID and **ZIP** digest without rebuilding. Private runs
exercise preflight only.

```sh
ref=main
if [ "$mode" = public ]; then ref=$tag; fi
gh workflow run publish.yml -R "$repo" --ref "$ref" -f mode="$mode" \
  -f version="$version" -f qualification_run="$run" \
  -f artifact_id="${artifact_id:?receipt ID}" -f artifact_sha256="${artifact_sha256:?ZIP digest}"
```

Check preflight hashes before protected environment approval. Resume by publisher ID.

```sh
gh run watch "${promotion_run:?publisher ID}" -R "$repo" --exit-status
gh run view "$promotion_run" -R "$repo" --json url,attempt,headSha,jobs
```

For public success we require both publish and reinstall, both served hashes
and passing examples outside the checkout. Save the publisher URL, attempt
and downloaded digests. On partial or uncertain upload reconcile the served
files and job logs before any further action.

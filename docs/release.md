# Release torch2fmodel and verify2fmodel together

We match both tags at `vX.Y.Z`. The commits and hashes identify the tested
files. We publish Torch on PyPI and [Verify](https://github.com/turian/verify2fmodel/blob/main/docs/release.md)
on GitHub. [Preparation approval](https://github.com/turian/torch2fmodel/issues/277#issuecomment-7750775908)
leaves settings, tags, GitHub Releases and uploads separate.

Use a fresh Bash session per version in a clean Torch checkout on a warm
Linux devbox with Git, authenticated `gh`, `jq`, `unzip`, `sha256sum`, Python
3.12 and uv 0.13.10. Run blocks individually and stop on errors.

## Complete the existing 0.9.0 pair

For [0.9.0](https://github.com/turian/torch2fmodel/issues/268) we preserve
both tags and the [published files](https://pypi.org/project/torch2fmodel/0.9.0/#files).
The [original qualification](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/qualification.json)
used verifier `ad8246a`. The [verifier release](https://github.com/turian/verify2fmodel/releases/tag/v0.9.0)
came later. We check both targets and both successful first attempts.

```sh
set -euo pipefail
repo=turian/torch2fmodel
version=0.9.0
tag=v$version
commit=db8aaf3b7fcc9f891ed99d7ac1905360dbef516f
verify_release=78e072795641a4d87e7fdb0d93218912ee6674e9
test "$commit" = "$(gh api "repos/$repo/commits/refs/tags/$tag" --jq .sha)"
test "$verify_release" = "$(gh api "repos/turian/verify2fmodel/commits/refs/tags/$tag" --jq .sha)"
for id in 49541653586 49610755898; do
  test "$commit success" = "$(gh api "repos/$repo/actions/runs/$id/attempts/1" --jq '[.head_sha,.conclusion] | join(" ")')"
done
gh release view "$tag" -R turian/verify2fmodel --json url,isDraft,body
gh release list -R "$repo"
source_sha256=051fba38d0fe7a51f2e591411d7d7477cc75ae368a9059ebc7f1a915af916751
wheel_sha256=391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3
```

Run the [served-file check](#check-the-served-files) against those
[reviewed hashes](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/checksums.sha256).
Only if the Torch GitHub Release is missing and separately approved, use
[the notes step](#publish-the-torch-notes) on the existing tag. **Stop here.**
We cannot change the packaged description by editing the README.

## Review the next pair before freezing the archives

The agent coordinates [the patch](https://github.com/turian/torch2fmodel/issues/277)
and [its verifier](https://github.com/turian/verify2fmodel/issues/142), scheduling
hosted tests and approved CPU and GPU capacity before the one-day artifact window.

1. **Review the documentation on the combined tree** using the [paired review](https://github.com/turian/torch2fmodel/issues/274#issuecomment-7749923086).
   Check [README](../README.md), [PACKAGE.md](../PACKAGE.md), [changelog](../CHANGELOG.md)
   and draft notes for installation (Python ≥3.11, Torch ≥2.13, CUDA build first),
   a small call, metric device placement, aligned external resampling to 48 kHz
   and invalid `fs` on the function and metric. Cover both public APIs and
   stricter type rejection in the changelog.
   Test [normalized batches](https://github.com/turian/torch2fmodel/issues/265#issuecomment-7750804261)
   with a valid 100 and an empty-analysis 100, including silent and tiny references.
   Check eligibility before accumulation, count eligible rows, preserve leakage
   diagnostics and report no mean when none qualify.
2. **Scope the claims.** Use a stable verifier project URL and version-specific
   evidence link before building. Keep the future hash outside the wheel.
   Separate development from installed results, CPU from GPU and historical
   endpoint gradients from Torch 2.15 compatibility. Give the reference profile
   (Linux, Python 3.12.12, Torch 2.13.0+cpu, one thread) and disclose sustained
   gradient failures and detector differences. Render both built descriptions
   and test installed examples before acceptance. [Hosted wheel tests](../.github/workflows/waveform-score.yml)
   run the suite. `make test` covers a first-slice subset.
3. **Update the citations.** Review and remove the prior `date-released` and
   any top-level `doi` from [CITATION.cff](../CITATION.cff) before changing
   `pyproject.toml`. Run `make lock` then `make update-citation`. Set the
   reviewed date and only a DOI for this version, rerun `make update-citation`
   and check README BibTeX and [citation CI](../.github/workflows/first-slice.yml).
   Match Verify's Cargo manifest and lock, Lake version, citation and notes.
4. **Rehearse [archive controls](https://github.com/turian/torch2fmodel/issues/276).**
   Take expected names and versions from reviewed metadata. Check
   `scripts/release_evidence.py`, both CUDA wheel scripts, installed identity,
   observer guards and Verify's bundle and RECORD checks.
   In `scripts/test_check_dist.py` require changed bytes and the exact
   version error. Preserve installed 0.9.0 controls. Require a no-corpus
   replay that identifies the new archives. A default run on a historical
   wheel cannot qualify them. Then pin both reusable workflows to the same
   reviewed Verify SHA. Record each workflow's separate `observers` checkout SHA.
   Keep observers outside the wheel. Rehearse [publisher recovery](https://github.com/turian/torch2fmodel/issues/260)
   without uploading. Check rejection of a same-size byte change, stale or
   mismatched handoff, wrong attempt, ref, reviewer or policy, and an existing version.

## Choose the rehearsal or public path

Private mode requires `Private :: Do Not Upload` in the project and both
archives. A topic branch can rehearse qualification only. The reader requires
a manual run on `main` and publisher preflight requires the current `main`
SHA. Only private metadata on main permits that full rehearsal. With public
metadata (no `Private ::` classifier), use the no-corpus replay for preparation.
Changing a dispatch input cannot change the classifier or promote private bytes.

Before public qualification we check main protection and owner confirmation
of Trusted Publishing for `turian/torch2fmodel`, `publish.yml`, environment
`pypi`. For each public release, the environment's deployment branch policy
must allow only the exact release tag `vX.Y.Z` for this repository, after
separate review and authorization (for example, the 0.9.1
[governance rotation](https://github.com/nightbakeryai/governance/issues/495)
replaced `v0.9.0` with `v0.9.1`). Preserve sole reviewer
`turian`, protection, publisher and zero environment secrets. We make no
settings changes here. Record the readback before qualification and repeat
before promotion. Stop on drift, a wildcard, a branch or any extra policy.

Both `public` and `private` modes dispatch `release-qualification.yml` with
`include_odaq=false` (~19 minutes on GitHub Actions) to build the immutable
`qualified-dist` artifact and run the wheel matrix, reference/census checks,
and independent verifier synthetic replay. For `public` releases, mandatory
full 210-trial ODAQ qualification runs off GitHub Actions on a fast 24–32 vCPU
approved worker (Modal or devbox) rather than burning ~4.5 hours on a 4-vCPU
GitHub-hosted runner.

```sh
set -euo pipefail
repo=turian/torch2fmodel
version=${next_version:?approved patch version, e.g. 0.9.2}
tag=v$version
test "$(git rev-parse HEAD)" = "${commit:?reviewed Torch SHA}"
test -z "$(git status --porcelain)"
test "$commit" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
test "$version" = "$(uv --no-config run --no-project --python 3.12 python -c '
import tomllib
print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')"
uv --no-config run --no-project --python 3.12 --script scripts/citation.py --check
gh workflow view release-qualification.yml -R "$repo" --ref "$commit" --yaml
gh workflow view publish.yml -R "$repo" --ref "$commit" --yaml
odaq=false
case "${mode:?public or private}" in
  public)
    gh api "repos/$repo/environments/pypi" | jq -e '
      select(.deployment_branch_policy.custom_branch_policies) |
      [.protection_rules[] | select(.type=="required_reviewers") | .reviewers[] |
        [.type,.reviewer.login]] | select(. == [["User","turian"]])'
    gh api "repos/$repo/environments/pypi/deployment-branch-policies" |
      jq -e --arg tag "$tag" 'select(.total_count == 1) |
        [.branch_policies[] | [.type,.name]] | select(. == [["tag",$tag]])'
    ;;
  private) ;;
  *) exit 1 ;;
esac
```

## Qualify once on reviewed Torch main

Keep main at this commit through reinstall. We dispatch
`release-qualification.yml` on GitHub Actions with `include_odaq=false`
(~19 minutes) to produce the exact immutable `qualified-dist` artifact,
complete the 6-environment wheel matrix, reference/census checks, and
independent verifier synthetic replay. The workflow still accepts
`include_odaq=true` as an explicit opt-in; when a hosted ODAQ job is present
on the run, `scripts/publish_candidate.py` requires it to have succeeded on
that attempt and fails closed on any failure, cancellation, or skip.

Public qualification still requires permitted noncommercial research and
[all 210 ODAQ trials](https://github.com/turian/torch2fmodel/issues/264)
on this exact wheel in scalar and batch CPU modes. Rather than recomputing
all 194 Octave/McGill pairs sequentially on a 4-vCPU GitHub-hosted runner,
we run the mandatory full 210-trial ODAQ qualification **off GitHub Actions**
on a fast 24–32 vCPU approved worker (Modal or devbox) using verify2fmodel's
`replay_odaq` with `--workers 24` or `--workers 32`. Neither a prior aggregate
nor a [temporary cold and warm comparison](https://github.com/turian/verify2fmodel/pull/176)
can replace the full receipt.

For [offline reuse](https://github.com/turian/verify2fmodel/blob/main/adapters/odaq/README.md#reuse-private-mcgill-answers-offline)
we need explicit permission for the retained copy and an expiry.
[The current private research approval](https://github.com/turian/verify2fmodel/issues/94#issuecomment-7776394089)
covers one owner-only application data directory on the launching laptop.
Keep the stage, notices and `mcgill-answers.json` there. Approved research
workers may hold temporary copies only. Keep these files out of Git, CI
storage and public uploads. Check permissions and expiry before use.
Delete the retained copy by March 16, 2027 at 11:29 a.m. Eastern.

On an initial fresh run (or whenever retained answers are missing, expired,
or stale), we run `replay_odaq --workers 24` (or `--workers 32`) with
`--save-answers` to compute all 194 McGill original pairs in parallel and
privately cache SHA-256-pinned `mcgill-answers.json`. Pin the answer digest
independently before transferring or reusing it. On subsequent releases
within the retention window, we run `replay_odaq --workers 24` (or
`--workers 32`) with `--reuse-answers <SHA256>`, which recomputes four fresh
Octave/McGill controls and requires exact agreement before reusing the 190
pinned answers, while rerunning both torch2fmodel scalar and batch CPU paths
on all 210 trials. Qualification requires measured parity and a reviewed
receipt recorded as `results/torch2fmodel/X.Y.Z/odaq.json` in verify2fmodel
binding the answer digest and provenance to both new archive hashes before
tagging and PyPI upload. Report integrity failures separately.

For **each** dispatch,
check the input names against the workflow at the selected ref. Save the
workflow, ref, SHA, exact inputs and UTC start and end times with the run URL.

```sh
gh workflow run release-qualification.yml -R "$repo" --ref main \
  -f mode="$mode" -f include_odaq="$odaq"
```

### Recover either dispatch

On a [missing ID or HTTP error](https://github.com/turian/torch2fmodel/issues/246#issuecomment-7733624475)
allow for registration. Set `workflow` to `release-qualification.yml` or
`publish.yml` and `window` to the UTC interval around dispatch. Repeat only
the lookup while pending.

```sh
gh run list -R "$repo" -w "${workflow:?workflow filename}" -e workflow_dispatch \
  --commit "$commit" --created "${window:?UTC start..end}" \
  --json databaseId,attempt,createdAt,headBranch,headSha,url
```

Match the ref and attempt. Inspect the summary and job logs with
`gh run view "$id" -R "$repo" --attempt "$attempt" --log`. The run list
alone cannot prove the inputs. Reconcile mode and ODAQ
selection with the build and qualification summaries, or mode, version,
qualification ID, artifact ID and ZIP digest with publisher preflight.
Resume the unique confirmed run. Stop on ambiguity. Before a single identical
retry, establish absence in both repository and workflow histories and
recheck the ref, authorization and any PyPI activity.

## Resume with the qualification ID

```sh
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain)"
gh run view "${run:?qualification ID}" -R "$repo"
uv --no-config run --no-project --python 3.12 python scripts/release.py \
  --ref "$commit" --run "$run" --mode "$mode"
```

Retry only the reader on pending (3). Stop on failure (1) or blocked (2).
On pass (0), save the JSON line, attempt URL, UTC `expires`, both file hashes,
CPU evidence hash, independent and applicable ODAQ receipt hashes on the
release issue. Set `artifact_id` and `artifact_sha256` from that JSON.
Download by ID and verify the ZIP before extracting it.

```sh
dest=$(mktemp -d)
gh api "repos/$repo/actions/artifacts/${artifact_id:?receipt ID}/zip" > "$dest/qualified.zip"
(cd "$dest" && printf '%s  qualified.zip\n' "${artifact_sha256:?ZIP digest}" | sha256sum --check --strict)
unzip -q "$dest/qualified.zip" -d "$dest"
cat "$dest/qualification.json"
(cd "$dest" && sha256sum --check --strict checksums.sha256)
```

Match `qualification.json` to the receipt, Torch SHA, run, attempt, version
and mode. Record `verifier.revision`, check it against both workflow pins
and retain the observer SHA separately. Set `source_sha256`
and `wheel_sha256` from the reviewed sdist and wheel hashes. Review every
changed attempt. On expiry, changed commit or changed bytes, stop and
requalify before promotion. A local copy cannot renew the handoff.

Verify installs the wheel and checks the sdist digest. Test the sdist install
separately outside the checkout. For `public` releases, run the mandatory full
210-trial ODAQ qualification against the unpacked `$dest` archives on a fast
24–32 vCPU approved worker (Modal or devbox) using verify2fmodel's
`replay_odaq` with `--workers 24` or `--workers 32` (`--save-answers` on the
initial fresh run to cache SHA-256-pinned `mcgill-answers.json`, or
`--reuse-answers "$ANSWER_SHA256"` with 4 fresh Octave controls on subsequent
releases), and record the verified `results/torch2fmodel/$version/odaq.json`
receipt in verify2fmodel before tagging and PyPI upload. See
[verify2fmodel's ODAQ runbook](https://github.com/turian/verify2fmodel/blob/main/adapters/odaq/README.md#reuse-private-mcgill-answers-offline)
for staging and worker teardown requirements.

```sh
# On a 24–32 vCPU approved worker with pinned verify2fmodel ($VERIFY),
# torch2fmodel ($PRODUCT), unpacked qualified-dist ($CANDIDATE), and verified $STAGE:
# Initial fresh run (computes all 194 McGill pairs in parallel and writes mcgill-answers.json):
EXTEND=true "$VERIFY/target/debug/replay_odaq" "$PRODUCT" \
  --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 32 --save-answers
# Subsequent releases before expiry (4 fresh Octave controls + 190 pinned answers + all 210 Torch trials):
EXTEND=true "$VERIFY/target/debug/replay_odaq" "$PRODUCT" \
  --candidate-dir "$CANDIDATE" --stage "$STAGE" --workers 32 --reuse-answers "${ANSWER_SHA256:?pinned SHA-256}"
```

Record CPU and [CUDA](../experiments/cuda/README.md)
results on this wheel with full audio where permitted. The command only stages
inputs. For [comparable timing](performance.md#comparable-release-measurements)
use one measurement per dedicated worker. Save hardware, runtime, hashes,
harness SHA, outcomes and teardown. Mark missing measurements explicitly.

```sh
uv --no-config run --no-project --python 3.12 python experiments/cuda/modal_wheel.py \
  --wheel "$dest"/*.whl --sha256 "${wheel_sha256:?wheel digest}" --commit "$commit"
```

## Publish the paired GitHub Releases only after approval

Private main rehearsals skip to [publisher preflight](#promote-torch-to-pypi-separately).
For public releases check export clearance, independent review, the recorded
off-GitHub `results/torch2fmodel/X.Y.Z/odaq.json` receipt in verify2fmodel,
and both verify2fmodel proof receipts at the final `verify_release` SHA. Stop
on any failed or missing required gate. After approval of the targets, notes
and hashes, recheck the live qualification and push the Torch tag first. On
interruption, verify existing targets and resume only missing steps. Never
replace a tag.

```sh
test "$mode" = public
test "$tag" = "v$version"
test -s "${notes:?approved Torch notes}"
test "$commit" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
TZ=UTC git tag -a "$tag" "$commit" -m "$tag"
git push "https://github.com/$repo.git" "refs/tags/$tag"
test "$commit" = "$(gh api "repos/$repo/commits/refs/tags/$tag" --jq .sha)"
```

Follow the [verifier procedure](https://github.com/turian/verify2fmodel/blob/main/docs/release.md)
for the public Git consumer checks, annotated tag and release. Repeat from
the published tag with a valid and a wrong submission and an independent
Lake import and proof. Keep Verify off PyPI and the workspace off crates.io.

### Publish the Torch notes

Link the matching verifier release, PyPI, original qualification and exact
evidence. Include commands, hashes, limits and failures. Keep the qualification
SHA and any observer pin distinct from the later evidence tag. Use one source
line per paragraph or list item and preserve code blocks. Confirm Verify's
release is public and the Torch tag matches before creating missing notes.

```sh
test "$commit" = "$(gh api "repos/$repo/commits/refs/tags/$tag" --jq .sha)"
test "${verify_release:?approved Verify SHA}" = "$(gh api "repos/turian/verify2fmodel/commits/refs/tags/$tag" --jq .sha)"
test false = "$(gh release view "$tag" -R turian/verify2fmodel --json isDraft --jq .isDraft)"
test -s "${notes:?approved Torch notes}"
gh release create "$tag" -R "$repo" --verify-tag --title "$tag" --notes-file "$notes"
gh release view "$tag" -R "$repo" --json url,tagName,isDraft,publishedAt,body
```

Check both rendered GitHub pages and links. For 0.9.0 stop here.

## Promote Torch to PyPI separately

Public upload requires separate owner approval for this commit and both
file hashes. Recheck protection, publisher, exact tag, main, unused PyPI
version and unexpired receipt. Use the qualification ID and **ZIP** digest.

```sh
case "$mode" in
  public) ref=$tag ;;
  private) ref=main ;;
  *) exit 1 ;;
esac
gh workflow run publish.yml -R "$repo" --ref "$ref" -f mode="$mode" \
  -f version="$version" -f qualification_run="$run" \
  -f artifact_id="$artifact_id" -f artifact_sha256="$artifact_sha256"
```

Compare preflight hashes before protected environment approval. Resume by
publisher ID using [dispatch recovery](#recover-either-dispatch) if needed.

```sh
gh run view "${promotion_run:?publisher ID}" -R "$repo" --json url,attempt,headSha,jobs
gh run watch "$promotion_run" -R "$repo" --exit-status
```

Private preflight reinstalls the private wheel. Confirm publish and registry
reinstall skipped and stop. For public releases require successful publish
**and** reinstall, dependency checks and a clean installed call outside the
checkout. On partial or uncertain upload stop and reconcile logs, approvals
and served files. Never blindly retry an upload.

## Check the served files

Use the two approved hashes from qualification, independent of PyPI. Start
with no `dist/` in this checkout. The [served check](../scripts/publish_candidate.py)
requires exactly the two expected non-yanked filenames and index digests,
downloads both files and hashes their bytes.

```sh
test ! -e dist
VERSION="$version" SOURCE_HASH="${source_sha256:?sdist digest}" WHEEL_HASH="${wheel_sha256:?wheel digest}" \
  uv --no-config run --no-project --python 3.12 python -I scripts/publish_candidate.py served
sha256sum dist/*
```

Inspect the served description, links and install example. Save both run IDs,
attempts, URLs, source and publication targets, served filenames and SHA-256
values and reinstall outcome on the release issue. Keep the [0.9.0 record](https://github.com/turian/torch2fmodel/issues/142) intact.

# Release torch2fmodel and verify2fmodel together

This runbook releases Torch on PyPI and [Verify](https://github.com/turian/verify2fmodel/blob/main/docs/release.md)
on GitHub under the same `vX.Y.Z` tag. The commits and hashes identify the
tested files. [Preparation approval](https://github.com/turian/torch2fmodel/issues/277#issuecomment-7750775908)
keeps settings, tags, GitHub Releases and uploads as separate steps.

Use a fresh Bash session per version in a clean Torch checkout on a warm
Linux devbox with Git, authenticated `gh`, `jq`, `unzip`, `sha256sum`, Python
3.12 and uv 0.13.10. Run blocks individually and stop on errors.

## Which CUDA kernels do we ship?

We compare the [GPU manifest](../torch2fmodel/gpu-capabilities.json)
with the expected bytes in both the wheel and the source archive.
The base tier ships no custom CUDA kernels. PyTorch may still load NVRTC internally.
We check the pinned wheel independently in
[verify2fmodel](https://github.com/turian/verify2fmodel/issues/239).
Only runtime observations establish which code actually ran.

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

We coordinate each pair in one issue per repository, as for
[0.9.6](https://github.com/turian/torch2fmodel/issues/526) and
[its verifier](https://github.com/turian/verify2fmodel/issues/410). We schedule
hosted tests and approved CPU and GPU capacity before the one-day artifact window.

1. **Review the documentation on the combined tree** using the [paired review](https://github.com/turian/torch2fmodel/issues/274#issuecomment-7749923086).
   Check that [README](../README.md), [PACKAGE.md](../PACKAGE.md) and
   [GitHub Releases](https://github.com/turian/torch2fmodel/releases) cover a
   small call, metric device placement, aligned external resampling to 48 kHz
   and invalid `fs` on the function and metric. Draft thematic GitHub Release
   notes without repetitive install boilerplate. Cover both public APIs and
   stricter type rejection in the release notes.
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
   reviewed verify2fmodel SHA. At every bump, match the caller's
   `TORCH2FMODEL_EXPECTED_VERSION` in the pinned `verify-candidate.yml` to the
   new package version. Refresh the verifier pin and receipt checks together.
   `PINNED_OBSERVER_SHA` in `scripts/publish_candidate.py` must name the observer that
   the pinned verifier checks out. An older one makes the publisher refuse the ODAQ receipt.
   The pinned verifier also holds the SHA-256 of our `pyproject.toml` and `uv.lock` with the
   new version, so neither file may change between that verifier commit and the build.
   Check both [observer checkouts](../experiments/verification/README.md#which-installation-do-we-expect)
   and the metric and autograd replay. The candidate version applies to the
   product caller. The verifier controls retain their historical versions.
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

Public releases require ODAQ evidence through one of two enforced paths.

1. **Off-GitHub schema-2 receipt (`make odaq-release`).** We dispatch
   `release-qualification.yml` with `mode=public` and `include_odaq=false`
   (~19 minutes on GitHub Actions). It builds the immutable `qualified-dist`
   artifact and runs the wheel matrix, reference/census checks and independent
   verifier synthetic replay. We then run `make odaq-release` at pinned
   `verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c` on an approved
   32-vCPU Linux worker (`devbox run -workload octave -size 8xlarge`). We copy
   the canonical `odaq.json` and `odaq.sha256` into verify2fmodel's
   `results/torch2fmodel/X.Y.Z/` alongside `record.sha256`, and pass
   `odaq_receipt_ref=<verify2fmodel_commit_sha>:<odaq_json_sha256>` to
   `publish.yml` (and `--odaq-receipt-ref` to `scripts/release.py`).
   We used this path for 0.9.7, 0.9.8 and 0.9.9, in 42 to 43 minutes each on a devbox.
   For 0.9.10 we reused 190 saved answers, and it took 8 min 36 s.
2. **Hosted ODAQ fallback (`include_odaq=true`).** The hosted job in
   `release-qualification.yml` remains available if no devbox can run the
   comparison. For the final public handoff without `odaq_receipt_ref`, both
   `scripts/publish_candidate.py` and `scripts/release.py` require that
   hosted ODAQ job to have succeeded on the same qualification attempt.

```sh
set -euo pipefail
repo=turian/torch2fmodel
version=${next_version:?approved patch version, e.g. 0.9.10}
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
case "${mode:?public or private}" in
  public)
    # Use include_odaq=false when supplying odaq_receipt_ref from make odaq-release,
    # or include_odaq=true as the hosted fallback if no devbox can run it.
    odaq=${include_odaq:-false}
    gh api "repos/$repo/environments/pypi" | jq -e '
      select(.deployment_branch_policy.custom_branch_policies) |
      [.protection_rules[] | select(.type=="required_reviewers") | .reviewers[] |
        [.type,.reviewer.login]] | select(. == [["User","turian"]])'
    gh api "repos/$repo/environments/pypi/deployment-branch-policies" |
      jq -e --arg tag "$tag" 'select(.total_count == 1) |
        [.branch_policies[] | [.type,.name]] | select(. == [["tag",$tag]])'
    ;;
  private) odaq=false ;;
  *) exit 1 ;;
esac
```

## Qualify once on reviewed Torch main

Keep main at this commit through reinstall. We dispatch
`release-qualification.yml` on GitHub Actions (pinned to
`verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c`) with
`include_odaq=false` (~19 minutes) when supplying an off-GitHub schema-2
receipt, or with `include_odaq=true` as the hosted fallback.
We use `scripts/release.py --acquire-only` to obtain the public candidate
when the hosted ODAQ caller explicitly skipped replay. Both the final archive
handoff and publication still require ODAQ evidence. Every path checks that
any hosted ODAQ comparison succeeded on the same attempt.

Public qualification requires permitted noncommercial research and
[all 210 ODAQ trials](https://github.com/turian/torch2fmodel/issues/264)
on this exact wheel in scalar and batch CPU modes. For off-GitHub
qualification, we run `make odaq-release` at pinned
`verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c` on an approved
32-vCPU Linux worker (`devbox run -workload octave -size 8xlarge`, tracked in
[verify2fmodel#233](https://github.com/turian/verify2fmodel/issues/233) and
[torch2fmodel#395](https://github.com/turian/torch2fmodel/issues/395)).
`make odaq-release` accepts an unpacked `qualified-dist` directory directly
via `CANDIDATE_DIR` or `DEVBOX_DATA_DIR`. It does not require `identity.json`,
`GITHUB_*` variables or `gh api`. It defaults to `WORKERS=32` and the pinned
Hugging Face Hub commit `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`
(`turian/ODAQ-Collection`). It observes `verifier_sha`
(`8ea848ee02ba44326794fdea113630b25607eb1c`), `observer_sha`
(`904aae7d8a3f5460416ad3545c662005d7a37809`) and `historical_product_sha`
(`f22e46423100923636dc121b35275674caaffcab`) from clean git checkouts, and it
writes canonical `schema_version: 2` `odaq.json` and `odaq.sha256` to
`OUT_DIR` (or `DEVBOX_OUT_DIR`). Neither a prior aggregate nor a
[temporary cold and warm comparison](https://github.com/turian/verify2fmodel/pull/176)
can replace the full receipt.

For [offline reuse](https://github.com/turian/verify2fmodel/blob/main/adapters/odaq/README.md#reuse-private-mcgill-answers-offline)
we need explicit permission for the retained copy and an expiry.
[The current private research approval](https://github.com/turian/verify2fmodel/issues/94#issuecomment-7776394089)
covers one owner-only application data directory on the launching laptop.
Keep the stage, notices and `mcgill-answers.json` there. Approved research
workers may hold temporary copies only. Keep these files out of Git, CI
storage and public uploads. Check permissions and expiry before use.
Delete the retained copy by March 16, 2027 at 11:29 a.m. Eastern.

**Reused-answers policy for public promotion.** `make odaq-release` runs all 194
McGill pairs and saves the answers in its output directory. When `stage/` holds
`mcgill-answers.json` and `mcgill-answers.sha256`, and the pinned verifier names the same
SHA-256, it runs 4 fresh Octave controls, reuses 190 answers and runs all 210 torch2fmodel
scalar and batch CPU trials. A fresh receipt (`mcgill.provenance == "fresh"`) qualifies directly.
A reused one (`mcgill.provenance == "reused"`) qualifies **only** when verify2fmodel at
`odaq_receipt_ref` holds, in `results/mcgill-answers/`, a verified passing
`schema_version: 2` receipt of an earlier version (below `version`) with
`mcgill.provenance == "fresh"` and the exact same `mcgill.answers_sha256`.
We pass it as `prior_fresh_odaq_version=X.Y.Z:<odaq_json_sha256>`, with the
digest saved when that run finished. That fresh run can follow the release of its version,
so we keep its receipt apart from the version's own record.
The two receipts may name different observer commits. Both list the SHA-256 of every file
that McGill's process reads (`mcgill.files_sha256`), and those must match. **A new observer
commit therefore needs no new full run unless one of those files changed.** The refusal names
the file. Our own receipt must still name the pinned observer commit.
0.9.9 qualified with a fresh comparison that saved no answers. The first saved set comes from a
later full run on the published 0.9.9 archives, so its receipt also names version 0.9.9.
[The verifier's guide](https://github.com/turian/verify2fmodel/blob/main/adapters/odaq/README.md#what-the-saved-answers-depend-on)
lists what the answers depend on. For example, 24-worker or Octave 8.4.0 answers cannot be
reused on 32-worker Octave 9.4.0. Any difference stops the run. To run fresh, we take both
files out of `stage/`. `qualified-dist` expires after one day, so off-GitHub execution, receipt
commit/review in verify2fmodel, tagging and PyPI preflight must complete
within that window. Report integrity failures separately.

For **each** dispatch,
check the input names against the workflow at the selected ref, using
[the input check](#check-the-dispatch-inputs). Save the
workflow, ref, SHA, exact inputs and UTC start and end times with the run URL.

```sh
gh workflow run release-qualification.yml -R "$repo" --ref main \
  -f mode="$mode" -f include_odaq="$odaq"
```

### Check the dispatch inputs

Set `workflow` to the file we are about to dispatch and `inputs` to the names
we will pass with `-f`, for example `mode include_odaq`. An undeclared name
stops the block.

```sh
declared=$(gh workflow view "${workflow:?workflow filename}" -R "$repo" --ref "$commit" --yaml |
  sed -n '/^  workflow_dispatch:/,/^[^ ]/s/^      \([a-z0-9_]*\):.*/\1/p')
for name in ${inputs:?names passed with -f}; do
  grep -Fx "$name" <<<"$declared" || { echo "Undeclared input: $name" >&2; false; }
done
```

### Recover either dispatch

On a [missing ID or HTTP error](https://github.com/turian/torch2fmodel/issues/246#issuecomment-7733624475)
allow for registration. Set `workflow` to `release-qualification.yml` or
`publish.yml`, `ref` to the dispatched branch or tag (`main` or `$tag`) and
`window` to the UTC interval around dispatch. The lookup prints a run only when
exactly one matches the workflow, event, commit, ref and time range. Repeat only
the lookup while it finds none, and stop if it finds several.

```sh
gh run list -R "$repo" -w "${workflow:?workflow filename}" -e workflow_dispatch \
  --commit "$commit" --created "${window:?UTC start..end}" \
  --json databaseId,attempt,createdAt,headBranch,headSha,url |
  jq -e --arg ref "${ref:?dispatched branch or tag}" '[.[] | select(.headBranch == $ref)] |
    if length == 1 then .[0] else error("expected one run, found \(length)") end'
```

Check the attempt. Inspect the summary and job logs with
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
if [ "$mode" = public ] && [ "${odaq:?dispatch include_odaq value}" = false ]; then
  uv --no-config run --no-project --python 3.12 python -B scripts/release.py \
    --ref "$commit" --run "$run" --mode public --acquire-only
else
  uv --no-config run --no-project --python 3.12 python -B scripts/release.py \
    --ref "$commit" --run "$run" --mode "$mode"
fi
```

In acquisition mode, exit 0 and `promotion_ready: false` let us stage the
digest-checked candidate for measurement. ODAQ remains pending. We must run
the final public reader below after recording the off-GitHub result.

Retry only the reader on pending (3). Stop on failure (1) or blocked (2).
On exit 0, we save the JSON line, attempt URL and UTC `expires` on the release
issue. The reader gives us the ZIP digest (`artifact_sha256`) and both archive
hashes (`files`). We copy the independent verification receipt hash from the
qualification summary. That summary also gives the hosted ODAQ receipt hash
when requested. During acquisition we record ODAQ as pending. Only the final
off-GitHub receipt check below adds `odaq_receipt_sha256` to the reader JSON.

Set `artifact_id` and `artifact_sha256` from that JSON. Download by ID and
verify the ZIP before extracting it.

```sh
dest=$(mktemp -d)
gh api "repos/$repo/actions/artifacts/${artifact_id:?receipt ID}/zip" > "$dest/qualified.zip"
(cd "$dest" && printf '%s  qualified.zip\n' "${artifact_sha256:?ZIP digest}" | sha256sum --check --strict)
unzip -q "$dest/qualified.zip" -d "$dest"
cat "$dest/qualification.json"
(cd "$dest" && sha256sum --check --strict checksums.sha256)
```

Match `qualification.json` to the receipt, Torch SHA, run, attempt, version
and mode. Record its `evidence_sha256` after comparing it with the SHA-256 of
`evidence.json`. Record `verifier.revision`, check it against both workflow pins
and retain the observer SHA separately. Set `source_sha256`
and `wheel_sha256` from the reviewed sdist and wheel hashes. Review every
changed attempt. On expiry, changed commit or changed bytes, stop and
requalify before promotion. A local copy cannot renew the handoff.

Verify installs the wheel and checks the sdist digest. Test the sdist install
separately outside the checkout. For `public` releases without hosted
`include_odaq=true`, run `make odaq-release` at pinned
`verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c` against the unpacked
`$dest` candidate directory on an approved 32-vCPU Linux worker
(`devbox run -workload octave -size 8xlarge`). Verify the emitted `odaq.json`
and `odaq.sha256` offline with `replay_odaq --verify-receipt`. Copy both files
into verify2fmodel's `results/torch2fmodel/$version/` alongside
`record.sha256`. Before tagging and PyPI upload, record the merged
verify2fmodel commit SHA.

`replay_odaq --verify-receipt` checks that a record is consistent, not that a
run produced it, so an edited record with a rewritten `odaq.sha256` passes it.
Both `scripts/release.py` and the publisher therefore require the SHA-256 of
`odaq.json` from us. We compute it from the devbox output as soon as the run
ends and save it on the release issue with the devbox run. Never copy it from
verify2fmodel. The publisher cannot tell where we obtained it, and it does not
read the devbox run receipt.

The unpacked archives alone are not enough input, because the worker cannot reach
GitHub, Hugging Face or the PyTorch index. We stage one private directory on the
laptop that holds the approved ODAQ copy, and check each part before we start:

- `qualified-dist/`: the unpacked candidate, which passes its `checksums.sha256`.
- `candidate-runtime/`: `pyproject.toml` and `uv.lock` from `$commit`, and the pinned
  Torch CPU wheel split into `torch.whl.aa` and `torch.whl.ab`.
- `observers/` and `product/`: the `observer_sha` and `historical_product_sha` above, without symbolic
  links, which devbox refuses. [The verifier's guide](https://github.com/turian/verify2fmodel/blob/8ea848ee02ba44326794fdea113630b25607eb1c/docs/release.md#stage-the-inputs-for-a-devbox-replay)
  has the commands. A wrong commit stops the run after we pay for the box.
- `extras/mcgill.tar.gz`, `reader.py` and `stage/`, unchanged from the last release. To reuse
  McGill's answers, `stage/` also holds the pinned `mcgill-answers.json` and `mcgill-answers.sha256`.

```sh
# Off-GitHub 32-vCPU qualification at pinned verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c:
# A fresh run also writes McGill's private answers here, so this must be a new path inside the
# approved owner-only application data directory. devbox creates it.
odaq_out="${odaq_private:?approved private directory}/release-$version-output"
# A fresh run takes about 45 minutes, which is also devbox's default timeout.
# Run it from a verify2fmodel checkout.
devbox run -provider hetzner -workload octave -cold -size 8xlarge -timeout 2h \
  -data-in "${odaq_in:?staged private directory}" -data-out "$odaq_out" \
  turian/verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c -- make odaq-release
odaq_sha256=$(sha256sum "$odaq_out/odaq.json" | cut -d' ' -f1)
echo "$odaq_sha256"  # save on the release issue now
# Verify offline with the pinned replay_odaq binary before committing to verify2fmodel:
"${odaq_verifier_bin:?pinned replay_odaq binary}" \
  --verify-receipt "$odaq_out/odaq.json" --receipt-sha256 "$odaq_out/odaq.sha256"
# Copy $odaq_out/odaq.json and $odaq_out/odaq.sha256 into verify2fmodel
# results/torch2fmodel/$version/ with record.sha256. Copy nothing else: the
# mcgill-answers files stay private. The merged commit and the saved
# digest form odaq_receipt_ref=<commit>:<sha256>.
```

After off-GitHub replay, we require a fresh read of the same artifact.
For reused answers, we set `prior_fresh_odaq_version` to the version and digest of
the retained fresh receipt described above. For fresh answers, we leave it unset.

```sh
odaq_receipt_ref="${odaq_commit:?merged verify2fmodel SHA}:${odaq_sha256:?digest saved after the run}"
uv --no-config run --no-project --python 3.12 python -B scripts/release.py \
  --ref "$commit" --run "$run" --mode public \
  --odaq-receipt-ref "$odaq_receipt_ref" \
  --prior-fresh-odaq-version "${prior_fresh_odaq_version:-}" \
  --odaq-verifier-bin "${odaq_verifier_bin:?pinned replay_odaq binary}"
```

We require `PASS public archive handoff` and match the attempt, artifact ID,
ZIP digest and distribution hashes to the candidate we measured.

Record CPU and [CUDA](../experiments/cuda/README.md)
results on this wheel with full audio where permitted. For
[comparable timing](performance.md#comparable-release-measurements)
use one measurement per dedicated worker. Save hardware, runtime, hashes,
harness SHA, outcomes and teardown. Mark missing measurements explicitly.

### Which GPUs must each release run on?

The [shared GPU list](https://github.com/turian/verify2fmodel/blob/main/scripts/gpu-matrix.yaml)
is the authority. If this table differs from it, we follow the list and
correct the table. We run each row on the qualified wheel, with the image
profile that the [wheel launcher](../experiments/cuda/modal_wheel.py) selects
by default.

| `--gpu` | Compute capability | Device we record | Image profile | In the shared list |
| --- | --- | --- | --- | --- |
| `T4` | 7.5 | Tesla T4 | `cu126` | required |
| `A10` | 8.6 | NVIDIA A10 or A10G | `cu126` | required |
| `A100-40GB` | 8.0 | NVIDIA A100-SXM4-40GB | `cu126` | required |
| `L40S` | 8.9 | NVIDIA L40S | `cu126` | required |
| `H200` | 9.0 | NVIDIA H200 | `cu126` | required |
| `B200` | 10.0 | NVIDIA B200 | `cu130` | required |
| `RTX-PRO-6000` | 12.0 | NVIDIA RTX PRO 6000 Blackwell Server Edition | `cu130` | required |
| `B300` | 10.3 | NVIDIA B300 SXM6 AC | `cu130` | advisory |

The [`cuda.json` reader](https://github.com/turian/verify2fmodel/blob/main/scripts/cuda_matrix.rs)
is stricter than the list. It requires all eight rows, including `B300`, and
accepts no substitute device. The launcher also offers `H100!`, and the list
tolerates an H100 or an 80 GB A100 with a warning, but neither completes a
release record.

**Modal may give us another B300.** Four runs for 0.9.9 received a card named
`NVIDIA B300 SXM6 PC`, with the same memory, and our probe stopped at the name.
The probe now accepts both names. **Nothing has been measured on the PC card:** no comparison ran there.
The shared list and the reader still name only the AC card, so a run on the PC card
gives us a log but does not fill the `B300` row. We report it and run the row again.

We run all eight rows from the reviewed checkout, with the Modal SDK login
set up. The launcher attempts every row once, one sandbox of at most 300
seconds each. It saves each row's output to `<GPU>.log` in the `--logs`
directory, prints a `LOG` line with that file's path, SHA-256 and exit status
and a `ROW` line with the result, and exits nonzero if a required row fails.
Without `--run` it only stages the inputs and names the rows. A failure is a
result to record, so we keep the log and do not rerun until it passes. To
repeat one row for a stated reason, we replace `--matrix --logs "$logs"` with
`--gpu`, save the output to a new file and keep both logs.

```sh
logs=$(mktemp -d)
status=0
uv --no-config run --python 3.12 --script experiments/cuda/modal_wheel.py \
  --wheel "$dest"/*.whl --sha256 "${wheel_sha256:?wheel digest}" --commit "$commit" \
  --matrix --logs "$logs" --run > "$logs/summary.txt" 2>&1 || status=$?
printf 'exit=%s logs=%s\n' "$status" "$logs"
cat "$logs/summary.txt"
```

We also require [device isolation on two L40S](../experiments/cuda/README.md#checking-the-installed-wheel-on-two-l40s-devices).
This rents two GPUs for at most 180 seconds. It also records whether NVRTC
was mapped before and during scoring.

```sh
uv --no-config run --python 3.12 --script experiments/cuda/modal_isolation.py \
  --wheel "$dest"/*.whl --sha256 "${wheel_sha256:?wheel digest}" --commit "$commit" \
  --probe "$(git rev-parse HEAD)" --run
```

These commands do not complete the [shared release matrix](https://github.com/turian/verify2fmodel/issues/239),
and we report each gap with the release.

- The `cuda.json` reader on verify2fmodel's `main` accepts the 0.9.5 through
  0.9.10 archives and any later `X.Y.Z` release. For a later release its two-device
  entry takes the isolation probe's result from two L40S, with at least 18
  passing tests, and pins that runtime, including driver 620.70.10. A run on
  another driver does not fill the entry. The reader refuses an L40S that reports
  50,921,144,320 bytes of memory, as [the one for 0.9.10 did](support-matrix.md#cuda), in any later release.
- The `cu126` image holds PyTorch 2.13.0. No launcher here runs the wheel on
  the lowest PyTorch that the package allows.
- No launcher here runs L40S ODAQ, rotating or otherwise, or any check on
  Hugging Face, including H200 on driver 580.
- The [GPU checks of the published package](#check-the-published-package-on-gpus)
  run only when we start them. Nothing schedules them.

### Record the CUDA evidence for each device

We keep the original worker log and its SHA-256 with each GPU run. From the
verify2fmodel checkout on an approved worker with the [release tool](https://github.com/turian/verify2fmodel/blob/8ea848ee02ba44326794fdea113630b25607eb1c/scripts/release.rs#L1387),
we check the log digest against the run receipt and apply only that GPU's log
to the matching entry. We use a fresh output path.

```sh
cargo run --locked --bin release -- --cuda-apply "$entry" "$worker_log" > "$updated_entry"
```

We include the emitted entry under `qualification`, in `modal_sweep` or
under `hugging_face` as applicable. We inspect `frozen_challenge` for the
case identities and retained counts including D and E, `gradients[].adbb.failed`
for each active lane, and `bilateral_finite_differences.status` and its
fixed-step evidence. Before recording a new release we require the complete
`cuda.json` to pass the strict schema check.

```sh
cargo run --locked --bin release -- --cuda-check "$receipt_dir/cuda.json" --require-structured
```

We report the scientific verdicts separately. A complete record can still
document branch or gradient failures. We preserve historical receipts with
their original digests and [identify what they cover](verification.md#what-passed-on-094).

## Publish the paired GitHub Releases only after approval

Private main rehearsals skip to [publisher preflight](#promote-torch-to-pypi-separately).
For public releases check export clearance, independent review, the recorded
off-GitHub `results/torch2fmodel/X.Y.Z/odaq.json` receipt in verify2fmodel,
and both verify2fmodel proof receipts at the final `verify_release` SHA. Stop
on any failed or missing required gate. After approval of the targets, notes
and hashes, recheck the live qualification and push the Torch tag first.
**The order is our tag, then the verifier's release check on its `main`, then the
verifier's tag.** That check looks for our tag and fails until it exists. On
interruption, verify existing targets and resume only missing steps. Never
replace a tag. Write the approved tag message to a file first, including any
notable release and verification timings. We pass `--cleanup=whitespace` because
Git otherwise drops message lines that start with `#`.

```sh
test "$mode" = public
test "$tag" = "v$version"
test -s "${notes:?approved Torch notes}"
test -s "${tag_message:?approved tag message file}"
test "$commit" = "$(gh api "repos/$repo/commits/main" --jq .sha)"
TZ=UTC git tag -a "$tag" "$commit" --cleanup=whitespace -F "$tag_message"
git push "https://github.com/$repo.git" "refs/tags/$tag"
test "$commit" = "$(gh api "repos/$repo/commits/refs/tags/$tag" --jq .sha)"
```

Follow the [verifier procedure](https://github.com/turian/verify2fmodel/blob/main/docs/release.md#check-the-merged-revision)
for the release check, the public Git consumer checks, annotated tag and release. Repeat from
the published tag with a valid and a wrong submission and an independent
Lake import and proof. Keep Verify off PyPI and the workspace off crates.io.

### Publish the Torch notes

Link the matching verifier release, original qualification and exact
evidence. Leave out the PyPI link for a new version: we publish these notes
before the upload, so the link would not resolve yet. We add it
[after the upload](#promote-torch-to-pypi-separately). The 0.9.0 files are
already on PyPI, so its notes link them. Use thematic bullets with merged PR links, a short plain-English
Verification summary, archive SHA-256 hashes and a Full Changelog compare link.
Include notable release and verification timings in the summary, matching the
annotated tag message. Do not repeat install boilerplate. Keep the qualification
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
For `public` mode with off-GitHub ODAQ, pass `-f odaq_receipt_ref="$odaq_receipt_ref"`
(and `-f prior_fresh_odaq_version="$prior_fresh_odaq_version"` when
`mcgill.provenance == "reused"`). That commit must already be on verify2fmodel
`main`. `publish.yml` `preflight` then checks out pinned
`verify2fmodel@8ea848ee02ba44326794fdea113630b25607eb1c`, builds `replay_odaq`,
runs `replay_odaq --verify-receipt` and verifies all release bindings in
`scripts/publish_candidate.py`. When `odaq_receipt_ref` is omitted in `public`
mode, `preflight` requires the hosted ODAQ job to have succeeded on the same
qualification attempt.

```sh
case "$mode" in
  public) ref=$tag ;;
  private) ref=main ;;
  *) exit 1 ;;
esac
gh workflow run publish.yml -R "$repo" --ref "$ref" -f mode="$mode" \
  -f version="$version" -f qualification_run="$run" \
  -f artifact_id="$artifact_id" -f artifact_sha256="$artifact_sha256" \
  -f odaq_receipt_ref="${odaq_receipt_ref:-}" \
  -f prior_fresh_odaq_version="${prior_fresh_odaq_version:-}"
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

After a public upload passes the [served-file check](#check-the-served-files),
we add `https://pypi.org/project/torch2fmodel/X.Y.Z/` for this version to the
approved notes, update the GitHub Release and check that the link resolves.

```sh
gh release edit "$tag" -R "$repo" --notes-file "${notes:?approved Torch notes with the PyPI link}"
```

## Check the served files

**In the first minutes after an upload PyPI can still give an old answer.** It lets caches keep
the index for 10 minutes (`cache-control: max-age=600`) and the version's JSON page for 15
(`max-age=900`).

- **The version's JSON page** can answer 404. The two scripts below wait for it: the served check
  for about 3 minutes, and [`pypi_check.py`](../experiments/cuda/pypi_check.py) for up to 10.
- **The index that `uv` and `pip` read** can still lack the version. `uv` then stops with
  "there is no version of torch2fmodel==X.Y.Z". For 0.9.10 the source archive met this error twice
  and the wheel once, while other installs worked. We infer that some servers still gave out an old
  index. So a few good answers in a row do not show that every server is ready.

Before any other check, such as a clean install, we wait 12 minutes after the upload. If an install still
misses the version, we keep its log and repeat the whole check, not only the part that failed.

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
values and reinstall outcome on the release issue. Then update
the [support matrix](support-matrix.md) and the README status section to the
published version from its verify2fmodel record. Keep the [0.9.0 record](https://github.com/turian/torch2fmodel/issues/142) intact.

## Check the published package on GPUs

The hosted reinstall runs on CPU. After publication we also install the version
from PyPI on `T4`, `L40S` and `RTX-PRO-6000`, with the newest dependencies that
PyPI resolves. Each image build installs them anew. We require PyPI's wheel to
have the approved SHA-256, the installed files to be that wheel's bytes and
every test in the released `tests/test_cuda_metric.py` to run and pass, with
none skipped. These tests compare CUDA with CPU on synthetic signals. They do
not repeat the corpus qualification.

```sh
uv --no-config run --python 3.12 --script experiments/cuda/pypi_check.py post-publish \
  --version "$version" --sha256 "${wheel_sha256:?wheel digest}" --commit "$commit" \
  --probe "$(git rev-parse HEAD)" --run
```

Between releases we run the same command weekly with `weekly` in place of
`post-publish`, naming the latest published version. It uses `T4`, `L4` and
`RTX-PRO-6000`. Each profile rents three GPUs, one at a time, for at most
300 seconds each. We keep the output, including every `ROW` and `LEDGER` line.

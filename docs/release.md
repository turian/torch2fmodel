# Release torch2fmodel

## Scope

We release one wheel and one source archive for a specific Git commit. We
record their SHA-256 digests before testing. A change to either file starts
a new qualification. The [release tracker](https://github.com/turian/torch2fmodel/issues/138)
records the current decision. The verifier can publish its research separately.

## Prepare

1. Choose a clean, reviewed `main` commit. Check the version in
   [pyproject.toml](../pyproject.toml), [citation](../CITATION.cff) and
   [changelog](../CHANGELOG.md). Check the [archive inventory](https://github.com/turian/torch2fmodel/issues/78#issuecomment-7730917953),
   dependency audit, lock, supported environments and any known discrepancies.
2. Rehearse with `Private :: Do Not Upload` in the distribution. For a public
   candidate, review the metadata change **before** building. Keep the
   version consistent in both archives. Confirm the release tag and PyPI
   version are unused.
3. Confirm the workflow at that commit exposes the inputs below. The
   [archive handoff](https://github.com/turian/torch2fmodel/pull/235),
   [ODAQ integration](https://github.com/turian/verify2fmodel/issues/54)
   and [publisher](https://github.com/turian/torch2fmodel/pull/230) have
   separate controls. Stop if the selected revision lacks a required step.

## Qualify the exact artifacts

Run [release qualification](../.github/workflows/release-qualification.yml)
on the chosen revision. A private rehearsal can omit the long study. For
0.9.0 we include the full ODAQ comparison for permitted noncommercial
research. Choose `mode=public` only when the archives have public metadata.
The qualification workflow itself cannot upload to PyPI.

```sh
repo=turian/torch2fmodel
gh workflow view release-qualification.yml -R "$repo" --yaml
gh workflow run release-qualification.yml -R "$repo" --ref main -f mode=public -f include_odaq=true
```

Match the returned run to the reviewed commit. Inspect each job, including
skips and reruns. Require all evidence from the same successful attempt.

| Check | Required evidence |
| --- | --- |
| Installation | One sdist, one wheel built from it. Validate metadata, license files, file list, source bytes, hashes and installed module origins. Run the WAV and README examples, normalized and PCM APIs, and offline tests outside the checkout. |
| Historical reference | Regenerate the pinned McGill traces and 14 schedules. Check five mono pairs plus the stereo duplicate, the five frozen challenges and all 2,748 retained rows on six SASSEC pairs. |
| CPU reference | On Python 3.12.12 and Torch 2.13.0+cpu, compare scalar and batch separately with all 182 pairs. Require 168 interior values within ±0.0005 inclusive, 14 identities at 100, and the [unrounded budgets](verification.md). Keep the other supported Python and Torch install checks distinct. |
| Gradients | Check finite backward, independent examples, stable-branch differences, a failing detachment control and restoration. Preserve the sustained full-vector result and its fixture-specific bounds. Explain changed branches and any version-specific endpoint convention. |
| Independent replay | The [pinned verifier](https://github.com/turian/verify2fmodel/issues/7) must accept the exact wheel and reject an incorrect one. Check its receipt against the run, hashes and source revision. |
| ODAQ | Require all 210 trials, 194 distinct decoded pairs and 22 references with the [frozen controls](https://github.com/turian/verify2fmodel/issues/30#issuecomment-7727462981). Check scalar and batch, decisions and continuous errors. A four-case pilot or install-only run cannot qualify the full comparison. Release aggregate results only. |
| CUDA | For a candidate GPU claim, check the same installed wheel on the [named hardware](performance.md). Otherwise label candidate CUDA unmeasured and cite the historical run separately. |

## Decide

- [ ] Link the commit, run and attempt, `qualified-dist` artifact ID and ZIP
  digest, wheel and sdist hashes, `evidence.json`, verifier and ODAQ receipts,
  support matrix and limitations from the [release record](https://github.com/turian/torch2fmodel/issues/141).
  Preserve the permitted summaries before the one-day handoff expires.
- [ ] Stop on an unexplained discrepancy, incomplete gate, changed commit,
  expired artifact or digest mismatch. Record the first differing input,
  computation stage, branch and error. Never mark a skipped job as passing.
- [ ] Confirm independent review of the exact commit. Obtain explicit approval
  for the version, tag, destination and two hashes. Check the protected
  `pypi` environment and its [Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
  before tagging. Qualification alone grants no publishing authority.

## Publish and verify

After approval, point the unused version tag at the reviewed commit. Dispatch
`publish.yml` from that tag. Supply `mode=public`, the package version, the
successful qualification run ID, the artifact ID and the **ZIP** SHA-256.
Check the two file digests displayed before approving the deployment.
Promote only those original archives.

Check the [served file list](https://pypi.org/pypi/torch2fmodel/0.9.0/json)
for the selected version, hash both downloads, install the served wheel
in a fresh environment outside the checkout and run the examples. Link the
result to the [promotion issue](https://github.com/turian/torch2fmodel/issues/142).
If an upload is partial, inspect what PyPI serves before taking further action.
Never overwrite or silently replace released bytes.

# Guide to the 2f-model

We compare an estimate with an aligned 48 kHz reference using the
[installed PyTorch scorer](../README.md#install). For the [published 0.9.0 files](https://pypi.org/project/torch2fmodel/0.9.0/#files),
we link the [matching verifier release](https://github.com/turian/verify2fmodel/releases/tag/v0.9.0)
and the [original report](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0).
The report identifies the earlier verifier revision used for qualification.

| To understand | Read |
| --- | --- |
| Inputs, units and the reported score | [Quickstart](../README.md) and [WAV example](../examples/score_wav.py) |
| When a score of 100 is uninformative | [Coverage before averaging](../README.md#check-coverage-before-averaging) |
| Where CPU and CUDA disagree | [Published and private A100 comparisons](verification.md#a100-comparisons) |
| Which claims have evidence | [Verification methods and limits](verification.md) and [stage evidence](stages.md) |
| How we qualify a version and verify the PyPI install | [Release runbook](release.md) |
| How the two features determine the score | [The 2f-model study](research.md) |
| Why the same formula can yield different numbers | [Implementation comparison](../research/implementation-comparison.md) |
| How we separate the publications from historical code | [Publication reading](../research/publications-only/spec.md) and [structured challenges](../research/next-port-and-fuzzing.md) |
| What a theorem says about executable code | [Rust and Lean](../formal-methods-trials.md) and [independent statement checks](../research/publications-round-trip/README.md) |
| Whether the score predicts perceived quality | [Listening evidence by task](../research/listening-evidence.md) |
| Where batching helps in development tests | [Performance and gradient measurements](performance.md) |

## Choosing a development check

On CI or a warm devbox, `make test` runs the [first-slice Torch smoke test](../experiments/first-slice/run.py)
and reducer replay. The [hosted wheel tests](https://github.com/turian/torch2fmodel/actions/workflows/waveform-score.yml)
exercise installed imports, examples and API tests outside the checkout.
The [reference CPU job](verification.md#test-an-installed-wheel) also checks
all 182 SASSEC pairs. `make verify` checks whether the research report
matches published `main`. We use the wheel results to assess the scorer.

## Reproducing a discrepancy

We check the [source and corpus identities](../experiments/original-mcgill-182/README.md)
before interpreting any score. The [reference schedules](../experiments/reference-census/README.md)
and [recorded precursors](../experiments/first-slice/mcgill/README.md) let us
trace the first difference through the computation. The
[waveform replay](../experiments/first-slice/waveform/README.md) compares
those observations with the native scorer. Each experiment states its own
scope and controls.

## Dependency updates

[Dependabot](../.github/dependabot.yml) waits 14 days for routine updates.
The bot's delay excludes security proposals. Our [uv cutoff](../pyproject.toml)
also covers transitive packages and **does apply to security fixes**. A recent
fix may need a manual PR before the bot can resolve it.

For an urgent fix we record the advisory, exact package and version, reason and
expiry in the PR. In `[tool.uv]` we constrain that package to the reviewed
`name==version` in `constraint-dependencies` and set
`exclude-newer-package = { name = false }` using its actual name. We keep the
global cutoff, run `uv lock` and `uv lock --check`, review the diff and run
the installed-wheel tests. Once the version reaches 14 days we remove the
temporary exception and constraint, then regenerate and recheck the lock.

## Checking dependencies

Use `make lock` to resolve with uv 0.13.10. We pin the installer in CI and
check its version before running the maintenance commands. Dependabot uses
its own uv to propose changes. A direct `uv lock` skips the Makefile version
check. We check the resulting lock with the pinned installer in CI. The
separate `uv_build` backend stays at 0.13.8.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
We also check the uv cutoff.

Before changing the numerical reference lock, we review the cutoff and
advisory results, then compare the installed scorer on the same inputs
under both environments. We check frame choices, feature and score errors,
clipping and backward behavior separately. The [Torch 2.15 compatibility
test](https://github.com/turian/torch2fmodel/issues/261#issuecomment-7734955810)
shows why matching a displayed score alone is insufficient.

Run `make audit` in a trusted checkout with uv and the GitHub CLI. We look
up release tags for action commits and send package names, ecosystems and
versions to [OSV](https://osv.dev/). We query external reusable workflows by their pinned Git commit. The [audit script](../scripts/dependencies.py)
checks registry entries in uv and Cargo locks, pinned experiment requirements,
citation tools and Actions. A match makes the command fail so we can review
the affected code. An empty result applies only to the versions we queried
that day. System packages, toolchain binaries and vendored sources require
separate checks.

## Replaying the Rust experiments

We select stable Rust from [the root pin](../rust-toolchain.toml) for the
scanners and staged sources. We use [Lean 4.36](../lean-toolchain) for both
the model and the translator backend. We keep the [extraction pins](../extraction.toml)
together because Charon reads compiler internals. The exact Rust nightly,
Charon revision, Aeneas release, Lean backend and Mathlib revision must agree.
These are development tools. Installing the Python package needs none of them.

We retain the original experiments while [the independent verifier](https://github.com/turian/verify2fmodel/issues/4)
replays them. We transfer one obligation at a time, starting with
[the five-sample gate](https://github.com/turian/verify2fmodel/issues/51).
We check the original program, require the changed comparison to fail at
equality, and check the restored program before retiring duplicate coverage.
The [installed Torch check](https://github.com/turian/torch2fmodel/issues/220)
stays here because a Rust proof alone cannot detect an edit to the caller.

## Software citation

We read the software version from `pyproject.toml`.
We keep the author and repository URL in `CITATION.cff`.
Run `make update-citation` to refresh the citation and `make cite` to print
BibTeX for a clean checkout.
CI checks for drift, validates the file
against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/396f738fb025b1d8acdb02a56ffc923f95dc8999/schema.json) and rejects a numeric family name.
Use the release date for the published version and cite the exact commit
for development results. Include a top-level `doi` only for that release.

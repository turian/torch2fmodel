# Guide to the 2f-model

We score an estimate against an aligned 48 kHz reference with the
[installed PyTorch scorer](../README.md#install). This guide maps each question
about that score to the document that answers it. The latest
[published 0.9.10 files](https://pypi.org/project/torch2fmodel/0.9.10/#files)
have a [matching verifier release](https://github.com/turian/verify2fmodel/releases/tag/v0.9.10)
and a [0.9.10 qualification report](https://github.com/turian/verify2fmodel/tree/v0.9.10/results/torch2fmodel/0.9.10).
They keep the public scoring API of 0.9.5.
The [versioned qualification matrix](verification.md#release-qualification-matrix)
lists receipts and verifier revisions for earlier releases. Each release needs
its own [archive checks](release.md#review-the-next-pair-before-freezing-the-archives).

We propose to keep the [public scoring API](../README.md#what-we-plan-to-keep-stable-in-1x)
in 1.x. We [migrate PCM callers](../COMPATIBILITY.md#migrate-from-094-to-095)
before upgrading from 0.9.4. We check reference coverage and clipping before
using scores. [Waveform gradients](../README.md#waveform-gradients) remain
experimental even for active references and unclipped scores.

| To understand | Read |
| --- | --- |
| Inputs, units and the reported score | [Quickstart](../README.md) and [WAV example](../examples/score_wav.py) |
| When a score of 100 is uninformative | [Coverage before averaging](../README.md#check-coverage-before-averaging) and [blind spots, including errors above 18 kHz](../README.md#psychoacoustic-blind-spots-and-cross-corpus-summary) |
| CUDA verification, `TwoFModel` GPU audit, and CPU/CUDA limits | [CUDA audit](cuda.md) and [versioned qualification matrix](verification.md#release-qualification-matrix) |
| Which claims have evidence | [Verification methods and limits](verification.md) and [stage evidence](stages.md) |
| How we qualify a version and verify the PyPI install | [Release runbook](release.md) |
| How the two features determine the score | [The 2f-model study](research.md) |
| Why the same formula can yield different numbers | [Implementation comparison](../research/implementation-comparison.md) |
| How we separate the publications from historical code | [Publication reading](../research/publications-only/spec.md) and [structured challenges](../research/next-port-and-fuzzing.md) |
| What a theorem says about executable code | [Rust and Lean](../formal-methods-trials.md) and [independent statement checks](../research/publications-round-trip/README.md) |
| Whether the score predicts perceived quality | [Listening evidence by task](../research/listening-evidence.md) |
| Why the gradient cannot tune a sine tone | [Clean-tone gradient study](../experiments/clean-tones/README.md) |
| Where batching helps in development tests | [Performance and gradient measurements](performance.md) |

## Choosing a development check

On CI or a warm devbox, `make test` runs the [first-slice Torch smoke test](../experiments/first-slice/run.py)
and reducer replay. On a Linux devbox, `make box-test` runs every checkout
test in the locked environment. The [hosted wheel tests](https://github.com/turian/torch2fmodel/actions/workflows/waveform-score.yml)
exercise installed imports, examples and API tests outside the checkout.
The [reference CPU job](verification.md#test-an-installed-wheel) also checks
all 182 SASSEC pairs. With `make verify` we use `bakery ci-wait` to read
first-slice CI for the pushed commit, including the Markdown link check.
We also compare the research report with published `main`.
We use the wheel results to assess the scorer.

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

We keep Torch and torchmetrics out of `constraint-dependencies`, because an
exact pin there stops the resolver from taking any other version of that
package. `uv.lock` holds the tested versions, and `uv lock` keeps them until
someone asks for an upgrade. The bot moves only the lock. Our tests name the
Torch versions they expect, so a Torch PR fails until we review the new release
and update them. CI and the GPU launchers install torchmetrics 1.9.0 by name,
so we update those names when we accept a new torchmetrics.

We do constrain `numpy==2.5.5` on Python 3.14 and later. torchmetrics depends on
numpy, and our reducer measurements pin numpy 2.1.3 on Python 3.12. When we added
the metrics extra, uv reused 2.1.3 on every interpreter, although 2.1.3 has no
wheels for CPython 3.14. A lock made from scratch may choose the newer numpy by
itself, but the constraint keeps an update of the older lock from going back.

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
check. We check the resulting lock with the pinned installer in CI.
We use `uv_build` 0.13.13 to build the package in CI and on GPU workers.
The release build checks the backend against the SHA-256 hashes in
[build-constraints.txt](../.github/build-constraints.txt). Update that file and the GPU
launchers with the pin in `pyproject.toml`, or `make check-deps` fails.
The `build` dependency group repeats the pin so that `uv.lock` records the backend's
hashes. A devbox requires them when `uv sync` builds our package.

We run `make check-deps` in CI to check weekly Dependabot coverage, the
14-day cooldown for routine proposals and consistent GitHub Action pins.
We also check the uv cutoff.

A new numerical reference lock has to pass two gates. For **security** we run
`make audit`, respect the 14-day cutoff or record the exception above, and pin
the exact Torch wheel by SHA-256. For **numerics** we compare the installed
scorer on the same inputs under both environments. We check frame choices,
feature and score errors within the existing budgets, clipping, and backward
behavior including the slopes at the clip limits, each separately. The
comparison must also reject a fault planted in the scorer. The [Torch 2.15
compatibility test](https://github.com/turian/torch2fmodel/issues/261#issuecomment-7734955810)
shows why matching a displayed score alone is insufficient.

Run `make audit` in a trusted checkout with uv. We send `GH_TOKEN` or
`GITHUB_TOKEN` to GitHub when either is set and otherwise query without
authentication. We withhold the token from redirected requests. We look
up release tags for action commits and send package names, ecosystems and
versions to [OSV](https://osv.dev/). We query external reusable workflows by their pinned Git commit. The [audit script](../scripts/dependencies.py)
checks registry entries in uv and Cargo locks, pinned experiment requirements,
PEP 723 script dependencies, remote `PACKAGES` and `PIP_PACKAGES` lists,
citation tools and Actions. We normalize local builds such as `+cpu` to the
base PyPI version. The static check covers the tracked launchers' declared
Python installs. A match makes the command fail so we can review the affected
code. An empty result applies only to the versions we queried that day. Base
image contents, system packages, toolchain binaries and vendored sources
require separate checks.

## Formal verification and third-party Rust peer comparisons

All authoritative Lean 4 proofs, Aeneas Rust-to-Lean extraction, and Rust
verification suites live in [verify2fmodel](https://github.com/turian/verify2fmodel)
(see [verify2fmodel/docs/omnibus.md](https://github.com/turian/verify2fmodel/blob/main/docs/omnibus.md)
and [issue 311](https://github.com/turian/verify2fmodel/issues/311)).
In `torch2fmodel`, we retain [the root Rust toolchain pin](../rust-toolchain.toml)
solely to build third-party upstream Rust peer scorers (`audioeval-rs` and
`sori-metrics`) in `experiments/six-pairs/` and `experiments/upstream-paper/` for
empirical cross-implementation comparison. Installing the Python package needs
none of those development tools.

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

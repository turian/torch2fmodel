# torch2fmodel agent notes

- For what the project is and where it stands, read [README.md](README.md) and
  [docs/omnibus.md](docs/omnibus.md). Read the omnibus first, then the open issues.
- The global agent notes (turian/dotfiles `dot_claude/AGENTS.md`) apply too. This file adds only
  this repo's rules.

## Read before the relevant task

| Task | Where to start |
| --- | --- |
| Change a scoring stage or a numerical comparison | [Stage evidence](README.md#implementation-status) and [the port plan](research/next-port-and-fuzzing.md) |
| Interpret the publications or change a formal claim | [Publication-derived specification](research/publications-only/spec.md) and [verify2fmodel](https://github.com/turian/verify2fmodel) |

## Development and review

- **DO: Keep Python observers for paired verification in the Torch repository, outside the package.**
  Pin the observer independently of the installed wheel. Give it inputs only.
  Keep independent expectations, tolerances, mutations and verdicts in the verifier.
- **DO: Treat torchzimtohrli and torch2fmodel as sibling repositories with shared tooling.** File each issue about shared tooling (CI, packaging, release, dependencies, security or test harnesses) in both repositories, linked to each other, and port the fix to both. Keep an issue about one model alone, such as its proofs or publication, in that model's repository.
- **DO: Try every bug on the sibling package.** When we find or fix a bug in one package or its verifier, run its failing example against the sibling, and add the check to both verifiers when it applies. Otherwise record `Sibling probe: not applicable, because …` in the pull request.
- **DO: Match release versions within each pair.** Use the same release version for the PyTorch package and its companion verifier.
- **DO: Name the standard that makes a public feature correct, and ship the feature only when it meets that standard.**
  - **Scores** follow a pinned reference implementation, or a published definition with reference outputs we can check. Our own reading of a paper, even with passing tests, is research and stays out of the package, including under `experimental`.
  - **Gradients** follow mathematics. The default gradient is the derivative of the score we ship, checked against finite differences where the score is differentiable. It needs no reference implementation. A gradient altered to help training is a surrogate: name it as one, keep it off by default and show evidence on real audio.
  - When the reference has a blind spot, report it plainly instead of inventing a replacement score.
  - Treat merging into the package as a decision to release.
- **DO: Write our repository and package names in lowercase, even at the start of a sentence.** Preserve the exact case of code identifiers, file paths and environment variables.
- **DO: Write Markdown in the scientific “we”.** Organize each document around the question, findings, evidence and limitations so it reads coherently from start to finish. Explain consequential disagreements through their technical tradeoffs. Keep reviewer names, deliberations and chronological work logs out of the narrative.
- **DO: Start with the decision.** Which product requirement or formal-methods learning goal does this serve? What would change if it failed? Choose the simplest sufficient check and a stopping point. Budget the two goals independently.
- **DO: Define the claim.** Name its authority, inputs, units, indexing, state and exceptional cases. Reproduce pinned McGill v1r0 Basic behavior in the historical PyTorch profile. Give a differing publication interpretation or proposed correction its own name.
- **DO: Ask what could still pass.** What evidence would falsify the claim? Could a wrong implementation pass? Which assumptions remain unchecked, and does the evidence cover the code we use? For a consequential experiment, freeze a distinguishing prediction, tolerance, control and budget before inspecting the result.
- **DO: Keep stages observable.** Start with readable eager CPU float64 for numerical stages. Compare decoded samples and units, ordered coordinates and shapes, initialization and padding, then states, branch decisions, features, raw score and clipped score. Replay the first divergence on identical operands and preserve a minimized witness.
- **DO: Check composition and numerical decisions.** Exercise the actual caller and carry state across frame boundaries, including preroll. Require exact discrete decisions and stage-specific numerical budgets elsewhere. Test ties and adjacent representable values. Check for nonfinite arithmetic before clipping.
- **DO: Run backward for gradient claims.** Compare a directional derivative on a fixed branch and verify that deliberately detaching the relevant link breaks the check. A claim about training utility or listeners needs its own evidence.
- **DO: Challenge the oracle.** Name shared code, constants and data. For ambiguous publications, freeze independent readings before comparing them. Select fixtures for the behavior they distinguish and reserve fresh challenge inputs. For a mutation, demonstrate changed behavior on a concrete input, then restore and recheck. Examine a surviving mutant for equivalence, domain and observability.
- **DO: Review the theorem statement first.** Explain it in English, test whether meaningful inputs satisfy its hypotheses, and identify its callers, axioms and trusted tools. Distinguish a checked example, a universal mathematical result and a refinement of extracted Rust. Test the link to the product wherever it remains outside the theorem.
- **DO: Evaluate tools on real work.** Record what a trial establishes beyond existing checks, and the effort to author, review and repair it. Stop when the decision is settled or the trial budget is reached. Keep educational tool trials off the product's critical path.
- **DO: Check the statement independently.** Freeze the intended theorem and its definitions
  separately from the proof. Use Lean Comparator to check the statement and allow only
  `propext`, `Quot.sound` and `Classical.choice`. Require rejection of a provable weakening.
- **DO: Replay the proof with an independent kernel.** Record the pinned tools, imported
  dependencies and verdict of each checker. For extracted Rust, also change a source
  branch, demonstrate the wrong result, regenerate and restore. State what remains trusted.
- **DO: Distinguish observed execution from inference.** Label planned reads and recomputed decisions explicitly. Claim that an operation executed only when we observed it in the actual caller.
- **DO: Choose evidence that can distinguish a real mistake.** Use executable tests for concrete examples. Add or keep a Lean proof when it establishes a useful general property, rules out a plausible design, connects an implementation to its specification, or supports such a result. Explain the claim and assumptions in plain English, identify what could still go wrong in the caller, and test that link where possible. Remove redundant proofs after checking dependencies and preserving useful witnesses and negative controls in executable tests. Record what coverage remains in the PR.
- **DO: Turn every numerical, correctness, security or verifier-soundness bug into a permanent claim in the companion verifier, probe the pinned upstream reference when a counterpart exists, and record what we tried.** Add a compact deterministic Rust check with a planted-mistake negative control in the companion verifier; keep PR CI fast by placing micro-witnesses in existing jobs and heavier sweeps or replays out of PR CI on approved remote compute. When an upstream counterpart exists, **probe bidirectionally**: replay a witness from our PyTorch or verifier code against the pinned reference, and replay any witness discovered in a pinned reference against our PyTorch implementations (CPU and CUDA) to classify whether both sides break similarly (implementation-only bug, shared upstream defect, upstream-only defect, or perturbation fragility); otherwise record `Reference probe: not applicable, because …`. State the tool, witness, reference outcome and new claim in the fix PR body (linking the companion verifier PR when separate); for security bugs, keep the witness and reference outcome in the private advisory and link to it from the PR.
- **DO: Label bug severity and record pinned-reference findings in the companion verifier.** Tag bug issues and PRs with `severity:critical`, `severity:high`, `severity:medium`, or `severity:low`, and summarize user-visible Torch bug fixes thoroughly in each GitHub Release rather than adding a per-PR markdown ledger. Record pinned-reference bugs, quirks, and their bidirectional PyTorch status in the companion verifier's `docs/reference-bugs.md` (keeping un-disclosed security exploit witnesses private).

## Where things run

- **DO: Run project Python with uv (`uv run --locked`).** Keep `uv.lock` in sync with `pyproject.toml`. Use `uv lock` for local resolution. Run `uv sync`, `uv run` and Torch checks on CI or a warm devbox.
- **DO: Use standard GitHub-hosted Linux runners under turian.** Keep heavy work on approved build boxes or CI. Use the [Makefile](Makefile) for available entry points. `make verify` checks publication of the research report. The computational jobs exercise the scorer.
- **DO: Make a regression gate fail on a wrong result.** Verify expected rows, order and multiplicity when they matter. Report blocked, unsupported, skipped or unmeasured work explicitly. Link the tested commit, input hashes, configuration and result. Preserve diagnostic values when hashes cannot explain a difference, subject to source permissions.

## Git and review

- **DO: Use GitHub Releases as the changelog; do not add a `CHANGELOG.md` or repeat install boilerplate.** Start with a one-line link to the paired release, group changes into thematic bullets with merged PR links, keep internal security-advisory labels and internal tracking codes out of public notes, add a short plain-English `Verification` summary including measured release/verification speed highlights when notable (and in annotated tag messages), include a compact `SHA-256` block for product archives, and end with the GitHub `Full Changelog` compare link when a previous tag exists.
- **DO: Keep each PR focused.** Link its requirement and the evidence appropriate to the change. Keep changing implementation status in the [README](README.md#implementation-status) and link historical findings to their receipts.
- **DO: Name tasks, claims, checks, issues and findings in plain English with full links instead of opaque letter-number tracking codes.** Use descriptive plain-English titles and labels in new docs, `AGENTS.md`, release notes, issue titles, comments and code; retain only external technical standards (`SHA-256`, `IEEE-754`, `f32`, `PCM16`, GPU SKUs, version tags, GitHub issue/PR links), identifiers defined outside these repositories (governance, advisory and upstream IDs), and existing keys matched by code, receipts or frozen documents.
- **DO: Use a separate Claude Code subagent as the PR judge.** Select the latest Claude
  Opus (`model: opus`) and set `effort: xhigh` on the subagent. Confirm the resolved model
  and effort. If either is unavailable, leave the PR unmerged.
- **DO: Follow the [rjwalters/loom judging process](https://github.com/2AMLogic/loom/blob/3d42b09cd181756addc2e977a4b07f13d00c49ca/defaults/.agents/skills/loom-judge/SKILL.md).**
  We can run the review directly in Claude Code without installing or running Loom.
  Read the requirement, inspect the exact diff, check executed tests and unresolved threads,
  and record the verdict against the reviewed commit. Recheck the head before merging.

## Definition of done

- The normal entry point implements the stated behavior. Relevant controls distinguish it from a plausible error.
- The evidence supports the claim at its stated scope. Record remaining assumptions or limitations and the independent review.

# 2f-model agent notes

- For what the project is and where it stands, read [README.md](README.md) and
  [docs/omnibus.md](docs/omnibus.md). Read the omnibus first, then the open issues.
- The global agent notes (turian/dotfiles `dot_claude/AGENTS.md`) apply too. This file adds only
  this repo's rules.

## Read before the relevant task

| Task | Where to start |
| --- | --- |
| Change a scoring stage or a numerical comparison | [Stage evidence](README.md#implementation-status) and [the port plan](research/next-port-and-fuzzing.md) |
| Interpret the publications or change a formal claim | [Publication-derived specification](research/publications-only/spec.md) and [Rust extraction and proof scope](experiments/first-slice/aeneas/README.md) |

## Scoring and verification

- **DO: Reproduce the pinned McGill v1r0 Basic behavior for the historical PyTorch port.** Keep a publication-derived interpretation separately named when it differs.
- **DO: Compare each ported stage with the original on the same inputs.** Frame lists are ordered and can expose differences that matching rounded scores conceal.
- **DO: Name the implementation and input domain a proof covers.** The extraction connects a Lean theorem to the modeled Rust function. The corresponding PyTorch path has its own evidence.

## Where things run

- **DO: Run builds, tests and lint on Blacksmith CI or an existing warm devbox.** Use the [Makefile](Makefile) for the available entry points. `make verify` checks publication of the research report; the computational jobs exercise the scorer.

## Git and review

- **DO: Have a separate, named Claude Opus subagent judge each PR at the commit being merged.** Run the [Loom judge process](https://github.com/2AMLogic/loom/blob/3d42b09cd181756addc2e977a4b07f13d00c49ca/defaults/.agents/skills/loom-judge/SKILL.md) directly in the session. Record the verdict and check results on the PR.

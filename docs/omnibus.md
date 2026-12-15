# Guide to the 2f-model

We start with a practical question. If two programs produce different scores
for the same recording, which operation accounts for the difference?

| To understand | Read |
| --- | --- |
| Inputs, units and the reported score | [Quickstart](../README.md) and [WAV example](../examples/score_wav.py) |
| Which claims have evidence | [Verification methods and limits](verification.md) |
| How the two features determine the score | [The 2f-model study](research.md) |
| Why the same formula can yield different numbers | [Implementation comparison](../research/implementation-comparison.md) |
| How we separate the publications from historical code | [Publication reading](../research/publications-only/spec.md) and [structured challenges](../research/next-port-and-fuzzing.md) |
| What a theorem says about executable code | [Rust and Lean](../formal-methods-trials.md) and [independent statement checks](../research/publications-round-trip/README.md) |
| Whether the score predicts perceived quality | [Listening evidence by task](../research/listening-evidence.md) |
| Where batching helps | [Performance and gradient measurements](performance.md) |

## Reproducing a discrepancy

We check the [source and corpus identities](../experiments/original-mcgill-182/README.md)
before interpreting any score. The [reference schedules](../experiments/reference-census/README.md)
and [recorded precursors](../experiments/first-slice/mcgill/README.md) let us
trace the first difference through the computation. The
[waveform replay](../experiments/first-slice/waveform/README.md) compares
those observations with the native scorer. Each experiment states its own
scope and controls.

## Software citation

We read the software version from `pyproject.toml`.
We keep the author and repository URL in `CITATION.cff`.
Run `uv run --script scripts/citation.py --write` to refresh the citation.
CI runs the same command with `--check` and leaves the checkout untouched.
Until we set `date-released` in the citation file, the entry describes a
development snapshot. Include a top-level `doi` only for that release.

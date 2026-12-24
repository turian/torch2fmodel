# Replaying stereo comparisons

We check whether [12 scoring paths](https://github.com/turian/torch2fmodel/issues/308#issuecomment-7775527329)
reproduce their own observations on 14 generated stereo pairs. On the
[polarity control](https://github.com/turian/torch2fmodel/issues/154#issuecomment-7775281725),
reversing just the left prediction channel changed the signed channel cross
product from +74,522,112,000 to −74,522,112,000 counts². All 12 scores stayed
within 4 × 10⁻⁸ points of their originals. Changing gain affected every score.
We draw no inference about listeners.

## Run

We use the existing [upstream workflow](../../.github/workflows/upstream-paper.yml)
to stage the pinned sources. The extra steps run only on manual request.

```sh
gh workflow run upstream-paper.yml --ref main -f wheel_probes=true
```

[replay.sh](replay.sh) installs the hash-pinned 0.9.1 wheel with CPU Torch
2.13.0, checks the import outside the checkout and runs all paths. It takes
`numpy==2.5.5` and `scipy==1.18.1`, with the other peer dependencies, from the
[six-pair lock](../six-pairs/requirements.lock). In a
prepared Linux environment with the installed wheel, NumPy and Torch, we
can also run just the wheel from the repository root.

```sh
uv run --locked --no-sync python -Iu experiments/wheel-probes/matched.py
```

For reuse we add this directory to the Python import path.
`matched.pairs()` returns ordered `(name, reference, prediction)` triples of
signed PCM16 NumPy arrays shaped `[2, samples]` at 48 kHz. We check all
[28 hashes](stereo.sha256) on interleaved little-endian samples without
headers. `matched.normalized(pcm)` returns float32 samples divided by 32768.
`matched.wheel(reference, prediction)` takes normalized arrays and calls the
public scorer with the prediction first. `legacy.inputs(root, rows)` writes
the pairs to WAVs for the staged adapters.

## What we check

We froze [observed.tsv](observed.tsv) from the [five primary paths](https://github.com/turian/torch2fmodel/actions/runs/49829628436/job/153533793795)
and [seven file adapters](https://github.com/turian/torch2fmodel/actions/runs/49826661127/job/153523402560).
We check ordered results within 4 × 10⁻⁸ points, identity at 100, the final
repeat, and both left flips. We require an interior gain score. On the gain
pair we also compare scalar Torch powers, scalar and batch precursors, batch
masks, features and raw and clipped scores across the inversion. We compare
McGill feature bits and selected observer outputs. We do not observe McGill
powers or every internal branch.

- The early signal occupies samples 0–1023. Seabass scored it like identity.
  We scale the prediction by 0.8 for the gain pair.
- We duplicate mono channels for the rounded boundary, full, partial, two
  silent, quiet and constant cases. We round half counts to nearest even.
  The [fractional and mono study](https://github.com/turian/torch2fmodel/issues/308#issuecomment-7775196155)
  has different inputs.
- We distinguish native exceptions by class, Rust's `TooFewSamples` and
  nonfinite returns (`nan`). N/A means we did not request the optional paths.
  A missing requested adapter or a changed outcome fails the replay.
- We reuse the [six-pair adapters](../six-pairs/alternatives.py). The McGill
  paths use returned features. AFsp, EAQUAL, GstPEAQ and peaqb beta use
  printed final features, peaqb-fast uses averaged running features, and
  the other paths return scores. Single-pair calls provide no evidence for
  batching, gradient or metric-state behavior. We collect no benchmarks.

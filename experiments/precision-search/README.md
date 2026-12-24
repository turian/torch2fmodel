# Do the CPU scorer's derivatives survive a high-precision check?

We compared the shipped CPU scorer, its first two derivatives and its metric
state with high-precision or exact arithmetic. We found no defect in these
synthetic CPU clips. One stage function, called directly with inputs the scorer
never supplies, returned NaN second derivatives. We have since repaired some of
those cases.

## Run it

From a checkout, on a warm Python devbox:

    make precision-search

This takes about five minutes on 8 CPUs and runs outside PR CI. It installs the
locked environment and a hash-pinned gmpy2 wheel for CPython 3.13 on Linux.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `SEED` | 200000 | First seed |
| `STATE_SECONDS` | 30 | Time for the state walks |
| `CLIP_SECONDS` | 120 | Time for whole clips |
| `STAGE_SECONDS` | 20 | Time for each stage and input range |
| `TORCH` | locked version | `2.14.1` installs the CPU wheel pinned in `torch-2.14.1.txt` |
| `REPLAY` | none | Clip seeds or files to diagnose as well, separated by commas, such as `flagged.txt,flagged-later.txt` |

The command fails if:

- a planted mistake passes, or ends as explained;
- a state walk mismatches;
- a raw score differs by more than 1e-8, or a derivative is nonfinite;
- the batch and scalar first derivatives differ by more than 1e-8 of scale, defined
  below, unless one of the rules below explains it;
- a clip difference stays unexplained; or
- a stage differs in the physical input range, or rejects an input from it.

It only reports differences in the extreme range. The time limits decide how many
seeds run, so compare results by seed.

## What each file does

- `hp.py` computes the score in 320-bit arithmetic without Torch.
- `clips.py` generates clips and compares the raw score with its first and
  second derivatives along one direction. We difference the high-precision score
  with a very small step.
- `explain.py` replays a clip whose derivatives differ, and decides whether
  rounding explains it.
- `rounding.py` bounds the rounding error of every compared value.
- `flagged.txt` lists the 82 clips that the two large runs flagged, and
  `flagged-later.txt` lists 35 more.
- `stages.py` compares single stages, in the physical range and at extreme
  magnitudes. The make target runs it at 4,000 bits.
- `state.py` saves, loads, merges, resets, casts and rejects metric state, and
  compares the totals with exact fractions.
- `controls.py` plants mistakes that the clip comparison must catch.

## How we measure a derivative error

We compare derivatives along one direction. Each is a sum over all samples of
gradient times direction. We divide an error by its **scale**, the sum of the
absolute values of those terms, or by the exact derivative if that is larger. The
second derivative uses its own terms in the same way. All derivative errors here
are relative to scale unless we say otherwise, including the 1e-8 limit for first
derivatives and the 1e-6 limit for second ones.

**An error that is small against scale can be large against the derivative
itself.** Positive and negative terms often cancel, so the derivative can be
near zero, hundreds of times smaller than its scale. Rounding at a kink changes some of the
terms. When the rest nearly cancel, that change can exceed the whole derivative or
reverse its sign.

## When does rounding explain a difference?

The scorer has absolute values and maxima. When the two compared numbers are
nearly equal, rounding can pick the other side of the kink, where the derivative
is different. We accept that cause only if all of these hold:

1. **The replay is faithful.** Replayed with Torch's own choices, both the batch
   and the scalar scorer return the package's derivatives exactly. A defect in the
   package therefore stays visible.
2. **A comparison did go the other way,** in each scorer that disagrees.
3. **Every compared gap is right to within its rounding bound.** We derive the
   bounds from operation counts and published FFT error analysis, and never from
   an observed gap. The FFT bound assumes that Torch's library is at least as
   accurate as a textbook radix-2 transform.
4. **The exact choices restore agreement,** to 1e-8 for the first derivative and
   1e-6 for the second. The batch and scalar scorers then agree to 1e-8 too.

Clips with identical stereo channels need a separate rule, because the maximum
over channels is then an exact tie. We accept a tie only if the first derivative
agrees, the two channels' directions differ by at most four rounding units, and
the clip agrees fully when both channels share one direction.

At that same tie, the batch and scalar scorers may send the gradient to different
channels. We accept a difference between them only if the code finds all of these
on that clip:

1. The two channels are bitwise identical in both signals.
2. Both derivatives lie between the exact slopes on the two sides. The only
   allowance is the rounding of our own dot product, 7e-12 of scale, from its
   operation count.
3. In a shared direction the two scorers agree to 1e-8, and the clip matches the
   exact derivatives or is itself explained by rounding at a kink.

A difference between the scorers can also be rounding at a kink, under the first
set of rules. Every other difference fails. The output counts these ties
separately, beside the number of clips with identical channels.

## Results

All runs but the last used Torch 2.13.0. All used TorchMetrics 1.9.0 and gmpy2
2.3.2 on 8 x86-64 CPUs. The large runs used development commits that are on no branch. Their seeds and
arithmetic match the committed scripts. The committed version added the controls,
the rules above, a tie test and a floor for subnormal errors.

| Run | Commit | First seed | Clips | State walks of 80 steps |
| --- | --- | ---: | ---: | ---: |
| First | `53b69067fd8d` | 1000 | excluded, see below | 10,520 |
| Earlier large run | `496b151a0042` | 50000 | 963 | 18,833 |
| Final large run | `846d0a906093` | 200000 | 1,454 | none |
| Before the scalar replay | `9ea6446` | 200000 | 1,982, repeating the final run's seeds | 12,401 |
| Committed form, 900 seconds of clips | `9daf474` | 200000 | 1,830, repeating them again | 11,115 |
| Committed form, default settings | `90e3a3b` | 200000 | 194, repeating them again | 9,279 |
| Committed form, default settings, Torch 2.14.1 | `90e3a3b` | 200000 | 208, repeating them again | 10,493 |

We exclude the first run's clips because the high-precision code rounded to the
nearest integer where it should truncate. In the earlier large run another 951
clips stopped on a reporting error in our script. They are not counted. The run
before the scalar replay found seed 201516, described below.

### Whole clips

The final run covered 11 families of synthetic clips. In 737 of 1,454, the clip
shared a batch with a neighbour scaled by 1e-6.

- **Score:** the raw score was within 2e-12 on every clip.
- **Derivatives:** the median difference was 4e-17 of scale for the first and
  2e-16 for the second.
- **Largest first-derivative difference: 5.3% of scale,** on a clip with a
  digital-silence gap (seed 200243). It is also 5.3% of the derivative itself.
- **Largest second-derivative difference: 29% of scale,** on a nearly equal clip in
  the earlier run (seed 50816). It is 223% of the second derivative itself, which
  has the wrong sign. Identical-channel clips aside, both are rounding at a kink.
- **Against the derivative itself, errors are larger.** Of the 82 clips flagged
  below, 14 have a first derivative off by more than 5.3% of its own value. Two are
  off by more than 100%, both with the wrong sign: seed 50816 by 223% and seed 50739
  by 157%. We did not record this ratio for unflagged clips.
- **No second-derivative check on 139 clips.** Their slopes differ on the two
  sides, so we checked only that the first derivative lies between them.

| Branch | Clips that reached it |
| --- | ---: |
| Band power below the 1e-12 floor | 503 |
| At least one detected frame | 936 |
| No detected frame | 518 |
| Detected frames with zero total steps | 31 |
| Raw score below 0, from 0 to 100, above 100 | 141, 743, 570 |

We flagged clips whose first derivative differed by more than 1e-8, or second by
more than 1e-6, both relative to scale. We then replayed all 82 under the rules above:

| Cause | Final run | Earlier run |
| --- | ---: | ---: |
| Rounding at a kink | 43 | 26 |
| Identical stereo channels | 9 | 4 |
| Unexplained | 0 | 0 |

- **Rounding at a kink.** The replay with Torch's own choices returned the
  package's derivatives exactly on all 82 clips. No compared gap was off by more
  than 4% of its bound. Four of the 69 clips compared only the first derivative.
- **Identical channels.** Our direction came from the gradient, and rounding made
  it differ between the channels by at most 3.3e-16. The high-precision second
  difference then steps across the tie.
- **The largest relative gap error was 4%, between two tiny numbers.** On a
  constant signal (seed 50212, highest band), both modulation patterns had decayed
  from about 10 at the onset to 2.4e-14. The gap was off by only 1e-15. Each pattern
  is a difference of compressed excitation near 1.01, multiplied by about 10, so
  one rounding unit there (2.2e-16) can move it by about 2e-15. In the other 68
  clips, the largest relative gap error was 3e-13.

**The batch and scalar scorers can differ when both channels are identical.** The
committed run found 13 such ties in 1,830 clips, 212 of them with identical channels.
The first is seed 200419. Seed 50006 is another.

- **Cause.** The batch scorer keeps the two channels exactly equal, and the
  gradient at the tie is split between them. The scalar scorer rounds one to ten
  values per clip up to 4e-15 apart, and gives that gradient to one channel. We
  measured this with a one-off script on ten of these clips.
- **Size.** The batch and scalar derivatives differ by at most 2.1e-5 of scale (seed
  201411), and by at most 3.1e-6 on the others. Relative to the derivative itself,
  the largest difference is 0.17%, on the same clip. Both derivatives lie between the
  exact slopes, so each is a valid choice at the tie.
- We do not count this as a defect.

**Rounding can also separate the two scorers on one channel.** Seed 201516 is a
mono, nearly equal clip. The scorers return -0.00422 (batch) and -0.00411 (scalar),
and the exact derivative is -0.00123, so both are more than three times too large.

| Seed 201516, first derivative | Relative to scale | Relative to the derivative itself |
| --- | ---: | ---: |
| Batch against exact | 0.49% | 242% |
| Scalar against exact | 0.48% | 234% |
| Batch against scalar | 1.7e-4 | 2.5% |

Of the clip's comparisons, 616 went the other way in the batch scorer and 609 in
the scalar scorer. With the exact choices, both scorers match the exact derivative
within 2e-17 of scale, or 1e-14 of the derivative itself.

**The search passes on PyTorch 2.14.1 too.** PyTorch 2.14.0 changed the derivative of
`clamp` and `clamp_min` exactly at a bound, from 1 to 0. Our first
run on 2.14.1 failed for that reason alone: the check of the final score assumed
the older rule exactly at 0 and 100. It now accepts the whole slope or none, and
still rejects half a slope. On both versions, the replay of all 117 flagged clips
gave the same causes, with none unexplained.

### Single stages

A case is one random batch of inputs to a stage. These counts add the two large
runs, and both input ranges.

| Stage | Cases |
| --- | ---: |
| Band grouping and spreading | 3,680 |
| Modulation | 5,693 |
| Detection | 1,456 |
| Pooling over channels and bands | 62,540 |
| Weighted mean and detected steps | 735 |
| Final score, including inputs aimed at 0 and 100 | 11,618 |

In the physical range the committed form reports no difference. The large runs
flagged only subnormal derivatives and exact whole-decibel ties, which the
committed form handles. We reran the earlier run's first seed (50000) with the
committed checks for 100 seconds per stage, without a flag. That reached 83 of its
607 physical-range detection batches, so we did not recheck every earlier flag.

At extreme magnitudes the remaining differences are loss of precision near the
limits of binary64, plus the NaN below.

`mcgill_detection` accepts any positive excitation. When we ran this search, its
second derivative near 1e-300 could be NaN where the true value is finite. We have
since repaired some of these cases, where the probability saturates at 1. In a new
sample of excitation pairs, one of them between 2.5e-308 and 1e-150, 7,452 second
derivatives have a true value that binary64 can hold. NaN fell from 49 to 3 of them.
Infinity stayed at 5, and 170 lose accuracy or underflow to 0, as before. The scorer
supplies at least about 1.04, even for silence.

## Can the search fail?

**Planted mistakes, in the clip comparison:**

| Planted mistake | Clip 1007, no detected frames | Clip 1000, with detected frames |
| --- | --- | --- |
| Level-dependent slope detached | Caught | Caught |
| Carried temporal state detached | Missed | Caught |
| Second derivative of log₁₀ scaled by 1.001 | Missed | Caught |

The two misses are expected: both mistakes act through detection. A clip can only
expose the branches it reaches.

**Planted mistakes that rounding must not excuse.** Clip 200243 differs only by
rounding at a kink. We scaled the modulation derivative by 1.001 on that clip:

| Planted in | Result |
| --- | --- |
| Both scorers | Unexplained: the replay does not return the package's derivatives |
| The batch scorer only | Unexplained, for the same reason |
| The scalar scorer only | Unexplained, for the same reason |

A scalar-only defect must not hide behind a flipped comparison. On clip 201516,
where rounding also separates the scorers, the same scalar defect ends as
unexplained. So does the whole scalar gradient scaled by 1.001, which the replay
reproduces, because the exact choices do not restore agreement.

The controls also edit the clip's record to remove its flips, exceed a rounding
bound, still disagree after the exact choices, or hold a NaN. Each ends as
unexplained. So do an identical-channel record with a wrong first derivative and
one with distant directions.

**Planted mistakes at the tie between identical channels,** on clip 200419 and in
the scalar scorer only:

| Planted mistake | Result |
| --- | --- |
| Eight times the mean channel gradient moved to one channel | Unexplained: outside the exact slopes |
| Whole gradient scaled by 1.001 | Unexplained: differs even in a shared direction |
| 0.1% of the mean channel gradient moved to one channel | **Accepted** |

The last row is a known limit, described below.

**Historical failures, in the stage sweep.** On the code before
[the detection and HVP fix](https://github.com/turian/torch2fmodel/pull/408), it
finds nonfinite second derivatives of modulation and of detected steps. Before
[the small-step fix](https://github.com/turian/torch2fmodel/pull/422), it finds
those of detected steps. In the search environment, for the first:

    git archive 3ce6cea^1 torch2fmodel | tar x -C "$OLD"
    cd experiments/precision-search && PREC=4000 PYTHONPATH="$OLD" python stages.py 5 1

Use `61ae8a5^1` for the second. We have not planted a mistake in the state walks.

## Limits

- **Our reading of the model is not independent.** The arithmetic and derivatives
  are. The formulas, constants and conventions follow the package source, and
  `clips.py` takes the retained frame range from the package. The search can
  catch derivative and rounding defects. It cannot catch a shared misreading, or
  a wrong start or stop frame.
- **We check second derivatives only in the batch scorer.** The scalar scorer's first
  derivative is checked and replayed.
- **A small enough defect can hide at a channel tie.** If it only moves gradient
  between identical channels, and stays between the exact slopes, we accept it as a
  tie. The controls plant one to show this. A sudden rise in the tie count would be
  the warning.
- **The rounding bounds are loose,** by a factor of 25 or more on these clips. They
  bound what rounding could do, and do not estimate what it did.
- **The clips are synthetic and short,** 26 to 30 hops, on CPU only.
- **The state walks replace the scorer** with a simple function.

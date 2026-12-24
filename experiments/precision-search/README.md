# Do the CPU scorer's derivatives survive a high-precision check?

We compared the shipped CPU scorer, its first two derivatives and its metric
state with high-precision or exact arithmetic. We found no defect in these
synthetic CPU clips. One clip stays unexplained. One stage function, called directly with inputs the scorer
never supplies, returns NaN second derivatives.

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
| `REPLAY` | none | Clip seeds or files to diagnose as well, separated by commas, such as `flagged.txt,50006` |

The command fails if:

- a planted mistake passes, or ends as explained;
- a state walk mismatches;
- a raw score differs by more than 1e-8, or a derivative is nonfinite;
- the batch and scalar first derivatives differ by more than 1e-8, except at the
  tie described below;
- a clip difference stays unexplained; or
- a stage differs in the physical input range.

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
- `flagged.txt` lists the 82 clips that the two large runs flagged.
- `stages.py` compares single stages, in the physical range and at extreme
  magnitudes. The make target runs it at 4,000 bits.
- `state.py` saves, loads, merges, resets, casts and rejects metric state, and
  compares the totals with exact fractions.
- `controls.py` plants mistakes that the clip comparison must catch.

## When does rounding explain a difference?

The scorer has absolute values and maxima. When the two compared numbers are
nearly equal, rounding can pick the other side of the kink, where the derivative
is different. We accept that cause only if all of these hold:

1. **The replay is faithful.** Replayed with Torch's own choices, the clip
   returns the package's first and second derivatives within 1e-12. A defect in
   the package therefore stays visible.
2. **A comparison did go the other way.**
3. **Every compared gap is right to within its rounding bound.** We derive the
   bounds from operation counts and published FFT error analysis, and never from
   an observed gap. The FFT bound assumes that Torch's library is at least as
   accurate as a textbook radix-2 transform.
4. **The exact choices restore agreement,** to 1e-8 for the first derivative and
   1e-6 for the second.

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

Every other difference between the scorers fails. The output counts these ties
separately, beside the number of clips with identical channels.

## Results

All runs used Torch 2.13.0, TorchMetrics 1.9.0 and gmpy2 2.3.2 on 8 x86-64 CPUs.
The large runs used development commits that are on no branch. Their seeds and
arithmetic match the committed scripts. The committed version added the controls,
the rules above, a tie test and a floor for subnormal errors.

| Run | Commit | First seed | Clips | State walks of 80 steps |
| --- | --- | ---: | ---: | ---: |
| First | `53b69067fd8d` | 1000 | excluded, see below | 10,520 |
| Earlier large run | `496b151a0042` | 50000 | 963 | 18,833 |
| Final large run | `846d0a906093` | 200000 | 1,454 | none |
| Committed form, 900 seconds of clips | `9ea6446` | 200000 | 1,982, repeating and passing the final run's seeds | 12,401 |
| Committed form, default settings | `9ea6446` | 200000 | 261, repeating them again | 12,147 |

We exclude the first run's clips because the high-precision code rounded to the
nearest integer where it should truncate. In the earlier large run another 951
clips stopped on a reporting error in our script. They are not counted. We
stopped the 900-second run after its clips, once it had found the unexplained
clip below. The default run passed.

### Whole clips

The final run covered 11 families of synthetic clips. In 737 of 1,454, the clip
shared a batch with a neighbour scaled by 1e-6.

- **Score:** the raw score was within 2e-12 on every clip.
- **Derivatives:** the median relative difference was 4e-17 for the first and
  2e-16 for the second.
- **Largest first-derivative difference: 5.3%,** on a clip with a digital-silence
  gap (seed 200243).
- **Largest second-derivative difference: 29%,** on a nearly equal clip in the
  earlier run (seed 50816). Identical-channel clips aside, both are rounding at a
  kink.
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
more than 1e-6. We then replayed all 82 under the rules above:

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
900-second run found 14 such ties in 1,982 clips, 232 of them with identical channels. The first
is seed 200419. Seed 50006 is another.

- **Cause.** The batch scorer keeps the two channels exactly equal, and the
  gradient at the tie is split between them. The scalar scorer rounds one to ten
  values per clip up to 4e-15 apart, and gives that gradient to one channel. We
  measured this with a one-off script on ten of these clips.
- **Size.** The derivatives differ by at most 2.1e-5 of their scale (seed 201411),
  and by at most 3.1e-6 on the other 13. Both lie
  between the exact slopes, so each is a valid choice at the tie.
- We do not count this as a defect.

**One clip is unexplained: seed 201516.** It is a mono, nearly equal clip, first
reached by the 900-second run. The batch and scalar derivatives differ by 1.7e-4 of
scale, and each is about 0.5% from the exact one. Replaying the batch scorer with
the exact choices restores agreement to 2e-17, so rounding at a kink explains the
batch side. The scalar scorer probably rounded some comparisons the other way, but
we do not replay it, so we have not shown that. A run long enough to reach this
seed fails. The default two minutes on 8 CPUs do not reach it.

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

`mcgill_detection` accepts any positive excitation, but near 1e-300 its second
derivative can be NaN where the true value is finite. The scorer supplies at
least about 1.04, even for silence.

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
| The batch scorer only | Unexplained: batch and scalar differ |
| The scalar scorer only | Unexplained: batch and scalar differ |

The controls also edit the clip's record to remove its flips, exceed a rounding
bound, still disagree after the exact choices, or hold a NaN. Each ends as
unexplained. So do an identical-channel record with a wrong first derivative and
one with distant directions.

**Planted mistakes at the tie between identical channels,** on clip 200419 and in
the scalar scorer only:

| Planted mistake | Result |
| --- | --- |
| Eight times the mean channel gradient moved to one channel | Unexplained: outside the exact slopes |
| Modulation derivative scaled by 1.001 | Unexplained: differs even in a shared direction |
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
- **The exact-choice replay covers the batch scorer.** The scalar scorer is held to
  it by the 1e-8 limit on their difference, for first derivatives only.
- **A small enough defect can hide at a channel tie.** If it only moves gradient
  between identical channels, and stays between the exact slopes, we accept it as a
  tie. The controls plant one to show this. A sudden rise in the tie count would be
  the warning.
- **The rounding bounds are loose,** by a factor of 25 or more on these clips. They
  bound what rounding could do, and do not estimate what it did.
- **The clips are synthetic and short,** 26 to 30 hops, on CPU only.
- **The state walks replace the scorer** with a simple function.

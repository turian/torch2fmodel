# Do the CPU scorer's derivatives survive a high-precision check?

We compared the shipped CPU scorer, its first two derivatives and its metric
state with high-precision or exact arithmetic. We found no defect in these
synthetic CPU clips. One stage function, called directly with inputs the scorer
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
| `REPLAY` | none | Comma-separated clip seeds to diagnose as well |

The command fails if a control passes when it should not, a state walk
mismatches, a raw score differs by more than 1e-8, a value or derivative is
nonfinite, a clip difference stays unexplained, or a stage differs in the
physical input range. It only reports differences in the extreme range. The time
limits decide how many seeds run, so compare results by seed.

## What each file does

- `hp.py` computes the score in 320-bit arithmetic without Torch.
- `clips.py` generates clips and compares the raw score with its first and
  second derivatives along one direction. We difference the high-precision score
  with a very small step.
- `explain.py` repeats a clip whose derivatives differ, with Torch's comparisons
  forced to the high-precision choice.
- `stages.py` compares single stages, in the physical range and at extreme
  magnitudes. The make target runs it at 4,000 bits.
- `state.py` saves, loads, merges, resets, casts and rejects metric state, and
  compares the totals with exact fractions.
- `controls.py` plants mistakes that the clip comparison must catch.

## Results

All runs used Torch 2.13.0, TorchMetrics 1.9.0 and gmpy2 2.3.2 on 8 x86-64 CPUs.
The large runs used development commits that are on no branch. Their seeds and
arithmetic match the committed scripts. The committed version added the controls,
the exit codes, a tie test and a floor for subnormal errors.

| Run | Commit | First seed | Clips | State walks of 80 steps |
| --- | --- | ---: | ---: | ---: |
| First | `53b69067fd8d` | 1000 | excluded, see below | 10,520 |
| Earlier large run | `496b151a0042` | 50000 | 963 | 18,833 |
| Final large run | `846d0a906093` | 200000 | 1,454 | none |
| Committed form | `05ed5c84aa86` | 200000 | 246, repeating the final run's first seeds | 11,812 |

We exclude the first run's clips because the high-precision code rounded to the
nearest integer where it should truncate. In the earlier large run another 951
clips stopped on a reporting error in our script. They are not counted.

### Whole clips

The final run covered 11 families of synthetic clips. In 737 of 1,454, the clip
shared a batch with a neighbour scaled by 1e-6.

- **Score:** the raw score was within 2e-12 on every clip.
- **Derivatives:** the median relative difference was 4e-17 for the first and
  2e-16 for the second.
- **Largest first-derivative difference: 5.3%,** on a clip with a digital-silence
  gap (seed 200243).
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
more than 1e-6. Every flagged clip has a demonstrated cause:

| Cause | Final run | Earlier run |
| --- | ---: | ---: |
| A comparison between nearly equal numbers went the other way in binary64 | 43 | 26 |
| Identical stereo channels | 9 | 4 |

- **Near-equal comparisons.** The scorer has absolute values and maxima.
  Rounding can pick the other side of the kink. Forcing the high-precision
  choice brought the derivatives into agreement. Two clips in each run compared
  only the first derivative.
- **Identical channels.** The score takes the maximum over channels, so equal
  channels sit on a kink. Our direction came from the gradient, and rounding made
  it differ between the channels by at most 3.3e-16. The high-precision second
  difference then steps across the kink. Giving both channels the same direction
  restored agreement on all 13 clips.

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
committed form handles. At extreme magnitudes the remaining differences are loss
of precision near the limits of binary64, plus the NaN below.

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
- **The clips are synthetic and short,** 26 to 30 hops, on CPU only.
- **The state walks replace the scorer** with a simple function.

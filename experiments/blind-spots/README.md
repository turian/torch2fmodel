# Does the original McGill program share our blind spots?

Our scorer gives 100 to some errors that are louder than the reference: tones above 18 kHz, a constant offset, very low tones and reversed polarity ([measurements](https://github.com/turian/torch2fmodel/issues/325)). We ask whether pinned McGill `PQevalAudio` Basic v1r0 does the same on identical samples. If it does, we inherited the blind spots. If only our scorer returns 100, we have a bug.

**Status:** the McGill half has not run yet. We fixed everything below first.

## Inputs

[`replay.py`](replay.py) rebuilds 103 mono or stereo pairs from the two scripts in the issue:

- the 48 added tones and offsets, and the reference against itself
- five polarity and time-reversal pairs, and the stereo pair `[x, -x]` against `[x, x]`
- two noise levels at 17 hop positions
- the seven gradient searches for a small perturbation that lowers the score, each with one random perturbation of equal power

McGill reads WAV files, so we round every signal to PCM16 and give both programs the same samples. The issue scored unrounded predictions. We reproduce those numbers separately, before rounding.

## Prediction

1. **Every pair scores the same in both programs.** We allow 1e-9 for `ADBB`, 1e-8 for `AvgModDiff1B` and 4e-8 for the raw score, the budgets of the [Octave comparison](../octave-fuzz/README.md). We compare raw scores because clipping hides differences above 100.
2. **Every blind spot is shared.** No pair scores 100 in only one program.
3. **The gradient-search perturbations also lower McGill's score,** by the same amount.

[`predictions.json`](predictions.json) holds the sample hashes and the values we expect from McGill. The run fails if any prediction does not hold, or if any input changes.

## Controls

- The 4 kHz tone at 0.3 must score below 40 in both programs.
- For the ramped offset and the tones from 18.5 kHz at 0.3, McGill's features must differ from those of identical files. Otherwise the harness may have lost the added error.

## Our half

MEASURED on Linux x86-64 with PyTorch 2.13.0 on CPU:

- All 48 published scores reproduce to the printed two decimals. So do the polarity rows, the published hop-position values and the seven gradient searches.
- The rebuilt gradient-search witness has the PCM16 hash that the issue recorded on macOS arm64 (`736074f2f756777a`).
- Rounding to PCM16 moves the clipped score by at most 0.03 points and moves no pair across 100.

## Run it

```sh
gh workflow run mono.yml --ref BRANCH -f replay_blind_spots=true
```

Without Octave, `python experiments/blind-spots/replay.py` checks our half against the frozen values.

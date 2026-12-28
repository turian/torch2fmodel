# Does the original McGill program share our blind spots?

**Yes.** On 103 pairs of identical PCM16 samples, the original program and our scorer agree, and every input that scores 100 in one scores 100 in the other. This shows where our blind spots come from. It does not make them acceptable, and we make no claim about audibility.

Our scorer gives 100 to some errors that carry more power than the reference: tones above 18 kHz, a constant offset, very low tones and reversed polarity ([measurements](https://github.com/turian/torch2fmodel/issues/325)). We ask whether pinned McGill `PQevalAudio` Basic v1r0 does the same on identical samples. If it does, we inherited the blind spots. If only our scorer returns 100, we have a bug.

We committed the inputs, predictions and tolerances [before running McGill](https://github.com/turian/torch2fmodel/tree/16cce140cc5b8363a8576a519950187a1147b2ce/experiments/blind-spots).

## Result

MEASURED in [one GitHub Actions run](https://github.com/turian/torch2fmodel/actions/runs/51528106932) with GNU Octave 8.4.0, torch2fmodel 0.9.6 and PyTorch 2.13.0 on CPU. All three predictions below held. Both programs score 37 pairs at 100 and the other 66 below it. The largest differences are 4.44e-16 in `ADBB`, 8.53e-14 in `AvgModDiff1B` and 2.84e-14 in the raw score.

| Input | McGill raw | Our raw | Score 100 |
| --- | ---: | ---: | --- |
| Identical files | 118.530893 | 118.530893 | both |
| Tone at 18.5 kHz, 0.3 | 118.512234 | 118.512234 | both |
| Tone at 23.5 kHz, 0.3 | 118.511161 | 118.511161 | both |
| Offset, ramped, 0.3 | 113.308184 | 113.308184 | both |
| Tone at 20 Hz, 0.3 | 100.574237 | 100.574237 | both |
| Reversed polarity | 118.530893 | 118.530893 | both |
| Tone at 4 kHz, 0.3 (control) | 32.908436 | 32.908436 | neither |
| Random noise at -45 dB, 0.68 s | 117.017071 | 117.017071 | both |
| Gradient search at -45 dB, 0.68 s | 60.635588 | 60.635588 | neither |

**The gradient search transfers.** We found the perturbation with our scorer's gradients, between 100 Hz and 17 kHz. At -45 dB it lowers McGill's raw score from 118.5 for identical files to 60.6, while random noise of equal power gives 117.0. On the one-second reference, two searches at the same level give 67.0 and 67.1. McGill shares this sensitivity too.

### Was the McGill column really McGill?

- **The code path is separate.** The harness unpacks the McGill archive after checking its SHA-256 and sends file names to an `octave-cli` process. [That worker](../octave-fuzz/worker.m) calls `PQevalAudio` and returns two features. It never loads Python or our scorer, and it must report Octave 8.4.0 before the run starts.
- **The features differ in their last bits.** When we put our own scorer behind the same harness, both features matched exactly, with differences of 0. The McGill run differs by up to 4.44e-16 and 8.53e-14, as separate arithmetic should. Raw scores alone would not show this: they differed by 1.4e-14 even with our scorer on both sides, because the harness recomputes them.

The harness computes the raw score from McGill's two features with the 2020 AudioLabs formula. McGill itself does not produce a 2f score.

## Does McGill also count an early flaw less?

**Yes. We froze our numbers first, and McGill then gave the same ones.** McGill's `PQavgMOVB.m` skips
`Ndel = max (0, N500ms - Nwup)` stored frames, so `AvgModDiff1B` ignores the first 24 frames, 0.512 s, of the file. We know
that both programs apply this rule to the same frames. We had not measured what it does to a flaw.

We put the same three flaws, each 0.4 s long, at 0.05 to 0.45 s and at 0.55 to 0.95 s of the one-second reference.
Then we repeat all six after 24,576 zeros in front of both files, which use up the skip.

| Input | Our `ADBB` | Our `AvgModDiff1B` | Our raw | McGill `AvgModDiff1B` | McGill raw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noise at -15 dB, early | 2.4837 | 0.0455 | 51.0686 | 0.0455 | 51.0686 |
| Noise at -15 dB, late | 2.4570 | 25.6230 | 35.6345 | 25.6230 | 35.6345 |
| 20 Hz flutter, early | 1.6368 | 0.0078 | 74.0938 | 0.0078 | 74.0938 |
| 20 Hz flutter, late | 1.5044 | 48.0404 | 54.9996 | 48.0404 | 54.9996 |
| Drop of 20 dB, early | 3.1807 | 0.0366 | 32.1573 | 0.0366 | 32.1573 |
| Drop of 20 dB, late | 3.1765 | 74.3006 | 5.8830 | 74.3006 | 5.8830 |
| Noise after a lead-in, early | 2.4824 | 11.7151 | 42.1272 | 11.7151 | 42.1272 |
| Noise after a lead-in, late | 2.4570 | 12.2108 | 42.5021 | 12.2108 | 42.5021 |
| Flutter after a lead-in, early | 1.6358 | 22.0086 | 59.4876 | 22.0086 | 59.4876 |
| Flutter after a lead-in, late | 1.5044 | 22.8939 | 62.6522 | 22.8939 | 62.6522 |
| Drop after a lead-in, early | 3.1794 | 36.1738 | 12.3960 | 36.1738 | 12.3960 |
| Drop after a lead-in, late | 3.1765 | 35.4083 | 12.6993 | 35.4083 | 12.6993 |

- **An early flaw leaves `AvgModDiff1B` almost at 0,** its value for identical files. The rest is a trace that the smoothing
  over time carries past the skip. The same flaw later gives 26 to 74.
- **`ADBB` sees both.** It differs by at most 0.14 between the two places.
- **A silent lead-in evens them out,** to within 3.2 points of raw score. It also changes the score, so it is no longer McGill's score for
  the original file.

On these 12 pairs McGill's raw score differs from ours by at most 2.9e-14. MEASURED on Linux x86-64 with PyTorch 2.13.0 on CPU,
in [one run](https://github.com/turian/torch2fmodel/actions/runs/52212905792).

## Inputs

[`replay.py`](replay.py) rebuilds 115 mono or stereo pairs. Twelve are the early and late flaws above. The other 103
come from the two scripts in the issue. The first recorded run covers only those, and the later one covers all 115:

- the 48 added tones and offsets, and the reference against itself
- five polarity and time-reversal pairs, and the stereo pair `[x, -x]` against `[x, x]`
- two noise levels at 17 hop positions
- the seven gradient searches for a small perturbation that lowers the score, each with one random perturbation of equal power

McGill reads WAV files, so we round every signal to PCM16 and give both programs the same samples. The issue scored unrounded predictions. We reproduce those numbers separately, before rounding.

## Prediction

1. **Every pair scores the same in both programs.** We allow 1e-9 for `ADBB`, 1e-8 for `AvgModDiff1B` and 4e-8 for the raw score, the budgets of the [Octave comparison](../octave-fuzz/README.md). We compare raw scores because clipping hides differences above 100.
2. **Every blind spot is shared.** No pair scores 100 in only one program.
3. **The gradient-search perturbations also lower McGill's score,** by the same amount.

[`predictions.json`](predictions.json) holds the sample hashes and the values we expected from McGill. The run fails if the two programs disagree beyond the tolerances, if only one of them scores a pair at 100, or if an input changes.

**The gradient searches are an exception.** Each takes 200 floating-point steps, so its samples may differ on another CPU. If they do, the run prints a message and still passes. It also does not check that a search lowered the score, so a search that found nothing would pass. In the recorded run no input changed, and the searches lowered both scores as the table shows.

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
gh workflow run mono.yml --ref main -f replay_blind_spots=true
```

Without Octave, `python experiments/blind-spots/replay.py` checks our half against the frozen values.

## Limits

We used synthetic signals derived from one reference, about one second long or shorter. Other references and levels can move the edges. We ran McGill twice, on CPU: first on 103 pairs, then on all 115.

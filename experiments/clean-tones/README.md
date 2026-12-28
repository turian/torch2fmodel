# Can 2f's gradient tune a sine tone?

A training loss should tell a model which way to move. We asked whether the
2f-model's gradient does so for the simplest case, one sine tone compared with
another. It does not: its pitch direction was right in 50% of 1,000 random
pairs, the same as guessing. The gradient is the correct local derivative. The
score itself is jagged. It does rank nearby pitches well over wider steps.

The question and the method come from Joseph Turian and Max Henry,
[*I'm Sorry for Your Loss: Spectrally-Based Audio Distances Are Bad at Pitch*](https://arxiv.org/abs/2012.04572)
(ICBINB workshop at NeurIPS 2020). They found that many common audio distances
have the same weakness.

## Method

We follow their section 3.3. Each trial draws a target tone and a predicted
tone, with frequencies log-uniform over 30–4,000 Hz, levels uniform over 25 dB
and random phases. For 2f and Zimtohrli, "dB" follows the paper's equation 4, 25
log₁₀ of the amplitude, so 25 dB is 20 dB in the usual convention. We then ask
whether each measure points from the prediction toward the target:

- **Gradient:** does the derivative along pitch or level have the right sign?
- **Fine and coarse steps:** is the prediction closer than a tone moved 30 or
  600 cents, or 2 or 10 dB, further away?

Guessing gives 0.50. With 1,000 trials the 95% interval is at most ±0.031.

## Does our version of the test reproduce the paper?

Yes, for the spectrogram and multi-scale spectrogram (MSS), with the settings of
its original code. We wrote our own test from those settings.

- **Two differ from the paper.** The code squares the spectrograms, where the
  paper describes magnitudes (section 4.1 and Table 2). It computes levels as 20
  log₁₀ of the amplitude, where equation 4 prints 25.
- **The paper does not state the others.** The code uses 2.5-second clips without
  padding or window scaling, computes in 32 bits, and draws new random phases for
  each of the two comparisons in a trial.

Before running it, we required all 12 accuracies to lie within 0.044 of the
published ones, the worst-case 95% limit for the difference between two runs of
1,000 trials. The largest gap was 0.041. The other rows each change the settings named.

| Distance | Pitch, gradient | 30 cents | 600 cents | Level, gradient | 2 dB | 10 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MSS, published | 0.771 | 0.905 | 0.978 | 0.550 | 0.530 | 0.531 |
| **MSS, original settings** | 0.780 | 0.912 | 0.977 | 0.547 | 0.570 | 0.545 |
| MSS, mirrored edges | 0.539 | 0.838 | 0.969 | 0.547 | 0.570 | 0.545 |
| MSS, magnitudes instead of squares | 0.575 | 0.744 | 0.912 | 0.593 | 0.607 | 0.602 |
| Spectrogram, published | 0.617 | 0.574 | 0.695 | 0.535 | 0.518 | 0.514 |
| **Spectrogram, original settings** | 0.593 | 0.554 | 0.736 | 0.537 | 0.559 | 0.537 |
| Spectrogram, 64-bit | 0.604 | 0.623 | 0.878 | 0.537 | 0.559 | 0.537 |
| Spectrogram, 64-bit and same phases | 0.604 | 0.655 | 0.951 | 0.537 | 0.559 | 0.537 |

- **Rounding hides pitch information in the single spectrogram.** At 600 cents,
  64-bit arithmetic raised its accuracy from 0.736 to 0.878. Reusing the same
  phases for both distances raised it further, but only in 64 bits. MSS changed
  by at most 0.022.
- **Edge handling alone can hide a pitch gradient.** `torch.stft` mirrors the
  clip at its ends by default (`center=True`). That lowered the MSS gradient
  from 0.780 to 0.539.
- **Squaring matters for MSS.** With the magnitudes the paper describes, its pitch
  gradient fell to 0.575, so that definition does not reproduce the published row.

One-second clips changed no accuracy by more than 0.036.

## What do 2f and Zimtohrli know about pitch and level?

| Distance | Pitch, gradient | 30 cents | 600 cents | Level, gradient | 2 dB | 10 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2f | 0.502 | 0.550 | 0.698 | 0.483 | 0.532 | 0.551 |
| 2f modulation difference | 0.505 | 0.513 | 0.605 | 0.650 | 0.678 | 0.737 |
| 2f distortion | 0.480 | 0.585 | 0.657 | 0.478 | 0.539 | 0.558 |
| 2f, truncation passed through | 0.503 | | | 0.529 | | |
| Zimtohrli | 0.500 | 0.585 | 0.668 | 0.545 | 0.559 | 0.597 |

- **Neither gradient knows pitch.** Both score at chance.
- **The scores know more.** Accuracy rises to about 0.70 for 2f and 0.67 for
  Zimtohrli over a 600-cent step. Pairs within an octave supply about two-thirds
  of the 2f gain over guessing and three-quarters of the Zimtohrli gain.
- **2f loses some of its own level information.** The modulation difference
  points the right way in 65% of trials. The complete score does not.
- **Passing gradients through truncation does not help pitch.**
  [That training aid](https://github.com/turian/torch2fmodel/issues/550) stays
  at chance here. It does raise distortion alone from 0.456 to 0.631 within an
  octave, but the complete score does not follow.

### Does it matter how far apart the tones are?

Yes, for the score. We did not plan this split. We added it after an earlier
test on pairs within an octave looked much better than the table above. Of the
1,000 pairs, 287 lie within an octave, where the 95% interval is at most ±0.058.

| Pitch direction | Gradient | 30 cents | 600 cents |
| --- | ---: | ---: | ---: |
| 2f, within an octave | 0.488 | 0.669 | 0.972 |
| 2f, further apart | 0.508 | 0.502 | 0.588 |
| 2f, within an octave at equal level | 0.460 | 0.777 | 1.000 |
| Zimtohrli, within an octave | 0.519 | 0.704 | 0.958 |
| Zimtohrli, further apart | 0.492 | 0.537 | 0.551 |
| Zimtohrli, within an octave at equal level | 0.533 | 0.753 | 0.955 |

Both scores rank nearby pitches well over a wide step and say little about
distant ones. **The gradient stays at chance even nearby.** For 2f, most of the
nearby information comes from distortion, which was right in 0.833 of pairs at
30 cents against 0.596 for modulation. Distortion truncates level differences
and applies a detection threshold, so it moves in steps that a derivative
cannot see. Equal levels help within an octave. Over all pairs they change
little (0.581 and 0.709 for 2f).

## Why does the 2f gradient jump on clean tones?

Noise smaller than one 16-bit step can turn the whole waveform gradient in an
[unrelated direction](https://github.com/turian/torch2fmodel/issues/552). We
traced this in the modulation feature on six clean signals: sine tones at 440,
751, 997 and 1,000 Hz, a 220 Hz tone with eight harmonics, and a 440 Hz tone
with vibrato. Each is compared with a copy at half its amplitude, with three
noise seeds. We report the cosine between that feature's gradient before and
after adding noise. One means the direction is unchanged.

The waveform gradient is a product of two parts. One is the feature's
sensitivity to the excitation in each band and frame. The other carries that
sensitivity back to the samples. We moved one part to the noisy point and left
the other at the clean one.

| Signal, noise 10⁻⁵ | Released gradient | Only the sensitivity moves | Only the path to the samples moves | Both signs held | Signs held and slope limited |
| --- | ---: | ---: | ---: | ---: | ---: |
| 440 Hz | -0.06 to 0.10 | -0.03 to 0.23 | 0.33 to 0.43 | 0.33 to 0.43 | 0.73 to 0.75 |
| 751 Hz | -0.11 to 0.09 | -0.16 to 0.22 | 0.36 to 0.43 | 0.36 to 0.43 | 0.74 to 0.79 |
| 997 Hz | -0.19 to 0.03 | -0.56 to -0.01 | 0.39 to 0.41 | 0.39 to 0.41 | 0.73 to 0.79 |
| 1,000 Hz | -0.06 to 0.07 | -0.33 to 0.52 | 0.10 to 0.14 | 0.10 to 0.14 | 0.66 to 0.69 |
| Harmonics | -0.18 to -0.08 | -0.40 to -0.05 | 0.34 to 0.45 | 0.34 to 0.45 | 0.99 |
| Vibrato | 0.14 to 0.18 | 0.27 to 0.51 | 0.35 to 0.43 | 0.35 to 0.43 | 0.84 to 0.87 |

At noise of 10⁻⁷, only 440 and 1,000 Hz changed direction (cosines -0.19 to
0.51). Moving only the sensitivity reproduced those cosines, moving only the
path left 1.00, and holding both signs restored 1.00.

- **Sign flips account for the whole change in sensitivity that matters.** The
  feature takes two absolute values, one across frames and one between the two
  signals. With both signs held, the cosines equal those from moving only the
  path to the samples, to the two digits we print. Holding either sign alone did
  not restore the direction for 440 or 1,000 Hz at 10⁻⁷, or for any signal at
  10⁻⁵.
- **The rest at 10⁻⁵ is the squaring of the spectrum.** Moving the path at the
  FFT power and at the excitation gave the same cosines, so band grouping and
  spreading add nothing visible. The derivative of a bin's power is
  proportional to the bin itself. We infer that noise changes the phase and size
  of weak bins, and the gradient changes with them. We did not identify those bins.
- **A steep slope makes both matter.** The feature raises band energy to the
  power 0.3, which is steepest in quieter bands. A floor of 10,000 internal
  power units limits that slope and reaches well beyond nearly empty bands. With
  both signs held at 10⁻⁵, floors of 1 and 100 moved the four sines by less than
  0.1 and vibrato by at most 0.02. A floor of 100 did raise harmonics, from 0.34
  to 0.45 without a floor to 0.73 to 0.74. A floor changes the gradient and is
  only a diagnostic.

The slopes that matter for a tone are steadier. For the complete raw score at
10⁻⁵, the pitch and phase slopes moved by less than 3%. Gain moved by 5 to 38%
for the sine tones and harmonics, and by less than 2% with vibrato. Here a phase
step is a small time shift of the whole signal, and a pitch step stretches time,
so with vibrato it also changes the vibrato rate. Most of the
scrambled gradient lies in directions that barely affect the signal.

This is an answer for 2f on these signals to a question the paper leaves open,
why the search space is "apparently bumpy at very fine resolutions".

## What should a user do?

- Use 2f and Zimtohrli to score audio. Do not expect either gradient to teach a
  model pitch. Pair it with a loss that handles pitch.
- We keep the released 2f gradient. Smoothing it would misstate the score, and
  passing gradients through truncation did not recover pitch.

## Limits

- We tested stationary sine tones only. We have since
  [tested real recordings](https://github.com/turian/torchzimtohrli/blob/main/experiments/real-audio/README.md).
  There the gradients pointed back toward the right pitch 61% of the time for 2f
  and 87% for Zimtohrli, where guessing gives 50%, but the two tests differ in
  signal, range and tempo.
- We ran no optimizer, so we have not measured any effect on training.
- In the pitch and level tests, 2f clips last one second. Zimtohrli clips
  last about a third of a second, because its gradients stop at 16,384 samples.
- For 2f and Zimtohrli, we lower levels by 10 dB so that the largest step does
  not clip. The original code instead redraws such trials.
- The 2f and Zimtohrli tests do not use the original code's settings. They keep
  the printed level formula, run at 48 kHz and reuse the same phases within a
  trial. They are separate code, so the match above does not check them. The 2f
  test runs in 64 bits, so we have not measured whether 32-bit rounding hides its
  pitch information too.
- We measured CPU only, and the causes of the jumps on six synthetic signals.

## Run it again

On a warm Python devbox, `make clean-tones` runs everything in about 20 minutes.
Save its output to `FILE`, then print the tables:

```sh
python3 experiments/clean-tones/paper.py total FILE
python3 experiments/clean-tones/orientation.py total FILE
```

[`paper.py`](paper.py) tests the paper's settings,
[`orientation.py`](orientation.py) tests the two scorers, and
[`signs.py`](signs.py) holds signs fixed, limits slopes and splits the change by
stage; `make clean-tone-signs` runs it alone in under a minute. The pitch and
level tables come from commit
[`5a256a8`](https://github.com/turian/torch2fmodel/commit/5a256a8b4f1d749c322c979faa2ab919ab0f3bca)
with Torch 2.13.0 and torchzimtohrli 0.9.5. The results on why the gradient jumps
come from commit [`1e22c53`](https://github.com/turian/torch2fmodel/commit/1e22c53d3c084c4ea10a4acb398564d91e6e3a3e) with Torch 2.13.0.

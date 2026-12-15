# What the 2f-model computes

Two implementations can reproduce every published score and still disagree
about which samples matter. We found such a case using two stereo channels
and a single delayed onset. It explains why our verification starts with the
waveform and checks intermediate decisions before the final score.

We study the April 2020 AudioLabs calibration and the computations that produce
its two PEAQ Basic inputs. We make three distinct comparisons.

| Question | Evidence |
| --- | --- |
| Does the code reproduce the historical implementation? | We compare against pinned McGill PQevalAudio Basic v1r0 under GNU Octave, including the two unrounded features. |
| Does a rule follow the publications? | We state our [reading of the relevant clauses](../research/publications-only/spec.md) and give inputs that distinguish alternative readings. |
| Does a predicted quality difference matter to listeners? | We examine [listening tests by task and material](../research/listening-evidence.md). A numerical match alone cannot answer this. |

## From a waveform to two features

We take aligned 48 kHz mono or stereo waveforms. The reference uses decoded
signed PCM16. The test uses the same scale and can have fractional amplitudes.
The reference determines which intervals we analyze in both signals.

1. We search for active reference windows and schedule 2,048-sample FFT reads
   at a 1,024-sample hop. A final read can extend past the physical recording.
2. We calibrate a symmetric Hann window, compute power and apply the outer-
   and middle-ear weighting. We group the spectrum into 109 critical bands
   and add internal noise before spreading energy across bands and time.
3. We compare modulation histories and pool detection evidence. The two paths
   have different stereo and temporal reductions.
4. We combine the unrounded features and clip only the reported score.

**Stereo pooling depends on the feature.** AvgModDiff1 uses a weighted temporal average per channel followed by the channel mean. ADB takes the larger channel value for detection probability and for detection steps independently within each frequency band, then combines bands. We assign band probabilities (0.4, 0) to the left and (0, 0.4) to the right. Each ear alone gives 0.4, but the binaural probability is 1 − 0.6² = 0.64, above the strict 0.5 distorted-frame gate. This distinguishes the rule from averaging two mono scores. [BS.1387-1, §§4.7–4.7.2, eqs. 79–82](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=63) · [Temporal and channel averaging, §§5.2–5.3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=66)

### Calibration

Let `m` denote AvgModDiff1B and `a` denote ADBB. The
[AudioLabs material](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS)
defines the score we implement.

~~~text
raw = 56.1345 / (1 + (0.0282 * m + 0.8628)^2) - 27.1451 * a + 86.3515
score = min(100, max(0, raw))
~~~

Clipping loses information. For example, a reference with no retained frames
gives two zero features. Its raw score exceeds 100, so the reported score is
100 even if the test contains an audible signal. We therefore inspect frame
counts, both features and the raw value before interpreting a ceiling score.

## Why matching the published examples is insufficient

We check 182 ordered pairs from SASSEC. They share 14 references. For 168
interior scores we allow an absolute difference of 0.0005, inclusive, from
the published three-decimal target. The remaining 14 identities must clip to
exactly 100. These criteria detect many implementation differences, but
saturation, rounding and cancellation between the two features can hide others.

### Different starts on the same recording

A test outside SASSEC supplies 32,768 stereo sample frames. The left channel stays at PCM16 level 400. The right stays at zero for 4,096 samples and then steps to 400. On the same WAV (SHA-256 `4d0788eb20bffdc24eec9ec121f85c4ff632f629a05a2b56f6604771d6e83e13`), the pinned audioeval-rs boundary functions returned **[4092, 32767]**. Both the McGill audioread fork’s boundary finder on GNU Octave and the released McGill AFsp C program reported **[0, 32767]**. With the shared 1,024-sample hop those starts select frames **3** and **0**. This test measures boundary selection only. The effect on a final score depends on the degraded signal and the per-frame features. [Rust diagnostic](../experiments/six-pairs/results/sassec-182-79007e9.jsonl) · [McGill MATLAB diagnostic on Octave](../experiments/six-pairs/results/boundary-2c07c1c.jsonl) · [McGill C diagnostic](../experiments/six-pairs/results/native-retry-ef65456.jsonl)

The source explains the difference. The audioeval-rs code finds the first qualifying five-sample window separately over each complete channel, then takes the later of those starts. McGill’s MATLAB routine searches 2,048-sample blocks, accepts the first block containing any active channel, then takes the later qualifying start *within that block*. The right channel's delayed onset falls in a later block, so MATLAB's original code does not consult it for the starting position. We preserve the block search and keep this fixture as well as the real-file comparisons. [Rust search](https://github.com/valadaptive/audioeval-rs/blob/bc70c427edd30b88ae4ff166aed37781fc072e0b/crates/2f/src/lib.rs#L651-L674) · [McGill MATLAB routine](https://github.com/jholfelt/PEAQ/blob/362996fd5041c6bfdf9a5d31d5d137d9ce29d512/PQevalAudio/Misc/PQdataBoundary.m)

The independent [publication reading](../research/publications-only/frame-policy.md)
chooses the earliest qualifying channel. McGill uses the later qualifying
channel start within the first active search block. A whole-file maximum
is a third rule. On the staggered example the first two return sample zero
and the third returns 4,092. In the [structured comparison](../research/next-port-and-fuzzing.md#implementation-and-verification),
we also find cases with identical sample endpoints but different retained frames.

### History before the first retained frame

An ear-model update and an observation used in a feature average serve
different purposes. In a 65,536-sample synthetic example only the first
1,024 test samples differ. Frame zero updates memory, but feature reduction
starts at frame one. This yields a score near 57.233. Starting at frame one
with zero state would hide the disturbance. Including frame zero in the
reduction while preserving the original state and clock instead lowers the
score by about 15.94 points. [Controlled preroll experiment](../experiments/first-slice/mcgill/README.md)

### A padded final observation

The Algo7 drums recording ends after 1,790 physical samples of its last FFT
window. McGill supplies the remaining 258 samples as zeros. Dropping that
one observation while retaining filter history changes the score by about
0.722. The [cross-implementation comparison](../research/implementation-comparison.md)
shows how this explains a numerical pattern and where the causal claim stops.

### Three historical frequency boundaries

The McGill table contains two gaps and an overlap relative to the printed
band edges. Replacing all three with the printed values changes the score on
each of the five nonidentity calibration pairs. We keep the historical
geometry for replication. The [basis tests](../experiments/first-slice/excitation/README.md)
check each of the 111,725 bin-to-band coefficients, and the
[waveform intervention](../experiments/band-edge-impact/README.md) measures
the downstream changes.

## Which source decides a disagreement?

- **Historical ITU-R BS.1387-1 (November 2001), Annex 2 §5.2.4.4.** If data-boundary rejection is applied, scan the **reference** for the first qualifying location from each end. Five consecutive magnitudes in at least one channel must sum to more than 200 on the PCM16 scale. Discard frames entirely outside the interval. Section 5.3 gives the usual channel mean after time averaging. Detection is an explicit exception: equations (79) and (80) use the larger left/right probability and distortion step count **independently in each band**. This gives us primary evidence external to the code. The 2023 revision also contains the any-channel clause. Its publication postdates the 2020 calibration. [2001 boundary and default channel rule](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S!!PDF-E.pdf#page=67) · [2001 binaural equations](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S!!PDF-E.pdf#page=63) · [2023 revision](https://www.itu.int/rec/R-REC-BS.1387/en)
- **McGill’s interpretation.** Peter Kabal, *An Examination and Interpretation of ITU-R BS.1387: Perceptual Evaluation of Audio Quality*, McGill University, version 2, **8 December 2003**. Section 5.1, printed pp. 31–32, interprets the start as the beginning of the first qualifying window and the end as the last sample in the last qualifying window. It describes retaining the overlapping frames that contain these limits. Sections 6.8–6.9 discuss alternative alignments, finite-file handling and the relationship of pre-boundary frames to filter memory and delay. These unresolved questions deserve named choices and fixtures. [Kabal §5.1](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=36) · [Kabal §§6.8–6.9](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=62)
- **The 2f paper and calibration answer a different question.** Thorsten Kastner and Jürgen Herre introduced the two-feature quality model at WASPAA 2019. In 2020 AudioLabs published new coefficients optimized for McGill's feature values. That is why reproducing the published score and discovering a defect in McGill can both be legitimate outcomes. A change in features may require a different calibration. [2019 publication](https://cris.fau.de/publications/265169241/) · [2020 supplement](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)

**Where different publications give different answers.** The December 1998 edition restricted boundary rejection to §§4.4–4.6 and 4.8. AvgModDiff1 (§4.2) and ADB (§4.7) are both outside that list. The November 2001 edition removed the restriction. Kabal interpreted the revised criterion as covering all model output variables. The May 2023 revision retains the reference-driven, any-channel wording and postdates the AudioLabs calibration. The April 2020 supplement fits coefficients to McGill and supplies no new frame rule. A genuine later variant is Torcoli et al.’s 2021 dialogue-remixing study. They **disabled boundary rejection** to retain test-signal leakage when the target reference is silent, and reported that doing so preserved their earlier results on active references. None of these sources prescribes taking the later channel onset in the first active block. [1998 edition, §5.2.4.4, p. 59](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-0-199812-S%21%21PDF-E.pdf#page=59) · [2001 edition, p. 67](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=67) · [2023 edition](https://www.itu.int/rec/R-REC-BS.1387-2-202305-we/en) · [April 2020 calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams) · [Dialogue adaptation, §2.1](https://arxiv.org/pdf/2107.10151#page=2)

**Which decisions still need a named convention?** Kabal discusses both a file-origin grid and half-frame preroll, as well as multiple ways of constructing a zero-padded tail. At 3,073 samples, a file-origin grid produces two complete frames, three with more than half a frame of real input, or four with at least one real sample, before content gating. AvgModDiff1 also excludes the first half-second from its average. Under Kabal’s ceiling convention this is 24 hops. If the first eligible frame is 30, counting from file origin allows accumulation at 30, while restarting the clock there delays it to 54. The origin of that clock and the filter state carried into the first scored frame are separate choices. ADB has its own distorted-frame gate. These counts are pencil-and-paper predictions for new tests. A useful next experiment is to change only the early test-channel signal, trace both features under each start, and vary initial filter state separately. [Kabal v2, §§6.8–6.9, printed pp. 58–60](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=63) · [Kabal v2, §5.2.1, eq. 76](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=37)

For historical replication, the pinned executable decides. For a claim about
a publication, we identify the edition, clause and interpretation. Where the
text leaves a choice open we state our convention and supply a distinguishing
example. We reserve a claim of an implementation defect for a contradiction
of the implementation’s own contract.

## How we compare the computations

We start with matching decoded PCM hashes, then compare sample bounds, read
addresses, padding, state updates, retained frame order and discrete decisions.
For the six development pairs we can compare **2,748 retained rows** with
full-precision McGill observations. We compare both feature values and both
scores independently across the full corpus. The [verification guide](verification.md)
gives the numerical budgets, controls and scope for each check.

### Selection of the six development pairs

These six rows were selected from the published CSV before running a reference scorer. The reference for each row is the file of the same basename under `Signals/orig/`. The five interior cases cover the lowest and highest published nonidentity scores, two intermediate values, and the largest Seabass discrepancy. A clipped identity checks the overall path but provides little information about intermediate values. [Published reference CSV](https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/ReferenceNumbers.csv.zip)

| Test WAV relative to Signals | Published score |
| --- | ---: |
| `Algo14/wdrums_inst_sim_1.wav` | 0.533 |
| `Algo9/wdrums_inst_sim_3.wav` | 21.413 |
| `Algo2/female_inst_sim_4.wav` | 34.550 |
| `Algo7/wdrums_inst_sim_3.wav` | 63.714 |
| `Algo8/nodrums_inst_sim_3.wav` | 89.367 |
| `orig/female_inst_sim_1.wav` | 100.000 |

### How we recover the unrounded values

**The original McGill scoring source passed all six pairs under Octave.** We supplied its legacy WAV calls through `audioinfo` and `audioread` and added two case-sensitive filename aliases. The original entry point, feature calculations and reducer were unedited. After the program returned, we replayed its own reducer on the saved global precursors using its original warm-up count. Both full-precision MOVs matched its original printed output at the original precision for every pair. The full-precision results, raw scores and clipped scores also equaled those from the published audioread fork on all six. The native retry then repeated the audioread fork on two files before its one-hour deadline. The exported JSONL includes the six completed original-source rows and the two partial repeat rows. The independent first run of the fork supplies its full six. [Native run](../experiments/six-pairs/results/native-retry-ef65456.jsonl) · [Reducer replay and checks](../experiments/six-pairs/mcgill_compat.m) · [PCM16 reader adapter](../experiments/six-pairs/wavread.m)

### Where the gradients are informative

- **Inside a fixed branch**, the waveform path can backprop through most FFT, power, auditory smoothing, weighted averaging and rational head computations, assuming tensors stay connected. Absolute values and maxima have kinks with framework-specific local conventions. ADB can have gradients through its disturbance step denominator `s` when the masks and integer steps stay fixed.
- **The switches carry no useful ordinary derivative** through the boolean inclusion predicate, integer truncation or data-dependent boundary indices. The count is constant locally. The selected output can jump as the threshold changes. With a fixed clean reference, the reference-only boundary is constant with respect to the test waveform, but still affects what the loss sees. The clamp makes the gradient zero on the whole outside range. For example, at ADBB = 0 the formula saturates at 100 from m = 0 through approximately 31.96924. This plateau remains even if all software-level gradient failures are fixed. Converting to PCM integers or going through NumPy also severs the connection.
- **MEASURED, isolated reducer example.** Using a single injected frame with `Q=10` and a fixed modulation MOV `m=10`, a frame at `P=0.5` is excluded, so ADB=0 and the clipped score is 100. At the immediate binary64 successor of 0.5 the frame is included and ADB=1, so the score is about **83.5011**. This is a test of the branch and score math, with no waveform claim about how often such a frame occurs. Stable finite gradients on either side cannot describe that jump. [McGill source](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) · [PyTorch autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- **Careful masking matters even for local gradients.** Avoid calculating an invalid logarithm or denominator and relying on `where` to hide it later. Invalid intermediates can produce non-finite gradients on an inactive branch. Design branching with valid operands and test exact outputs. Keep finite-difference and `gradcheck` cases away from kinks, then deliberately probe the kinks with one-sided tests and track gradient-zero/non-finite rates.

We use directional finite differences where the branch choices are stable and
a deliberate detachment to check that the gradient test detects a broken
connection. A different subgradient near an absolute-value tie can coexist
with a matching forward score. We have no general guarantee that optimizing
this objective improves listener ratings.

## What the proofs add

We connect selected integer and search operations in our Rust code to
independent predicates in Lean. The statements distinguish the historical
forward rule from the publication-based scan. They do not extend automatically
to PyTorch kernels, other Rust projects, or the complete PEAQ model.
[Proof scope and assumptions](../formal-methods-trials.md)

**Why the complete-block hypothesis matters.** We conjecture that appending samples preserves the onset when the earliest active block is complete. The existing theorem concerns fixed block summaries. Extending it to the PCM scanner requires a separate proof. Consider an eight-sample stereo prefix with a 400-count PCM16 impulse at sample 0 on the left and silence on the right. Its first qualifying window starts at 0. Append one sample with a 400-count impulse on the right and zero on the left. The new right-hand window starts at 4. McGill takes the larger channel start in the first active block, so the predicted selected sample moves from 0 to 4. Both samples still map to frame 0 at a 1,024-sample hop. The original McGill helper confirmed both predicted intervals, [0, 4] and [4, 8], under Octave 8.4.0. [Short-prefix measurements](../experiments/first-slice/mcgill/README.md) The separate, longer staggered fixture already produced the measured frame-0 versus frame-3 discrepancy. The short example distinguishes a valid mathematical claim about immutable block summaries from a false claim about arbitrary waveform prefixes. [McGill rule](https://github.com/jholfelt/PEAQ/blob/362996fd5041c6bfdf9a5d31d5d137d9ce29d512/PQevalAudio/Misc/PQdataBoundary.m) · [Measured long fixture](#different-starts-on-the-same-recording)

## Interpreting the results

**What listeners rated.** BAQ lets listeners penalize any audible deviation from a target, including interference, artifacts and coloration. 2f can evaluate changes to a known reference stem. It cannot identify intelligibility, speaker or instrument identity, the cleanliness of a new performance, production aesthetics, or the quality of a remix directly from that score. When the desired comparison forgives any residual interferer, the published `SI-SA2f` uses a different reference built from BSSEval decomposition. Even that study found artifacts-only judgments appreciably harder than overall BAQ. Score calibration depends on what the listening instructions asked. [Torcoli et al., Sections II-M, V and VI](https://arxiv.org/pdf/2110.11438)

We use separate evidence for numerical agreement and perceptual validity.
The [listening-study guide](../research/listening-evidence.md) covers music,
speech, coding, separation, stereo impairments and learned alternatives.
The [project guide](omnibus.md) links the reference data, source
comparisons, measurement code and formal statements.

The [complete source bibliography and comparison data](https://github.com/turian-2027/2f-model/blob/8cc7ebf8492bcc21d8666a0f827bbbcfbb6be525/2f-model-research.md)
preserve the underlying measurements and references for this synthesis.

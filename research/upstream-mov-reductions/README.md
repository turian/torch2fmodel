# Upstream reductions for AvgModDiff1B and ADBB

On all six synthetic reducer fixtures, the pinned McGill MATLAB implementation and its separately authored PyEvalAudio port produced the same feature values. For each engine, **6/6** observations matched the Kabal profile and **5/6** matched the alternative all-retained-frame reading of the 2001 ITU text. The sole distinction was whether an undetected frame contributed its positive step count to ADB. For stereo modulation, unequal channel weight totals still gave each channel equal influence.

| Preregistered case | McGill | PyEvalAudio | What the MOV reveals on this input |
| --- | ---: | ---: | --- |
| Modulation: unequal channel weight totals (`M1`) | 5.0 | 5.0 | Different channel weight totals yield 5. Pooling first would yield 7.4. |
| Modulation: uneven within-channel weights (`M2`) | 5.5 | 5.5 | The within-channel temporal weighting yields 5.5. Equal frame weights would yield 6. |
| ADB: exact probability tie (0.5) (`A1`) | 0.3010299956639812 | 0.3010299956639812 | The exact probability tie contributes no detected block under the two tested alternatives. |
| ADB: zero detected blocks (`A2`) | 0.0 | 0.0 | With no detected blocks, positive steps still yield 0. |
| ADB: undetected frame with positive step (`A3`) | 0.3010299956639812 | 0.3010299956639812 | An undetected frame with one step leaves the MOV at log₁₀(2). The all-retained-frame reading predicts 0.47712125471966244. |
| ADB: detected frame with zero steps (`A4`) | -0.5 | -0.5 | A detected frame with zero steps returns −0.5. |

Each case carries its frozen key from [fixtures.json](fixtures.json) and the measurement log. Each cell is an observed final feature value. The fixtures and predictions were committed before inspecting either reducer. The tolerance was absolute error ≤10⁻⁶. Only the undetected-frame-with-step case gives different numerical predictions under the two published readings. [Frozen fixtures, commit 17a048c](https://github.com/turian-2027/2f-model/blob/17a048cb15c38c65f4870c7d1b2c48bc9f37e906/research/upstream-mov-reductions/preregistration.md) · [Blacksmith job and measurement log](https://github.com/turian-2027/2f-model/actions/runs/49244939955/job/151500376501)

## Where the fixtures enter

**McGill PQevalAudio v1r0.** Octave calls the unchanged `PQavgMOVB` with the same precursor fields its production driver uses. `MDiff.Mt1B` and `MDiff.Wt` enter as channel-by-frame arrays. `PD.Pc` and `PD.Qc` contain the already-combined per-frame probability and step count. The adapter prepends 24 zero frames and sets the warmup argument to zero. McGill applies its usual modulation delay. The zero probability and step count on those leading frames also make them neutral for ADB. Other, unrelated MOV fields receive finite filler inputs. We read entries 7 and 5 (one-based) of the returned MOV vector. The original archive SHA-256 is `3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`. [McGill release](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) · [Octave adapter](mcgill.m)

**PyEvalAudio.** This separately authored Python reimplementation explicitly credits McGill as its source, so agreement is evidence across languages within one lineage. Its methods combine frame-feature generation with reduction. At two unique locations in the digest-checked module, the adapter inserts assignments to feed the fixtures to the original consuming statements. `compute_modulationChanges` receives `Mdiff1bTilde` and `W1B` shaped as two channels × one × two eligible frames. Four carrier frames let its sibling windowed MOV run. `detectionProbability` receives `Pb` and `Qb` immediately before its threshold/count operation. The assignments only replace those operands. Python returns the original `MAdiff1B` or `ADB_B`. The adapter performs no target arithmetic. Git commit `f6850b207a15d5722ae988b1eb169e2f8a7ba68e`, `MOVs.py` SHA-256 `df44b895f31f395df7ab26b355a78bc3913a9c51c0359eafb8bf6a441ca94b1b`. [Upstream source](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/Installation/PyEvalAudio/MOVs.py) · [Upstream lineage](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/readme.md) · [Python adapter and measurement](measure.py)

## Which ADB result belongs in a port?

Kabal explicitly limits the step sum to frames with detection probability above 0.5. The 2001 ITU text counts detected frames with the same strict predicate, then instructs the reader to sum steps over valid frames. Treating all retained frames as valid yields log₁₀(3) on the undetected-frame-with-step fixture. Treating only detected frames as valid yields log₁₀(2). For a McGill-compatible port, use the behavior observed on that fixture. The measurement identifies that implementation’s profile. The wording of the ITU recommendation remains a separate question. [Kabal §5.6.1, eqs. 131–132](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=49) · [ITU-R BS.1387-1 (2001), Annex 2 §4.7.2](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=64)

**MEASURED on PCM.** We found a frame that distinguishes the two numerator
readings in the [McGill v1r0 trace](../../experiments/first-slice/results/mcgill-trace-49228900211.json)
(`sustained.historical`, retained frames 1–63). Absolute frame 6 has
`Pc = 0.03509891994944325 ≤ 0.5` and `Qc = 0.42118787961839865 > 0`.
We keep the five detected frames in the denominator and recompute the
numerator over all retained frames. This raises `ADBB` from `2.25816465`
to `2.25836650` and lowers both the raw and clipped score from `57.233`
to `57.227` at three decimals. The [permanent verifier check](https://github.com/turian/verify2fmodel/pull/367)
tests the archived operands and rejects a changed frame. This observation
establishes reachability of the distinction, while the exact synthetic
fixture values remain unverified on PCM.

**Limits of the injected experiment.** Both engines expose the resulting MOV. Internal detected counts, accumulated steps, and intermediate per-channel means were not separately recorded. A frame probability of exactly 0.5 has a strict predicted outcome, and the A1 feature supports that prediction among the alternatives we enumerated, though no count shows which frames were taken. M1 has equal weights within each channel, so it separates per-channel averaging from pooling but cannot see the frame weighting. M2 has equal channel totals, so it does the reverse. Only together do they distinguish the weighting alternatives. The PyEvalAudio carrier passes `startFrame_idx=24` with `N500ms=24`. Empty modulation eligibility or a zero modulation-weight denominator has no frozen numerical expectation and remains unscored. The experiment has no gradient, final score, waveform, or audible-quality endpoint. [Frozen English specification](https://github.com/turian-2027/2f-model/blob/dfbd311/research/publications-only/spec.md#stereo-feature-reductions)

## Reproduction

The `Upstream feature reductions` workflow pins original sources, installs Octave and the declared Python wheels, then runs `measure.py` and `replay_torch.py` on `ubuntu-24.04` in `turian`. Each `measure.py` log entry is one fixture, engine, measured MOV and two profile comparisons. The summary reports the same observations. The recorded run predates that runner. It used `blacksmith-4vcpu-ubuntu-2404`, checked out `789d1e4f7930a1e8dcc1c9990ed9df30da5f82ad` and reported Octave 8.4.0, Python 3.12.3, NumPy 2.1.3, SciPy 1.14.1 and Numba 0.61.2. [Workflow](../../.github/workflows/upstream-mov-reductions.yml) · [Fixture data](fixtures.json)

## Native PyTorch reduction

`torch2fmodel.avg_mod_diff_1b(modulation, weights, warmup_frames=Nwup)` takes ordered channel-by-retained-frame Mt1B and Wt tensors. Use the original driver’s count of warmup hops. The first eligible column is `max(0, 24 − Nwup)` at 48 kHz and a 1,024-sample hop. Each channel contributes its own weighted time mean. An empty eligible interval returns zero. A nonempty interval with zero total weight in either channel propagates the original undefined modulation value (NaN).

`torch2fmodel.adb_b(probability, steps)` takes the pooled Pc and Qc vectors over **all retained frames**, including frames before modulation eligibility. With no probability above 0.5 it returns zero. With detections and zero total detected steps it returns −0.5. Otherwise it returns the base-ten logarithm of the mean detected steps. Both functions take finite, nonnegative CPU float64 inputs. Use mono or stereo for modulation, and probabilities in [0, 1]. Preserve the original retained-column order and every occurrence when preparing the input. Waveform processing, frame selection and per-frame feature construction precede these entry points.

Supplied operands must also stay within binary64. For modulation, each eligible product, each channel's weighted and weight sums in chronological order and the sum of the two channel means, which the arithmetic mean forms before halving, must be finite. Otherwise we raise `ValueError`, even when the other channel has zero total weight and would alone give NaN. For detection, the chronological sum of the detected steps must be finite and the mean of a positive sum must not round to zero. These are limits of our entry points. The six reducer fixtures do not probe them.

The upstream workflow compares the six frozen cases and both modulation denominator edge cases directly to `PQavgMOVB` under Octave. `make test` replays the frozen 63- and 64-frame synthetic arms through both reducers and the score head, checking the two features and raw and clipped scores separately. The declared absolute tolerance for finite values is 10⁻¹². The zero-weight case checks NaN explicitly. The gradient check uses analytical derivatives of the weighted mean and positive detected-step mean on fixed branches, including the excluded modulation prefix and an undetected positive step. [Frozen waveform, precursor arrays and oracle features](../../experiments/first-slice/results/mcgill-trace-49228900211.json)

The workflow also replays one mono input and one stereo input with a warmup count of 25, past the 24-hop delay, against the same McGill function. `measure.py` now fails unless both engines return the Kabal value on all six cases (absolute error ≤10⁻⁶) and agree with each other (≤10⁻¹²). The preregistered predictions and the two comparisons it records are unchanged.

# Upstream reductions for AvgModDiff1B and ADBB

On all six synthetic reducer fixtures, the pinned McGill MATLAB implementation and its separately authored PyEvalAudio port produced the same feature values. For each engine, **6/6** observations matched the Kabal profile and **5/6** matched the alternative all-retained-frame reading of the 2001 ITU text. The sole distinction was whether an undetected frame contributed its positive step count to ADB. For stereo modulation, unequal channel weight totals still gave each channel equal influence.

| Preregistered case | McGill | PyEvalAudio | What the MOV reveals on this input |
| --- | ---: | ---: | --- |
| M1 | 5.0 | 5.0 | Different channel weight totals yield 5. Pooling first would yield 7.4. |
| M2 | 5.5 | 5.5 | The within-channel temporal weighting yields 5.5. Equal frame weights would yield 6. |
| A1 | 0.3010299956639812 | 0.3010299956639812 | The exact probability tie contributes no detected block under the two tested alternatives. |
| A2 | 0.0 | 0.0 | With no detected blocks, positive steps still yield 0. |
| A3 | 0.3010299956639812 | 0.3010299956639812 | An undetected frame with one step leaves the MOV at log₁₀(2). The all-retained-frame reading predicts 0.47712125471966244. |
| A4 | -0.5 | -0.5 | A detected frame with zero steps returns −0.5. |

Each cell is an observed final feature value. The fixtures and predictions were committed before inspecting either reducer. The tolerance was absolute error ≤10⁻⁶. Only A3 gives different numerical predictions under the two published readings. [Frozen fixtures, commit 17a048c](https://github.com/turian-2027/2f-model/blob/17a048cb15c38c65f4870c7d1b2c48bc9f37e906/research/upstream-mov-reductions/preregistration.md) · [Blacksmith job and measurement log](https://github.com/turian-2027/2f-model/actions/runs/49244939955/job/151500376501)

## Where the fixtures enter

**McGill PQevalAudio v1r0.** Octave calls the unchanged `PQavgMOVB` with the same precursor fields its production driver uses. `MDiff.Mt1B` and `MDiff.Wt` enter as channel-by-frame arrays. `PD.Pc` and `PD.Qc` contain the already-combined per-frame probability and step count. The adapter prepends 24 zero frames and sets the warmup argument to zero. McGill applies its usual modulation delay. The zero probability and step count on those leading frames also make them neutral for ADB. Other, unrelated MOV fields receive finite filler inputs. We read entries 7 and 5 (one-based) of the returned MOV vector. The original archive SHA-256 is `3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`. [McGill release](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) · [Octave adapter](mcgill.m)

**PyEvalAudio.** This separately authored Python reimplementation explicitly credits McGill as its source, so agreement is evidence across languages within one lineage. Its methods combine frame-feature generation with reduction. At two unique locations in the digest-checked module, the adapter inserts assignments to feed the fixtures to the original consuming statements. `compute_modulationChanges` receives `Mdiff1bTilde` and `W1B` shaped as two channels × one × two eligible frames. Four carrier frames let its sibling windowed MOV run. `detectionProbability` receives `Pb` and `Qb` immediately before its threshold/count operation. The assignments only replace those operands. Python returns the original `MAdiff1B` or `ADB_B`; the adapter performs no target arithmetic. Git commit `f6850b207a15d5722ae988b1eb169e2f8a7ba68e`, `MOVs.py` SHA-256 `df44b895f31f395df7ab26b355a78bc3913a9c51c0359eafb8bf6a441ca94b1b`. [Upstream source](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/Installation/PyEvalAudio/MOVs.py) · [Upstream lineage](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/README.md) · [Python adapter and measurement](measure.py)

## Which ADB result belongs in a port?

Kabal explicitly limits the step sum to frames with detection probability above 0.5. The 2001 ITU text counts detected frames with the same strict predicate, then instructs the reader to sum steps over valid frames. Treating all retained frames as valid yields log₁₀(3) on A3. Treating only detected frames as valid yields log₁₀(2). For a McGill-compatible port, use the behavior observed on A3. The measurement identifies that implementation’s profile. The wording of the ITU recommendation remains a separate question. [Kabal §5.6.1, eqs. 131–132](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=49) · [ITU-R BS.1387-1 (2001), Annex 2 §4.7.2](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=64)

**Limits.** Both engines expose the resulting MOV. Internal detected counts, accumulated steps, and intermediate per-channel means were not separately recorded. Whether these exact synthetic operands arise from PCM is unmeasured. A frame probability of exactly 0.5 has a strict predicted outcome. Empty modulation eligibility or a zero modulation-weight denominator has no frozen numerical expectation and remains unscored. The experiment has no gradient, final score, waveform, or audible-quality endpoint. [Frozen English specification](https://github.com/turian-2027/2f-model/blob/dfbd311/research/publications-only/spec.md#stereo-feature-reductions)

## Reproduction

The `Upstream feature reductions` workflow pins original sources, installs Octave and the declared Python wheels, then runs `measure.py` on `blacksmith-4vcpu-ubuntu-2404`. Each log entry is one fixture, engine, measured MOV and two profile comparisons. The summary reports the same observations. The recorded run checked out `789d1e4f7930a1e8dcc1c9990ed9df30da5f82ad` and reported Octave 8.4.0, Python 3.12.3, NumPy 2.1.3, SciPy 1.14.1 and Numba 0.61.2. [Workflow](../../.github/workflows/upstream-mov-reductions.yml) · [Fixture data](fixtures.json)

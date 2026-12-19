# Earlier start on the six SASSEC calibration pairs

How much does admitting the earliest overlapping start on a zero-origin grid change the 2f score of the six fixed pairs? Only two pairs gained a frame, and their scores changed by −0.012841 and +0.004746 points ([measurements](#measured-on-gnu-octave-840)). Freeze the bounds reported by McGill, its selected end, the input reads and filter history. Keep the first absolute frame eligible for modulation averaging fixed. Compute both MOVs and raw and clipped scores in fresh processes for both arms on every pair. Record zero differences and count how many pairs actually gained a frame. The identity pair uses the same waveform on both inputs. [Study plan](https://github.com/turian-2027/2f-model/commit/f837a2436012798134a39ae549adbc182866a252) · [Corpus manifest](../../six-pairs/inputs.json)

For measured inclusive onset sample `L`, choose the first nonnegative grid index `k` for which `1024 k ≤ L ≤ 1024 k + 2047`. McGill starts at `floor(L/1024)`. The prior fixed bounds predict exposure on only two pairs, Algo14 drums (start 3 → 2) and Algo2 female (15 → 14). For the other four pairs, both starts are 0. The synthetic early-distortion fixture supplies a known nonzero positive control. An effect here establishes a consequence of a start-only change on these inputs. Estimating prevalence or listener preference would need different data. [Prior native bounds](../results/mcgill-trace-49228900211.json)

## Measured on GNU Octave 8.4.0

**Two of the six pairs gained a frame.** Algo14 drums lost 0.012841 points and Algo2 female gained 0.004746. The other four had no exposure because their historical starts were already 0. Each pair ran through both arms. Every modulation feature was identical. The known synthetic positive control reproduced its previous −15.938301-point change. [Blacksmith job](https://github.com/turian-2027/2f-model/actions/runs/49235425984/job/151469028246) · [Full numerical receipt, pair filenames and filter hashes](../results/sassec-start-49235425984.json)

Frame intervals are inclusive and zero-based. A single feature or score in the table is the value for both arms. For values that changed, the arrow runs from historical McGill to the earlier start. Clipped scores equal the raw scores shown for five pairs. The identity pair clips from 118.530893 to 100 in both arms.

| Test | Historical frames | Earlier-start frames | AvgModDiff1B | ADBB | Raw score | Δ raw | Δ clipped |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Algo14 | 3–465 | 2–465 | 186.573538 | 3.215175 → 3.215648 | 0.533084 → 0.520243 | -0.012841 | -0.012841 |
| Algo9 | 0–467 | 0–467 | 69.483651 | 2.622945 | 21.412897 | 0 | 0 |
| Algo2 | 15–465 | 14–465 | 34.979958 | 2.376228 → 2.376053 | 34.549621 → 34.554367 | +0.004746 | +0.004746 |
| Algo7 | 0–467 | 0–467 | 15.421218 | 1.604441 | 63.713515 | 0 | 0 |
| Algo8 | 0–467 | 0–467 | 7.085175 | 0.860162 | 89.367411 | 0 | 0 |
| Identity | 0–429 | 0–429 | 0.000000 | 0.000000 | 118.530893 | 0 | 0 |

The extra frames both crossed the ADB detection gate (`Pc = 1`). Algo14 contributed 2467.6072 steps to that pair’s average, raising ADBB by 0.0004730403. Algo2 contributed 195.5980, lowering its ADBB by 0.0001748351. This explains the opposite signs of the score changes. The four zero differences establish repeatability when both masks are identical. They supply no evidence about the size of a change when the masks differ.

For each pair the two runs produced the same reference bounds, selected end, absolute waveform read sequence and first absolute frame eligible for modulation averaging (24, derived from the observed warm-up arguments and reducer). We compared SHA-256 digests of the binary64 encodings of all eight initialized filter-memory fields on both channels after every absolute frame. We also compared the digests for per-channel modulation and weights and pooled detection probability and steps on the common retained interval. Both checks passed on every pair and on the synthetic control. The unchanged historical driver and its trace also agreed on both feature bit patterns on all six pairs. [Executable comparison](trace.py) · [Filter-memory observer](PQtraceState.m)

These six calibration examples span five distinct reference waveforms. They establish two small, oppositely signed score changes under the stated start-only intervention. They cannot identify the effect of changing the boundary detector, end frame, filter initialization, or averaging clock along with the start. Evidence on prevalence in other material or agreement with listeners requires a separate corpus or listening study.

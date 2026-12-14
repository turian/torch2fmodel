# Does omitting a physically padded final frame explain the six PyEvalAudio scores?

Each SASSEC WAV in this six-pair study has 479,998 sample instants per channel. A full 2,048-sample window fits when its start is at most 477,950. A read at sample 478,208 (frame 467 on the 1,024 hop) needs 258 zeros on the right. The published McGill implementation explicitly fills such reads with zeros. The pinned PyEvalAudio STFT allocates `(numSamples - (NF - hopSize)) // hopSize` frames. At this length it produces frames 0–466. Earlier activity boundaries can cause a scorer to end even sooner. [Preregistered six-pair exposure](https://github.com/turian-2027/2f-model/issues/71#issuecomment-7698743302) · [PyEvalAudio STFT allocation and reads](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/Installation/PyEvalAudio/time_to_freq.py#L99-L121)

## Experiment

The historical McGill trace already runs the untouched driver, the observed driver at its historical start, and a version admitting the earliest overlapping start. The observed driver's two MOVs must be bit-identical to the untouched driver's per pair. We reuse the historical run's states and original global MOV precursor arrays, and call the original `PQavgMOVB` again on the physically complete retained columns with the same warmup argument. This keeps input reads, filter state, earlier frame order, numerical tables and every other reduction decision fixed. Independent WAV header reads check the classification in Octave. The identity and recordings whose retained frames are all complete are controls. A change measures the contribution of the historical final frame to the two MOVs; it does not distinguish a preference for one end policy by listeners. [Observation code](capture_reductions.m) · [Paired comparisons](eof.py) · [Earlier start-only experiment](sassec-start.md)

## Measured score effect

Omitting the physically padded last read reproduces all six archived PyEvalAudio clipped scores to within 1.43 × 10⁻¹⁴ points. For Algo7 this moves the score from 63.713515 to 64.435777. Three comparisons had no padded retained frame and kept both MOV bit patterns. All score deltas have the same raw and clipped values. The identity has raw score 118.530893 and clipped score 100 in both arms. [Original Octave measurement](https://github.com/turian-2027/2f-model/actions/runs/49285579125/job/151639243754) · [Prior PyEvalAudio scores](../../six-pairs/results/pyeval-e724b49.jsonl)

| Test | Historical last frame | Padded samples per channel | Historical clipped 2f | Complete-only clipped 2f | Δ score | Δ ADBB | Δ AvgModDiff1B | Complete-only − PyEvalAudio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Algo14 | 465 | 0 | 0.533084195 | 0.533084195 | +0.000000000 | +0.000000000 | +0.000000000 | +1.42e-14 |
| Algo9 | 467 | 258 | 21.412896624 | 21.418229563 | +0.005332939 | -0.000301318 | +0.025611505 | +0 |
| Algo2 | 465 | 0 | 34.549620848 | 34.549620848 | +0.000000000 | +0.000000000 | +0.000000000 | +0 |
| Algo7 | 467 | 258 | 63.713515290 | 64.435777323 | +0.722262033 | -0.016686887 | -0.468562479 | +0 |
| Algo8 | 467 | 258 | 89.367411047 | 89.371162998 | +0.003751951 | +0.000000000 | -0.005055294 | +1.42e-14 |
| Identity | 429 | 0 | 100.000000000 | 100.000000000 | +0.000000000 | +0.000000000 | +0.000000000 | +0 |

The final frame exceeds the strict detection threshold on Algo9 and Algo7. On Algo8 its pooled probability is 0.354203 and its steps are zero, so only the modulation feature changes. These values isolate a sufficient mechanism for the six score differences under the pinned programs. The evidence covers five distinct references, and permits no attribution of errors in other audio or of listener preference. [Per-frame operands](../results/sassec-reducer-inputs.tsv) · [Native feature words](../results/sassec-reducer-arms.json)

## Replaying the precursors

The [ordered TSV](../results/sassec-reducer-inputs.tsv) has one row per pair and frame in the earliest-start arm. The [arm manifest](../results/sassec-reducer-arms.json) gives the inclusive first and last absolute frame, native `Nwup` argument and expected feature words (ADBB first, AvgModDiff1B second) for historical, earlier-start and complete-only reductions. Each TSV word after the frame index is one binary64 number in big-endian hexadecimal, as emitted by Octave's `num2hex`. The columns are left/right Mt1B, left/right Wt, pooled Pc, and pooled Qc. Case numbers index the six pairs in [the waveform manifest](../../six-pairs/inputs.json). The capture verifies the entire historical sequence equals the suffix of the earlier-start sequence before storing those shared rows once. The Blacksmith trace then compares the fresh files to these archived inputs. The [PyTorch replay](replay_reducers.py) checks 36 MOVs under an absolute error allowance of 1e-12 and rejects missing, duplicated or reordered rows. [Predeclared numerical gate](https://github.com/turian-2027/2f-model/issues/71#issuecomment-7698817773)

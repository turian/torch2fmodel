# McGill stereo boundary witness

The original McGill v1r0 code under GNU Octave matched all five predicted
stereo boundary witnesses. On a sustained witness, also admitting the
already-processed frame zero to the reductions lowered the raw score by 15.94
points, while every common precursor stayed identical
([details](#what-changed-when-one-frame-was-admitted)).

Five synthetic stereo PCM16 references exercise the pinned McGill v1r0 boundary helper on GNU Octave. All indices are zero-based. The long files have 32,768 samples per channel at 48 kHz. Each active channel steps from zero to 400 PCM counts. The eight-sample file has a single left impulse at sample 0. The ninth sample appends a right impulse of the same magnitude.

| Fixture | Observed inclusive sample bounds | Observed count of retained frames |
| --- | --- | --- |
| Left from 0, right from 1504 | 1500…32767 | 31 |
| Both from 1504 | 1500…32767 | 31 |
| Left from 0, right from 4096 | 0…32767 | 32 |
| Eight-sample prefix | 0…4 | Helper only |
| Nine-sample extension | 4…8 | Helper only |

All five predictions matched the original implementation under GNU Octave 8.4.0. Frame counts come from the retained precursor columns and the driver’s printed indices. [Run with the original McGill code](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153089) · [Per-fixture receipt](../results/blacksmith-49215899305.json)

The long cases also run the unedited `PQevalAudio` with the reference as both inputs. Its printed boundaries, printed **retained-relative** frame numbers and two global MOV precursor column counts are direct observations. The driver numbers the first stored frame 0 in every case. With the file-relative grid anchored at sample 0, McGill’s source gives the first absolute retained frame as `floor(L/1024)` and the last as `floor((U+1−1024)/1024)`. The result labels these absolute indices as derived. The two 1504 cases distinguish channel pooling from frame selection. A full window starting at 0 intersects a bound starting at 1500 even when both channels agree on that bound.

The original loop updates the filters from file frame 0 and stores precursors from the first retained frame onward. With default delay overlap, the number of pre-roll frames equals the first absolute retained index. The modulation reducer subsequently skips `max(0, 24 − pre-roll)` retained frames. Both counts in the result are source derivations. The eight- and nine-sample files exercise only the sample boundary helper. Neither has enough audio for a retained analysis frame under the default end rule.

## Reading aligned waveforms in Torch

Pass the channel-first decoded PCM16 reference to `torch2fmodel.read_plan.mcgill_read_plan` at 48 kHz. Apply the resulting plan to both streams in order. Each read yields 2,048 PCM-count samples per channel and identifies how many came from the file. The test stream can also use float64 PCM-count amplitudes for autograd. Both streams must have the same shape and start at file sample zero.

```python
plan = mcgill_read_plan(reference)
for ref, deg in zip(plan.reads(reference), plan.reads(test), strict=True):
    precursors = update_both_ear_models(ref.samples, deg.samples)
    if ref.retained_relative >= 0:
        store(ref.absolute_frame, precursors)
```

Here `update_both_ear_models` and `store` stand for the caller's state update and storage. Early reads have a negative retained-relative index. Each retained read exposes its modulation eligibility. ADB contribution depends on the resulting detection probability. On the 65,536-sample sustained witness, a retained-only loop loses the test-only disturbance in the first 1,024 samples. An unpadded unfold also misses the 64th read, which contains 1,024 samples from each stream followed by 1,024 zeros. [Original read trace](../results/mcgill-trace-49228900211.json) · [Temporal state at samples 0 and 1,024](../temporal/mcgill-v1r0.tsv)

## Prepare the input for a warm worker

This run requires an existing warm devbox with Octave and saved-data transfer, together with a controller that enforces warm-only dispatch. The installed controller at `8e5d17d0d1ee` provisions the `native-audio` workload cold. GitHub Actions can also execute the same five inputs on a Linux runner. The worker uses the original [McGill release archive](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) and reuses the SHA-256 check and PCM16 WAV compatibility shim from the [six-pair experiment](../../six-pairs/README.md). It adds the same two filename-case aliases outside the extracted source.

```sh
twof_run=$(mktemp -d)
mkdir -p "$twof_run/seed/extras"
cp /path/to/PQevalAudio-v1r0.tar.gz "$twof_run/seed/extras/mcgill.tar.gz"
printf '%s\n' '["McGill-v1r0-first-slice"]' > "$twof_run/seed/engines.json"
```

On the worker, `make compare-existing` reads this selector from `DEVBOX_DATA_DIR` and runs `python3 experiments/first-slice/mcgill/probe.py`. The probe generates every WAV inside its temporary directory and exports `mcgill-first-slice.json` under `DEVBOX_OUT_DIR`. The JSON records the source archive SHA-256, checkout revision, Octave version, fixture hashes, observations and comparisons to the predictions above. The job exits unsuccessfully on a mismatch.

## Full-precision waveform trace

The [reference regeneration workflow](../../../.github/workflows/mcgill-trace.yml) runs `trace.py` with the pinned McGill archive and the published SASSEC archive. The code checks the two archive digests and the ten recorded WAV digests before using the real recordings. On all six comparisons the observed driver's final two features must equal the original driver's reducer replay bit for bit. The two drivers start in separate Octave processes and the judge compares the binary64 encodings of ADB and AvgModDiff1. Differences from the previous devbox archive are reported separately with an absolute cross-platform allowance of 1e-12. The probe exports the code's computed grid limits and records the reference and test read positions and retained-relative index inside the frame loop. A negative relative frame warms the filters. Modulation and weights are per channel. Detection probability and steps are pooled across channels.

The sparse control adds a right-channel impulse of +200 or +201 at sample 2048. A distinct test file adds a left-channel +24000 event at sample 10000. For each amplitude the check reads the original frame-grid and boundary decisions with and without that event and stops before reduction. A no-hit helper result is encoded by the original as [0, 0]. The [independently preregistered prediction](https://github.com/turian-2027/2f-model/issues/1#issuecomment-7688882994) gives an inclusive activity interval of [2044, 2052] and overlapping frames 0, 1 and 2 for +201.

For a score experiment, two 65,536-sample channels start at 1504. The reference is silent beforehand. The test differs only in the left channel at samples 0–1023. A second run on the same PCM admits frame zero for reduction. The driver already reads and processes absolute frame zero for filter warm-up in the historical run. Both runs process the same absolute frames, the modulation average begins on absolute frame 24, and all common retained frames must have identical modulation, weights, detection probabilities and steps. This changes only whether the first processed frame contributes to the reductions. The workflow prints all sustained per-frame reads and precursor values as JSON. The same JSON is written to `DEVBOX_OUT_DIR/mcgill-frame-trace.json`.

## What changed when one frame was admitted

On the six published pairs the instrumented driver and pristine driver’s reducer replay produced identical binary64 representations of **all twelve features**. Across this Blacksmith host and the archived devbox run, the maximum absolute differences were 5.68×10⁻¹⁴ for AvgModDiff1B, 2.22×10⁻¹⁶ for ADBB, and 1.42×10⁻¹⁴ for the raw score. The published 100-point identity pair had two zero features and a raw score of 118.53089 before clipping. [Blacksmith job](https://github.com/turian-2027/2f-model/actions/runs/49228900211/job/151447896520) · [Waveform hashes, six anchor comparisons and full precursor arrays](../results/mcgill-trace-49228900211.json)

The right-only +201 impulse produced exactly the predicted activity bounds, 2044 through 2052. McGill selected file frame **1**. The independently specified overlap rule on a file-origin grid selects **0, 1 and 2**. Frame 0 starts at sample 0 and extends through 2047, and frame 2 starts at 2048. Both intersect the activity. McGill's default grid starts retention at `floor(2044/1024) = 1` and ends at `floor((2052+1−1024)/1024) = 1`. The +200 impulse produced McGill’s no-hit sentinel [0, 0] and empty grid [0, −1]. Adding a +24000 impulse only to the test left channel at sample 10000 left both results unchanged. These four sparse runs stop after grid selection. [Preregistered prediction](https://github.com/turian-2027/2f-model/issues/1#issuecomment-7688882994) · [Results](../results/mcgill-trace-49228900211.json)

| Sustained stereo result | Historical McGill | Admit frame 0 | Change |
| --- | ---: | ---: | ---: |
| Retained absolute frames | 1–63 | 0–63 | One extra frame |
| Absolute frame where modulation averaging begins | 24 | 24 | 0 |
| Frames with pooled detection probability above 0.5 | 5 | 6 | +1 |
| AvgModDiff1B | 0.00003714800321449183 | 0.00003714800321449183 | 0 |
| ADBB | 2.258164647489 | 2.845316704429 | +0.587152056940 |
| Raw 2f score | 57.232754305563 | 41.294453004730 | −15.938301300834 |

The first difference in this comparison is the **retention decision for absolute frame 0**. The driver processes frame 0 in both runs. The extra retained frame has pooled detection probability 1 and steps 3296.10174044914. It enters the ADB average. Every corresponding value of per-channel modulation, channel weights, pooled probability and steps for absolute frames 1 through 63 agreed in the exported arrays. Both raw scores fall inside [0, 100], so clipping preserves the difference. This fixture demonstrates score sensitivity to retention with the same input reads and history. Determining which policy better predicts listener judgments needs listening data. The trace records final feature precursors. To audit earlier filter states, the next observation point is the critical-band input `Es`, previous and updated state `Fmem.TDS.Ef`, and output `Ehs` at `PQ_timeSpread` in the pinned `CB/PQeval.m`. [Blacksmith measurement](https://github.com/turian-2027/2f-model/actions/runs/49228900211/job/151447896520)

The same intervention on the six published SASSEC waveform pairs changed two scores, by −0.012841 and +0.004746 points. The other four already began at frame zero. [Per-pair results, controls and scope](sassec-start.md#measured-on-gnu-octave-840)

The [end-of-file comparison](sassec-end.md) isolates physically padded final reads on these six pairs and preserves the exact chronological reducer inputs.

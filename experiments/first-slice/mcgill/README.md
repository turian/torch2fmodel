# McGill stereo boundary witness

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

## Prepare the input for a warm worker

This run requires an existing warm devbox with Octave and saved-data transfer, together with a controller that enforces warm-only dispatch. The installed controller at `8e5d17d0d1ee` provisions the `native-audio` workload cold. GitHub Actions can also execute the same five inputs on a Blacksmith runner. The worker uses the original [McGill release archive](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) and reuses the SHA-256 check and PCM16 WAV compatibility shim from the [six-pair experiment](../../six-pairs/README.md). It adds the same two filename-case aliases outside the extracted source.

```sh
twof_run=$(mktemp -d)
mkdir -p "$twof_run/seed/extras"
cp /path/to/PQevalAudio-v1r0.tar.gz "$twof_run/seed/extras/mcgill.tar.gz"
printf '%s\n' '["McGill-v1r0-first-slice"]' > "$twof_run/seed/engines.json"
```

On the worker, `make compare-existing` reads this selector from `DEVBOX_DATA_DIR` and runs `python3 experiments/first-slice/mcgill/probe.py`. The probe generates every WAV inside its temporary directory and exports `mcgill-first-slice.json` under `DEVBOX_OUT_DIR`. The JSON records the source archive SHA-256, checkout revision, Octave version, fixture hashes, observations and comparisons to the predictions above. The job exits unsuccessfully on a mismatch.

## Full-precision waveform trace

The [dedicated Blacksmith workflow](../../../.github/workflows/mcgill-trace.yml) runs `trace.py` with the pinned McGill archive and the published SASSEC archive. The code checks the two archive digests and the ten recorded WAV digests before using the real recordings. On all six comparisons the observed driver's final two features must equal the original driver's reducer replay bit for bit. The two drivers start in separate Octave processes and the judge compares the binary64 encodings of ADB and AvgModDiff1. Differences from the previous devbox archive are reported separately with an absolute cross-platform allowance of 1e-12. The probe exports the code's computed grid limits and records the reference and test read positions and retained-relative index inside the frame loop. A negative relative frame warms the filters. Modulation and weights are per channel. Detection probability and steps are pooled across channels.

The sparse control adds a right-channel impulse of +200 or +201 at sample 2048. A distinct test file adds a left-channel +24000 event at sample 10000. For each amplitude the check reads the original frame-grid and boundary decisions with and without that event and stops before reduction. A no-hit helper result is encoded by the original as [0, 0]. The [independently preregistered prediction](https://github.com/turian-2027/2f-model/issues/1#issuecomment-7688882994) gives a publications interval of [2044, 2052] and overlapping frames 0, 1 and 2 for +201.

For a score experiment, two 65,536-sample channels start at 1504. The reference is silent beforehand. The test differs only in the left channel at samples 0–1023. A second run on the same PCM admits frame zero for reduction. The driver already reads and processes absolute frame zero for filter warm-up in the historical run. Both runs process the same absolute frames, the modulation average begins on absolute frame 24, and all common retained frames must have identical modulation, weights, detection probabilities and steps. This changes only whether the first processed frame contributes to the reductions. The workflow prints all sustained per-frame reads and precursor values as JSON. The same JSON is written to `DEVBOX_OUT_DIR/mcgill-frame-trace.json`.

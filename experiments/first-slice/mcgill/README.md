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

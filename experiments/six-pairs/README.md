# Six-pair implementation comparison

This runbook scores the six SASSEC calibration pairs with other implementations, and the full 182-pair corpus with audioeval-rs and native PyTorch, and checks each result against its published target. The [implementation comparison](../../research/implementation-comparison.md) reports the outcomes. `make compare-six` runs two upstream libraries, PyEvalAudio in NumPy and audioeval-rs in Rust. Their revisions, ten original WAV hashes, six ordered pairs and three-decimal targets are in [inputs.json](inputs.json). The two adapters both decode stereo PCM16 to float32 by dividing by 32768 at the native 48 kHz. Each model receives the two channels separately. The identity must equal 100. For interior cases the recorded match flag includes the half-unit rounding boundary (0.0005). The Rust example's separate threshold is strictly below 0.001. The JSONL records scores at full output precision, signed differences and, for Rust, the unclipped score and both model output variables.

## Prepare the inputs

Use Python 3.11 or later, a copy of the [published SASSEC.zip](https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/SASSEC.zip), and ordinary Git checkouts of [PyEvalAudio](https://github.com/peladeaucome/PyEvalAudio) and [audioeval-rs](https://github.com/valadaptive/audioeval-rs) containing the pinned commits. From the root of this repo, stage files in a new directory outside git. This copies and verifies input data and sources. The ten crate archives come from crates.io and are checked against Cargo.lock before their contents are staged.

```sh
python3 experiments/six-pairs/stage.py /path/to/SASSEC.zip /path/to/PyEvalAudio /path/to/audioeval-rs /path/to/new-inputs
```

## Run on devbox

This replay requires an installed controller that supports warm-only jobs with saved inputs and admits the transferred repository for the selected workload. [Controller status](https://github.com/turian-2027/devbox/issues/1271)

```sh
twof_src="$(git rev-parse --show-toplevel)"
twof_revision="$(git -C "$twof_src" rev-parse HEAD)"
cd "$HOME/dev/devbox"
op-agent run --env-file="$HOME/dev/devbox/op.cloud.env" -- devbox run \
  -src "$twof_src" -workload lean -size small -warm-only \
  -expect os=debian-13,tool=python3,tool=uv,tool=rustc,tool=cargo \
  -data-in /path/to/new-inputs -data-out /path/to/new-results \
  "turian/torch2fmodel@$twof_revision" -- make compare-six
```

The Python lock targets CPython 3.13 on x86-64 Linux. Rust needs Cargo, a linker and rustc 1.89 or newer for the pinned SIMD dependency. We use newer versions of `fearless_simd` (1.3.0) and `realfft` (3.5.1) than audioeval-rs's own lockfile. The [update](https://github.com/turian/torch2fmodel/pull/213) left all 182 SASSEC outputs byte-identical. Cargo builds offline. The export is emptied before any input check, so a hash failure leaves no earlier result in a reused output directory. Its first row records the upstream and project revisions and the Python, platform, rustc and Cargo versions. Each engine has an independent execution status: `NOT_STAGED` when its source directory is absent from the inputs, `BLOCKED` when a runtime or another file it needs is missing, and `ERROR` when it fails. Each of these produces a nonzero job exit while the other engine is still attempted. The last row gives, per engine, the number of cases, the number attempted (a finite score was returned) and the number that matched the published target. Individual numerical mismatches are observations in `results.jsonl` and the job log. A provisioning failure means neither engine started. Keep WAVs, vendored crates and upstream sources outside this repo.

## Run the other released scorers

`make compare-existing` runs the released Seabass wheel, Sori Metrics, peaqb-fast, the earlier peaqb beta, AFsp v9r0, EAQUAL, GstPEAQ Basic and McGill v1r0 under Octave. Each attempt has its own outcome. The PyEvalAudio and audioeval-rs measurements remain under `make compare-six`. Native feature-based comparators have the AudioLabs score head applied to their printed MOVs. Their precision can limit a borderline match. The Octave case is a compatibility experiment. The canonical MATLAB runtime and full-precision trace remain separate.

Start from the ten WAVs in the same layout. In `DEVBOX_DATA_DIR/extras`, supply these source archives. For each Git source use `git -C <checkout> archive --format=tar --output=<absolute-path-to-extras>/<name>.tar <commit>`, with the revision from `GIT` in [alternatives.py](alternatives.py). Git archives are produced from the pinned upstream trees and the probe checks their recorded revisions. The original release archives in the table are verified by SHA-256. Use the same controller command, the prepared inputs and a fresh output directory per run. Select `-workload lean` for Rust, and `-workload native-audio -expect os=debian-13,tool=python3,tool=octave` for the C, C++, GStreamer and Octave trials. In the latter command replace the entire original `-expect` value. Dispatch `make compare-existing` and select runners in `engines.json` as described below.

| Name | Upstream |
| --- | --- |
| sori.tar | [Sori Metrics](https://github.com/p14jeffwest/sori-metrics) |
| peaqb-fast.tar | [PEAQ backend used by Zimtohrli](https://github.com/akinori-ito/peaqb-fast) |
| gstpeaq.tar | [GstPEAQ](https://github.com/HSU-ANT/gstpeaq) |
| eaqual.tar | [EAQUAL](https://github.com/spxnn/eaqual) |
| peaqb-beta.tar.gz | [Original beta archive in the public mirror](https://github.com/ngtrphuong/peaq/blob/4c54fbb9e7080ce93fb83210163674a21dda94e8/peaqb-1.0.beta.tar.gz) |
| afsp.tar.gz | [McGill AFsp release v9r0](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/AFsp/AFsp-v9r0.tar.gz) |
| mcgill-audioread.tar | [Johan Holfelt’s modernized McGill fork](https://github.com/jholfelt/PEAQ/tree/362996fd5041c6bfdf9a5d31d5d137d9ce29d512), optional second Octave trial with returned full-precision features |
| mcgill.tar.gz | [McGill PQevalAudio v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz) |

The probe checks for Cargo and rustc, C/C++ build tools, the GStreamer tools and Octave in the devbox as needed. Each engine builds in a new temporary directory. The native executables use the original stereo WAVs. GstPEAQ uses its Basic element with console MOV output and the two audio pads. Zimtohrli's peaqb-fast and Shine's GstPEAQ count as the same DSP backends as their respective wrappers. The experiment records both the calculated raw score and the clipped score for programs returning printed features. The native loaders can have distinct sample conversion and channel aggregation conventions.

For a follow-up on the opt-in workload, use one verified input directory containing the original `stage.py` output and the native `extras/` archives. When the pinned audioeval-rs sources are also staged, `make compare-existing` includes that Rust scorer alongside Sori and the expanded cohort in one job.

## Full audioeval-rs comparison

After audioeval-rs cleared the six pairs, use `make compare-sassec` on the Rust-enabled devbox with a fresh output directory. In a new input directory place the same `audioeval-rs/` and `vendor/` as above, the exact published `ReferenceNumbers.csv`, and the chunks from `split -b 80m SASSEC.zip /path/to/full-input/SASSEC.part-`. The job reconstructs and verifies the complete archive against its original hash, verifies the CSV hash and scorer source, and evaluates every pair in CSV order. It maps the CSV's `anchor/` to the corpus's `anker_mix/` only when reading the ZIP. All 182 rows retain both MOVs, the raw score, the clipped score and both tolerance checks. The 14 original-vs-original cases must equal 100.

The full-corpus job writes a measurement-completion field and an independent historical regression verdict. It exits nonzero when any published reference/test tuple is missing, duplicated or has a changed target or failing clipped score. It recomputes agreement from the observed score and the pinned CSV. The archive check exercises the same acceptance code with deliberately corrupted rows. CI runs the fresh Rust waveform check when the scorer or its inputs change. The six-pair exploratory comparisons continue to report individual numerical differences as observations. [Full-corpus workflow](../../.github/workflows/sassec-regression.yml)

Native PyTorch matched all **182/182** published targets from the waveform pairs on one CPU thread. All 14 identity scores were exactly 100. The largest interior difference was 0.0004986917492217913. The numerical receipt includes both unrounded features, raw and clipped scores, and canonical PCM hashes. [Native receipt](results/sassec-native-torch.jsonl) · [Full run](https://github.com/turian-2027/2f-model/actions/runs/49295887948/job/151675063328)

For each interior corpus target we compare the exact value of the observed binary64 score with the decimal printed in the CSV. Both endpoints of the ±0.0005 interval are included. An identity must equal 100 exactly. The scalar and batch corpus checks use the same [comparison](compare.py). The [historical six-pair waveform replay](../first-slice/waveform/replay_six.py) separately checks the score formatted to three decimal places. At an exact tie such as 0.0625 the corpus rule accepts targets 0.062 and 0.063, while formatting gives 0.062.

The [wheel workflow](../../.github/workflows/waveform-score.yml) runs the native PyTorch comparison automatically on scorer changes. The SASSEC workflow also accepts a manual `engine=native-torch` input. The runner decodes the verified archive to stereo PCM16 counts, runs `torch2fmodel.features()` once per ordered pair and applies `score_from_features()` to its two outputs. The six-pair check separately exercises `torch2fmodel.score()`. Rows record decoded PCM hashes, unrounded features, raw and clipped scores. All 182 original-driver rows are required. Use the preregistered absolute budgets of 1e-8 for AvgModDiff1B, 1e-9 for ADBB and 4e-8 for raw and clipped scores, with exact clipping decisions. The published rounding gate checks the score rows under their own engine name and challenges an actual identity result with a wrong clipped value. [Six-pair prerequisite](https://github.com/turian-2027/2f-model/issues/93) · [Full native PyTorch acceptance](https://github.com/turian-2027/2f-model/issues/105)

The full-corpus job also extracts the private boundary-search functions verbatim from the pinned Rust file and runs them on a synthetic stereo WAV. The focused Octave comparison called the McGill fork’s boundary finder on the same generated bytes. Rust selected frame 3 and McGill selected frame 0. The left channel is constant at PCM16 level 400. The right starts at sample 4096 with the same level. This tests whether the implementations select the same first analysis frame for asymmetric stereo onsets. It is a feature-path test, independent of the 182 published scores.

For a focused retry of `make compare-existing`, add `engines.json` to the input directory containing a JSON array of runner names, for example `["peaqb-beta","EAQUAL"]`. The probe records every selected name and refuses unknown names. Omitting the selection runs the usual cohort.

For the separately labeled `McGill-v1r0-with-Octave-compat` trial, Octave supplies the two legacy WAV operations through `audioinfo` and `audioread` on signed PCM16, and two filename-case aliases. The original distribution's scoring source is unedited. Its original entry point runs with default options. The probe then calls the original reducer on the preserved global precursors with the original warm-up frame count, and checks both values against the program’s standard printout before reporting full precision. The unadapted attempt and the separate published audioread fork retain distinct names. For the two complete Octave trials on a small VM, give each invocation a fresh output directory, `-timeout 60m` and its own one-element selection: `["McGill-v1r0-with-Octave-compat"]` or `["McGill-audioread-on-Octave"]`. Running both sequentially in the same native batch reached the deadline during the repeat.

Use `["McGill-audioread-boundary"]` to run just the McGill MATLAB boundary finder under GNU Octave on the same staggered stereo fixture.

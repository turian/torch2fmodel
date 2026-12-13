# Six-pair implementation comparison

The two scorers are the upstream NumPy and Rust libraries. Their revisions, ten original WAV hashes, six ordered pairs and three-decimal targets are in [inputs.json](inputs.json). The two adapters both decode stereo PCM16 to float32 by dividing by 32768 at the native 48 kHz. Each model receives the two channels separately. The identity must equal 100. For interior cases the recorded match flag includes the half-unit rounding boundary (0.0005). The Rust example's separate threshold is strictly below 0.001. The JSONL records scores at full output precision, signed differences and, for Rust, the unclipped score and both model output variables.

## Prepare the inputs

Use Python 3.11 or later, a copy of the [published SASSEC.zip](https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/SASSEC.zip), and ordinary Git checkouts of [PyEvalAudio](https://github.com/peladeaucome/PyEvalAudio) and [audioeval-rs](https://github.com/valadaptive/audioeval-rs) containing the pinned commits. From the root of this repo, stage files in a new directory outside git. This copies and verifies input data and sources. The ten crate archives come from crates.io and are checked against Cargo.lock before their contents are staged.

```sh
python3 experiments/six-pairs/stage.py /path/to/SASSEC.zip /path/to/PyEvalAudio /path/to/audioeval-rs /path/to/new-inputs
```

## Run on devbox

```sh
op-agent run --env-file="$HOME/dev/devbox/op.cloud.env" -- devbox run \
  -src "$PWD" -workload python -size small -warm 0 \
  -expect os=debian-13,tool=python3,tool=uv \
  -data-in /path/to/new-inputs -data-out /path/to/new-results \
  "turian/2f-model@$(git rev-parse HEAD)" -- make compare-six
```

The Python lock targets CPython 3.13 on x86-64 Linux. Rust needs Cargo, a linker and rustc 1.89 or newer for the pinned SIMD dependency. Cargo builds offline. Each engine has an independent execution status. A missing tool produces a nonzero job exit while the other engine is still attempted. Individual numerical mismatches are observations in `results.jsonl` and the job log. A provisioning failure means neither engine started. Keep WAVs, vendored crates and upstream sources outside this repo.

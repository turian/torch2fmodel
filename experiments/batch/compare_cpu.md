# Comparing CPU forward calls

We use [compare_cpu.py](compare_cpu.py) to check one engine and batch size
per fresh Linux process. We keep the [dedicated comparison](https://github.com/turian/torch2fmodel/issues/305)
open until we have independent hardware evidence. Hosted runs exercise
the calls with `--dry-run` and emit no timings or memory figures.

## Prepare the installed wheel and peers

We use Linux x86-64, uv 0.13.10, Python 3.13.5, CPU Torch 2.13.0, Octave and
[the pinned Rust toolchain](../../rust-toolchain.toml). In a clean scratch
directory outside the checkout we set `repo` to the absolute repository root.
We use the **Stage pinned upstream sources** step in
[upstream-paper.yml](../../.github/workflows/upstream-paper.yml) with
`RUNNER_TEMP` set to this scratch directory. It prepares clean checkouts in
`engines/{py,rust,seabass}` and `data/extras/mcgill.tar.gz`. We keep them
unchanged. The adapters check Git revisions and the McGill archive digest.
Python dependency staging and the Rust build need package access during setup.

```bash
set -eu
export RUNNER_TEMP="$PWD" DEVBOX_DATA_DIR="$PWD/data" DEVBOX_OUT_DIR="$PWD"
export RUSTUP_TOOLCHAIN=1.100.1 UV_PROJECT_ENVIRONMENT="$PWD/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg
uv sync --project "${repo:?}" --locked --no-default-groups --no-install-project --python 3.13.5
echo 'torch2fmodel==0.9.1 --hash=sha256:1d6c42bcde8a061b7a1b1e256d34a9f75c0db0b31b5e5367ce8e32d588b4e6bd' > expected.txt
python3 -m pip download --only-binary=:all: --no-deps --require-hashes -r expected.txt
uv --no-config pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps \
  --only-binary=:all: --require-hashes --no-index --find-links . -r expected.txt
uv --no-config pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps \
  --only-binary=:all: --require-hashes -r "$repo/experiments/six-pairs/requirements.lock"
```

We check the wheel digest and compare every imported package Python source
with the archive. We choose one allowed logical CPU (`cpu`) before Python
starts. With Bash in the same directory we run the controls and the five paths.

```bash
runner=(taskset -c "${cpu:?}" uv run --locked --no-sync --project "$repo" python -I)
dir="$repo/experiments/batch"
"${runner[@]}" "$dir/compare_checks.py"
for size in 1 8; do
  for engine in torch2fmodel PyEvalAudio Seabass audioeval-rs McGill; do
    "${runner[@]}" "$dir/compare_cpu.py" --engine "$engine" --batch "$size" \
      --wheel torch2fmodel-*.whl --engines "$PWD/engines" --dry-run
  done
done
```

## What the rows mean

We use [frozen stereo pairs](../wheel-probes/README.md) of 65,536 samples
at 48 kHz. B=1 uses gain. B=8 mixes gain, identity and early distortion
with polarity controls and repeats. We check each engine's own clipped
scores within 4 × 10⁻⁸ points. We require exact float hex equality to the
preflight on every subsequent call. We separately recompute the Torch
reference plan (bounds 1500–65535 and frames 1–63). This does not observe
internal decisions in any timed caller. Seabass scores the distorted case
at 100 where the wheel gives about 58.43. We infer no speed ratio.

For permitted recordings or other activity patterns we append one
`--wav REF PRED` per lane in the same order for all engines. We require aligned,
equal-shape mono or stereo PCM16 WAVs at 48 kHz. We check range and repeat
stability only for these inputs. We compare ordered reference and prediction
SHA-256 values over interleaved little-endian PCM without headers. Errors
and nonfinite outputs stop the case. We record failures separately.

| Engine | Work inside the clock |
| --- | --- |
| torch2fmodel | One native `two_f_model` batch on normalized float32 tensors, including scaling, planning, chunk-16 scoring and conversion to a list |
| PyEvalAudio and Seabass | One waveform call per pair, including defensive copies |
| audioeval-rs | One request per pair to a persistent Cargo **dev** build, including pipe traffic and decoding |
| McGill Basic v1r0 | **Cold only** per pair, including Octave startup, WAV reads, compatibility reducer replay and Python calibration |

## Before measuring

Only on an approved single-tenant physical host do we replace `--dry-run`
with `--allocation /path/to/record.json`. The JSON object must include
a nonempty string `allocation_id`, `tenancy` equal to `single-tenant-physical`,
the integer `cpu` matching affinity and `cpu_model` matching Linux CPU
identification. The CLI rejects a record that is not a JSON object, missing or
mismatched fields, CI timing and a process not pinned to one logical CPU.
It records a declaration and its digest. We independently verify tenancy,
SKU, microarchitecture, topology, clocks, memory, quotas, thread counts,
idle siblings and absence of competing jobs. We retain the checkout revision,
environment, allocation receipt, deadline and teardown with the
[comparison record](https://github.com/turian/torch2fmodel/issues/244).

We exclude installation, fixture preparation, preflight and one warmup.
We report ten wall times, their range and median, pairs/s and input audio
seconds/s at the median. Peak RSS covers the Python process lifetime including
imports and setup. We report the live Rust worker peak or maximum exited child
peak for Octave separately. These peaks need not coincide. We leave GPU,
backward, isolated kernel timing and other Torch entry points unmeasured here.

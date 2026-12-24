# Persistent GNU Octave differential fuzzing

We compare `torch2fmodel` against the pinned McGill `PQevalAudio` Basic `v1r0` archive (`SHA-256 3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`) with a persistent `octave-cli` reference worker and a `Hypothesis` differential fuzzing harness. We run the full harness outside PR CI, either against the installed wheel on GitHub Actions or against the checkout on a digest-pinned Modal CPU image (`ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18`, 8 vCPU, 16 GiB RAM, `octave=8.4.0-1build5`, `ffmpeg=7:6.1.1-3ubuntu5`, `torch==2.13.0+cpu`, `hypothesis==6.177.1`, `numpy==2.5.5`). PR CI checks the protocol, lifecycle, driver and path agreement offline.

## Architecture and IPC guardrails

- [`worker.m`](worker.m): Zero-logic persistent GNU Octave worker. It performs no scoring formulas, tolerances, or candidate comparisons. It evaluates pinned McGill `PQevalAudio` pairs and returns big-endian IEEE-754 binary64 hex words (`num2hex`) for `ADBB` and `AvgModDiff1B` along with echoed request IDs.
  - Uses `page_screen_output(0)`, `more off`, `input('', 's')`, and `fflush(stdout)` to avoid non-TTY pipe hangs observed with `fgetl(stdin)` and `fgets(0)` on GNU Octave `8.4.0`.
  - Appends McGill subdirectories with `addpath(genpath(pwd), '-end')` so `--path` compatibility shims take precedence.
- [`protocol.py`](protocol.py): Standard-library IPC client (`PersistentOctaveWorker`), strict IEEE-754 hex codec, line-protocol parser, and forward/reverse order-permutation gate.
  - Uses POSIX pipe selectors and redirects `stderr` to a temporary file. We reject the line if that file has reached `max_stderr_bytes` when we check it, even when the first read completes the `READY` handshake. A single write can exceed the limit before we check it.
  - Fails closed at startup (`ProtocolError`) unless the worker `READY` handshake reports pinned GNU Octave `8.4.0`.
  - Verifies exact echoed request IDs on every reply and automatically restarts the worker on any `ERR` reply, protocol desync, timeout, unexpected EOF, or stderr-cap rotation.
- [`mcgill.py`](mcgill.py): Downloads and SHA-256-verifies `PQevalAudio-v1r0.tar.gz`, stages Linux/Octave `8.4.0` shims (`wavread.m`, `PQModPatt.m`, `PQSpreadCB.m`), and constructs an isolated contaminated copy of `MOV/PQavgMOVB.m` for the state-leakage negative control.
- [`fuzz_driver.py`](fuzz_driver.py): Runs the four verification stages inside the Linux container: planted Octave warning triggers, state-leakage gate + planted contamination control, planted `Hypothesis` divergence controls (`ADBB` bias and detection exponent), and the adversarial + 200-example `Hypothesis` differential bug-hunt.
- [`modal_fuzz.py`](modal_fuzz.py): Stages `torch2fmodel/` from `--scorer-commit` and `experiments/octave-fuzz/` into an ephemeral Modal CPU sandbox. Dry-runs staging unless `--run` is passed.

## Empirically verified GNU Octave 8.4.0 warning promotions

Before promoting any warning ID to an error in `worker.m`, we probe planted triggers under `warning('off', id)`, `warning('on', id)`, and `warning('error', id)` on GNU Octave `8.4.0`:

| Warning ID | Planted trigger | Observed Octave 8.4.0 behavior | Action |
| --- | --- | --- | --- |
| `Octave:neg-dim-as-zero` | `zeros(-1)`, `ones(-2, 3)` | Off by default; warns under `warning('on', ...)` and aborts under `warning('error', ...)`; zero false positives on McGill tone and silence baselines | **Kept** (`warning('error', 'Octave:neg-dim-as-zero')`) |
| `Octave:divide-by-zero` | `1 / 0`, `0 / 0`, `1 ./ [0, 1]` | Obsolete in Octave `8.4.0`; emits no warning and never aborts even under `warning('error', ...)` | **Dropped** |
| `Octave:invalid-resize` | `a = [1, 2]; a(5) = 3` and `a = zeros(2, 2); a(6) = 1` / `resize([1, 2], -1)` | Standard growth emits no warning; out-of-bounds linear indexing and negative `resize` are already unconditional hard errors even under `warning('off', ...)` | **Dropped** |

## Controls and gates

1. **State-leakage gate and planted contamination control**: Evaluates 14 mono/stereo pairs in forward order against fresh one-shot Octave processes and in reverse order on the same persistent worker without `clear`, requiring 14/14 IEEE-754 bit-exact matches in each direction and at least two distinct nonzero `AvgModDiff1B` values across the fresh observations. In two isolated copies of `MOV/PQavgMOVB.m` we plant persistent leaks in `ADBB` and `AvgModDiff1B` separately. We require both the full gate and the forward/reverse comparison to catch each leak. Automatic restart-on-error recovery is also verified by injecting a mismatched-channel pair followed by a bit-exact recovery evaluation.
2. **Planted-divergence controls**: Verifies that `Hypothesis` catches and shrinks both a planted `+0.05` bias on nonzero `ADBB` in the waveform harness and a planted detection exponent (`bM = 4` instead of `6` when `test >= ref`) in the per-band detection calculation.
3. **Differential bug-hunt**: Exercises 8 direct `float64` subnormal probes on `torch2fmodel.two_f_model`, 32 targeted adversarial PCM16 edge cases (edge lengths `1..4097` and `26624`, silence, boundary impulses `1..32767` / `-32768`, DC offsets, Nyquist, unequal-amplitude stereo, multi-tone transients, extreme dynamic ranges), and a 200-example `Hypothesis` sweep including post-24-frame-warmup waveforms (`>= 25,600` samples) across both scalar (`features`/`score`) and batched (`features_batch`/`score_batch`) entry points.

## Usage

We can replay the installed wheel on a GitHub-hosted Linux runner at a selected branch. The optional step uses the pinned archive from the mono job and runs the 65,536-sample [gradient diagnostic](../batch/diagnose_tied_gradients.py), then all four stages with seed `20260417` and 200 examples. We use Hypothesis 6.170.29 on Actions under the project's 14-day package cutoff. A fixed seed can produce different examples across Hypothesis versions. We check the gradient substitutions and restoration separately from McGill equivalence.

```sh
gh workflow run mono.yml --ref main -f replay_diagnostics=true
```

To inspect the Modal staging plan we use

```sh
python3 experiments/octave-fuzz/modal_fuzz.py --scorer-commit HEAD --mode all --examples 200
```

Run the full suite on Modal CPU (`MODAL_PROFILE=turian`):

```sh
MODAL_PROFILE=turian /opt/homebrew/Cellar/modal/1.7.0/libexec/bin/python \
  experiments/octave-fuzz/modal_fuzz.py \
  --scorer-commit HEAD --mode all --examples 200 --seed 20260417 --run
```

### Replaying a weekly failure

[`experiments/weekly/reference.py`](../weekly/reference.py) runs all stages every week with seed `20260417`, then the bug-hunt with the public workflow run ID as its seed. A failed run prints one line. `FAIL numerical difference` (exit 1) means the engines disagreed. `NOT MEASURED` (exit 2) names a setup failure, timeout, worker crash, or failed control or incomplete coverage.

The job log leaves out the failing signal. To replay it, we check out the failed commit on a Linux worker with GNU Octave `8.4.0` and FFmpeg, install the wheel as the workflow does, and pass the run ID. The driver's log and any report stay in the chosen directory:

```sh
uv run --locked --no-sync --no-build --with hypothesis==6.170.29 --with sortedcontainers==2.4.0 --with numpy==2.5.5 \
  python -I experiments/weekly/reference.py replay private-replay RUN_ID
```

## Limitations

- Differential agreement on 200 generated waveforms and 32 edge cases does not establish exhaustive equivalence over all possible PCM16 waveforms, nor does it establish claims about listener preferences or training utility.
- Unequal-length WAV pairs are excluded from equal-length differential scoring because pinned McGill `PQevalAudio.m:141` reads past EOF of the shorter stream while `torch2fmodel` rejects mismatched lengths with `ValueError`.

# Persistent GNU Octave differential fuzzing

We compare `torch2fmodel` against the pinned McGill `PQevalAudio` Basic `v1r0` archive (`SHA-256 3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`) with a persistent `octave-cli` reference worker and a `Hypothesis` differential fuzzing harness. We run the full harness outside PR CI, either against the installed wheel on GitHub Actions or against the checkout on a digest-pinned Modal CPU image (`ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18`, 8 vCPU, 16 GiB RAM, `octave=8.4.0-1build5`, `ffmpeg=7:6.1.1-3ubuntu5`, `torch==2.13.0+cpu`, `hypothesis==6.177.1`, `numpy==2.5.5`). PR CI checks the protocol, lifecycle, driver and path agreement offline.

## Architecture and IPC guardrails

- [`worker.m`](worker.m): Zero-logic persistent GNU Octave worker. It performs no scoring formulas, tolerances, or candidate comparisons. It evaluates pinned McGill `PQevalAudio` pairs and returns big-endian IEEE-754 binary64 hex words (`num2hex`) for `ADBB` and `AvgModDiff1B` along with echoed request IDs.
  - Pins `fftw('threads', 1)` and `fftw('planner', 'estimate')`, and reports both in its `READY` line. Octave 8.4.0 otherwise uses up to three FFTW threads, which changes the rounding of the 2,048-point FFT ([bisect](https://github.com/turian/verify2fmodel/issues/268#issuecomment-7823611582)).
  - Uses `page_screen_output(0)`, `more off`, `input('', 's')`, and `fflush(stdout)` to avoid non-TTY pipe hangs observed with `fgetl(stdin)` and `fgets(0)` on GNU Octave `8.4.0`.
  - Appends McGill subdirectories with `addpath(genpath(pwd), '-end')` so `--path` compatibility shims take precedence.
- [`protocol.py`](protocol.py): Standard-library IPC client (`PersistentOctaveWorker`), strict IEEE-754 hex codec, line-protocol parser, and forward/reverse order-permutation gate.
  - Uses POSIX pipe selectors and redirects `stderr` to a temporary file. We reject the line if that file has reached `max_stderr_bytes` when we check it, even when the first read completes the `READY` handshake. A single write can exceed the limit before we check it.
  - Fails closed at startup (`ProtocolError`) unless the worker `READY` handshake reports pinned GNU Octave `8.4.0`.
  - Verifies exact echoed request IDs on every reply and automatically restarts the worker on any `ERR` reply, protocol desync, timeout, unexpected EOF, or stderr-cap rotation. The driver exits with code 1 after any restart of the comparison worker except a stderr-cap rotation.
- [`mcgill.py`](mcgill.py): Downloads and SHA-256-verifies `PQevalAudio-v1r0.tar.gz`, stages Linux/Octave `8.4.0` shims (`wavread.m`, `PQModPatt.m`, `PQSpreadCB.m`), and constructs an isolated contaminated copy of `MOV/PQavgMOVB.m` for the state-leakage negative control.
- [`fuzz_driver.py`](fuzz_driver.py): Runs the four verification stages inside the Linux container: planted Octave warning triggers, state-leakage gate + planted contamination control, planted `Hypothesis` divergence controls (`ADBB` bias and detection exponent), and the adversarial + 200-example `Hypothesis` differential bug-hunt.
- [`modal_fuzz.py`](modal_fuzz.py): Stages `torch2fmodel/` from `--scorer-commit` and `experiments/octave-fuzz/` into an ephemeral Modal CPU sandbox. Dry-runs staging unless `--run` is passed. It installs only the wheels whose hashes [`requirements.lock`](requirements.lock) names.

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

## Active sweep

`--profile active` replaces the 200-example sweep's inputs with those in [`active_cases.py`](active_cases.py). In the broad sweep about one case in ten reaches the modulation average, which starts at frame 24. The active sweep places the reference around start, stop and warmup boundaries, delays the second channel, adds five-sample bursts that sum to 200 or 201, and uses quiet, clipped and nearly one-decibel changes. The run fails if fewer than half of its cases have nonzero values for both features. Its report counts distinct pairs, each unusual branch reached, and the generated input with the largest difference for each feature.

[The weekly workflow](../../.github/workflows/weekly.yml) runs 200 broad cases at seed `20260417`, then 100 broad and 120 active cases at a seed taken from the run ID. It pins a hash of the fixed sweep's generated inputs. Hypothesis draws constants from imported local modules and the harness source, so an unrelated edit can change those inputs. After an intended change, or a new Hypothesis version, we update the hash. We compare it after all three sweeps, so a stale hash fails the job but keeps the fresh results.

A failed sweep names one of these causes, with the commit and arguments that replay it: a divergence from McGill, low coverage, a timeout, a setup failure, an Octave worker crash, a failed control, or a scorer or driver error. The last one covers any other error outside the control stages, including a nonfinite score in the subnormal probe. A scorer that raises during a control stage appears as a failed control.

## Limitations

- Differential agreement on 200 generated waveforms and 32 edge cases does not establish exhaustive equivalence over all possible PCM16 waveforms, nor does it establish claims about listener preferences or training utility.
- Unequal-length WAV pairs are excluded from equal-length differential scoring because pinned McGill `PQevalAudio.m:141` reads past EOF of the shorter stream while `torch2fmodel` rejects mismatched lengths with `ValueError`.

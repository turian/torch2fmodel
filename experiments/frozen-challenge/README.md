# Frozen five-pair stereo waveform challenge

The [registered generator and criteria](https://github.com/turian-2027/2f-model/issues/111) and its [ten WAV hashes](https://github.com/turian-2027/2f-model/issues/111#issuecomment-7699684923) were published before the author or evaluator ran a scorer. Each case has 196,608 stereo PCM16 sample instants at 48 kHz. The five pairs share a single synthetic anchor.

The [installed-wheel workflow](../../.github/workflows/waveform-score.yml) checks the scorer against [pinned observations](../mcgill-reference/README.md) from all five pairs.

The [reference workflow](../../.github/workflows/mcgill-trace.yml) runs `python3 experiments/frozen-challenge/evaluate.py` with its existing input and output directories. The evaluator checks every decoded transform before invoking the pinned McGill Basic v1r0 driver in GNU Octave. Each pair is run from file origin in a new process, in A–E order. A second process observes the driver and must reproduce the two pristine-driver feature words. The April 2020 2f calibration is applied to those binary64 words.

The A/D comparison checks inclusive reference sample bounds and ordered retained frames. E must remove early admissions. The B/C comparisons check temporal coordinates, modulation eligibility, pooled detection decisions, two channels of modulation and weight, pooled probability and steps, both MOVs and both scores. Labels are exchanged for B. All compared float values use the registered symmetric absolute-plus-relative budget. Presenting unchanged A channel labels as B must expose a difference. The observer does not expose per-band signed errors, quantization cells, or stereo winner identities. The detection mask and first modulation-eligible frame are derived from the native pooled probability and warmup argument.

The workflow log includes scores, coordinates, the first control mismatch, source identifiers and WAV hashes. For replay on the worker, the complete observed traces are written under `$DEVBOX_OUT_DIR/frozen-challenge` as binary64 hex TSV (absolute frame, Mt1B L/R, Wt L/R, Pc, Qc) and JSON metadata. [Measurements and outstanding branches](https://github.com/turian-2027/2f-model/issues/111)

The native replay decodes each hashed WAV and calls both public CPU PyTorch entries. A second call through the same score path captures signed dB and truncation decisions, both channel winner sets including ties, filter and modulation branches, calibrated power and excitation, and the ordered reducer inputs. The observed and pristine scores must agree exactly. For the registered B/C comparisons the evaluator exchanges physical channel labels only for B. As a separate replication check it compares each case against the original driver's simultaneous captures using the pre-existing [six-pair stage budgets](https://github.com/turian-2027/2f-model/issues/93#issuecomment-7699635323). This leaves original-versus-Torch signed per-band equality unmeasured on these five files.

## Installed batch replay

We score A–E together at the default tile size of 16 frames. We compare the
actual FFT input for both streams with the decoded PCM at the original driver's
ordered read offsets, including preroll. All five recordings end after the
last 2,048-sample window. We check retained and eligible frames, the detection
mask, six ordered precursor columns, both MOVs, both scores and clipping
against the original observations using the [registered budgets](https://github.com/turian/torch2fmodel/issues/126).
For signed dB, the level branch, signed truncation and both stereo winner sets
(including ties), we compare batch with standalone CPU Torch on each retained frame.

Run from outside the checkout with the candidate wheel installed. The default
CPU command and optional CUDA command use the same tracked inputs.

```sh
env -u PYTHONPATH -u DEVBOX_OUT_DIR "$WHEEL_PYTHON" "$REPO/experiments/frozen-challenge/native.py" --device cpu
env -u PYTHONPATH -u DEVBOX_OUT_DIR "$WHEEL_PYTHON" "$REPO/experiments/frozen-challenge/native.py" --device cuda
```

The five pairs share one anchor, so the replay is narrow. A and C give identical
observations, all five scores lie strictly inside 0 to 100, and the trace compares
complete winner sets without counting how many ties each run reached. A deliberately
misassociated read plan is exercised by the
[separate batch matrix](https://github.com/turian/torch2fmodel/pull/221), not here.

A batch failure leaves the standalone scalar observations in the log. Each
`TORCH_CHALLENGE_MISMATCH` line names the pair and the `scalar` or `batch` path
before the first differing field.

A successful run prints `FROZEN_BATCH_ORIGINAL` and
`FROZEN_BATCH_SCALAR_BRANCHES` once per pair, then `FROZEN_BATCH_PASS` with
the device and frame counts. A CUDA run requires an available CUDA device.

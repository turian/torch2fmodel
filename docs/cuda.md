# CUDA verification and audit for torch2fmodel

We verify CUDA execution of `torch2fmodel` with an out-of-package audit harness
at [tools/cuda_audit.py](../tools/cuda_audit.py) and fast unit tests at
[tests/test_cuda_metric.py](../tests/test_cuda_metric.py).
[scripts/check_dist.py](../scripts/check_dist.py) verifies that both files stay
outside the published source distribution and wheel. On NVIDIA L4, all five
audit sections [passed](#modal-l4-verification-results). On
[two L4 GPUs](#repeating-the-two-device-audit), the first two aligned
Hessian-vector products on device 0 differed at 33,118 entries, with a peak
gap of 32,768 ULPs (about 2.585 × 10⁻²⁶ in absolute value). We have not yet
isolated the responsible operation.

## Execution scope

`torch2fmodel` executes on CUDA using pure PyTorch ATen and cuFFT operations
with zero custom CUDA C++ or NVRTC kernels. `tools/cuda_audit.py` scans
`torch2fmodel/` programmatically on every run to enforce this invariant.
Because the package contains no custom device kernels, custom-kernel
`compute-sanitizer` tools (`memcheck`, `racecheck` and `synccheck`) do not
apply. Our CUDA audit targets the failure modes that apply to pure ATen/cuFFT
pipelines and stateful TorchMetrics wrappers.

1. **Device-independent constants parity (`constants_parity`)** — Walks 23 items
   (15 tables, 6 wrapped constants and 2 state tensors) on CPU and CUDA and
   requires strictly `0 ULP`
   bitwise agreement (fail-closed, with no `xfail` or allowlist). Planted
   negative controls verify that the bitwise comparator catches 1-ULP shifts in
   `float32` and `float64` as well as `+0.0` versus `-0.0`.
2. **Uninitialized global-memory checks (`sanitizer_initcheck`)** — Runs
   `compute-sanitizer --tool initcheck --error-exitcode=42` with
   `PYTORCH_NO_CUDA_MEMORY_CACHING=1` so `torch.empty` calls `cudaMalloc`
   directly. A planted negative control reads an uninitialized `torch.empty`
   tensor and must exit `42` with `Uninitialized __global__ memory read`. The
   `torch2fmodel` workload exercises heterogeneous forward, 1st-order VJP,
   2nd-order HVP, and `TwoFModel` CUDA lifecycle and must exit `0` with
   `ERROR SUMMARY: 0 errors`.
3. **Deterministic NaN-fill uninitialized-read pass (`deterministic_nan_fill`)** —
   Enables `torch.use_deterministic_algorithms(True)` and
   `torch.utils.deterministic.fill_uninitialized_memory = True`, verifies with a
   planted control that `torch.empty` on CUDA is filled with `NaN`, and asserts
   that heterogeneous forward scores, 1st-order VJP gradients, 2nd-order HVP,
   and `TwoFModel.compute()` match the default CUDA run bit-for-bit (`0 ULP`)
   with zero non-finite entries.
4. **Heterogeneous-batch masked-backward isolation (`heterogeneous_200_batches`)** —
   Evaluates 200 seeded heterogeneous CUDA batches (1,200 lanes across mono and
   stereo layouts, `chunk_frames` in `{1, 3, 7, 16, 64}`, lengths from 2,048 to
   32,768 samples, and both `float32` and `float64` inputs) packing six lane
   classes together: silent, sub-boundary (`-75 dBFS`), short (`< 0.5 s`),
   hard-clipped (`±1.0`), single-silent-channel stereo, and normal active clips.
   A planted control confirms IEEE-754 `0.0 * NaN = NaN` is active on CUDA. Every
   batch must produce zero `NaN` or `Inf` values, exact `100.0` scores and exact
   `0.0` VJP/HVP on inactive lanes, and singleton-CUDA parity across forward,
   1st-order VJP, and 2nd-order HVP. The VJP and HVP must agree within an
   absolute difference of `1e-13` in both dtypes (no relative allowance), a
   threshold we chose from the [observed maxima](#gradient-tolerances).
5. **`TwoFModel` CUDA lifecycle and dtype-cast hardening (`two_f_model_cuda_lifecycle`)** —
   Exercises `TwoFModel` on CUDA across `update` (mixed `chunk_frames`),
   differentiable `forward` and `backward`, `compute`, `reset`,
   `load_state_dict` (CPU↔CUDA transfers, `assign=False` and `assign=True`,
   `float16`/`bfloat16`/`int32` widening past `float16`'s 65,504 limit, and
   atomic rejection of invalid checkpoints), `merge_state` (same-device CUDA and
   cross-device CPU↔CUDA without mutating the source), `MetricCollection`,
   `torch.amp.autocast`, and module dtype casts (`.half()`, `.bfloat16()`,
   `.float()`, `.double()`, `.to(dtype=...)`, `.to(device=..., dtype=...)`,
   `.to(tensor)`, `.set_dtype(...)`, `.type(...)`, and Lightning
   `bf16-true`/`16-true` parent-module casts under `torch.set_default_dtype`).
   Running totals remain `sum_score: torch.float64` and `total: torch.int64`
   while honoring device transfers and synchronizing `metric.device` with
   `metric.sum_score.device`.
6. **Inputs on a GPU other than the current one (`noncurrent_device`)** — Runs
   the two-GPU tests in
   [tests/test_cuda_multigpu.py](../tests/test_cuda_multigpu.py), which score
   inputs on `cuda:1` while `cuda:0` is current. They require results on the
   input's device, the current device left unchanged and `0 ULP` agreement with
   `cuda:0`. With one visible GPU the worker prints `CUDA_AUDIT_UNMEASURED`
   and lists the section under `unmeasured` in its summary.

The launcher's Modal sandbox has one GPU, so it leaves section 6 unmeasured,
and hosted CI has none. To measure it we run `python tools/cuda_audit.py
--worker` on a machine with two GPUs. We have not run section 6. The recorded
results below cover the first five sections.

## Running the audit

Without `--run`, host mode stages the requested commit via `git archive` and
prints the execution plan without allocating a GPU:

```sh
python tools/cuda_audit.py --commit HEAD
```

With `--run`, host mode launches one ephemeral Modal NVIDIA L4 sandbox on the
digest-pinned `pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44`
image (`Python 3.12.3`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`,
`torchmetrics 1.9.0`, `cuda-sanitizer-13-0=13.0.85-1`):

```sh
MODAL_PROFILE=turian python tools/cuda_audit.py --commit HEAD --run
```

The image checks NVIDIA's repository key package and the
`cuda-sanitizer-13-0` package, at one pinned version, against recorded SHA-256
digests. We read both digests from NVIDIA's package index and have not built
the image with these checks.

With `--run` the commit must be public on GitHub. The launcher accepts only an
L4 and a timeout of at most 600 seconds.

Inside an existing CUDA environment, pass `--worker` to run the six sections
directly without Modal.

## Modal L4 verification results

We record Modal GPU spend receipts on
[torchzimtohrli#229](https://github.com/turian/torchzimtohrli/issues/229).
An initial run of this harness caught live CPU-vs-CUDA constant-table drift
across device-constructed float64 lookup tables
([torch2fmodel#428](https://github.com/turian/torch2fmodel/issues/428)). The
drift reached 46 ULP on `power._calibrated_window` and 35 ULP on
`excitation._excitation_constants.gain`.
[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) resolved it
by constructing all fixed float64 lookup tables on CPU and caching them per
device.

We tested [commit `0c80e11`](https://github.com/turian/torch2fmodel/commit/0c80e11e6d057191eb5be37137d9bd5f6d57412e)
on NVIDIA L4 (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, host CPU `AVX512`).
The [run receipt](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7824332382)
identifies Modal app `ap-yWJx0yVPPWGnt52q3w0jrp` and sandbox
`sb-BCSLZEpfkCG47RdWihi4KF`. We observed exit code `0` and five passes.

- `constants_parity`: **passed** (`controls_ok: true`; all `23/23`
  items, which are 15 tables, 6 wrapped constants and 2 state tensors, match
  at strictly `0 ULP` between CPU and CUDA).
- `sanitizer_initcheck`: **passed** (0 custom kernels; planted `torch.empty`
  control caught with exit `42`; full `torch2fmodel` workload exited `0` with
  `0 errors`).
- `deterministic_nan_fill`: **passed** (planted `torch.empty` NaN-fill control
  confirmed; `0 ULP` bitwise match across forward, 1st-order VJP, 2nd-order HVP,
  and `TwoFModel.compute()`).
- `heterogeneous_200_batches`: **passed** across 200 batches / 1,200 lanes /
  400 inactive lanes (`0` NaN/Inf, `0` failures; exact `100.0` score and exact
  `0.0` VJP/HVP on inactive lanes; singleton CUDA parity within the
  thresholds of that commit across forward, 1st-order VJP, and 2nd-order HVP).
- `two_f_model_cuda_lifecycle`: **passed** across all 11 CPU and CUDA unit
  tests in [tests/test_cuda_metric.py](../tests/test_cuda_metric.py).

### Gradient tolerances

On [commit `9d0bdb4`](https://github.com/turian/torch2fmodel/commit/9d0bdb4b19381e4e23f95888b049f72ea8ab980a)
the same five sections passed on NVIDIA L4 with
[PyTorch 2.14.1+cu130](https://modal.com/apps/turian/main/ap-ynCMERqf2cqClQOIlN4TJq).
The largest differences between a batched lane and its singleton, over 1,200
lanes, were:

| Input dtype | Score | VJP | HVP |
| --- | --- | --- | --- |
| float64 | 2.84e-14 | 2.22e-15 | 2.22e-15 |
| float32 | 2.84e-14 | 0 | 0 |

We set the gradient threshold to `1e-13`, about 45 times the float64 maximum.
The score threshold stays at the `4e-8` budget of
[docs/verification.md](verification.md). One run on one device model does not
bound other GPUs or PyTorch builds.

## Repeating the two-device audit

On an approved controller with Modal 1.7.0 we stage a Git archive. This
dry run allocates no GPUs. The source line shows the requested commit and
whether the controller checkout had local edits. We exclude those edits
from the archive even when `worktree_dirty=true`.

```sh
python tools/multigpu_audit.py modal --commit HEAD --cells P0.1,P0.5 --timeout 180 --dry-run
```

For a bounded run on two L4 GPUs we remove `--dry-run` and retain the
`LEDGER` line together with the cell results. The default image is
`2.14.1+cu130`. We leave `2.13.0+cu126` and `2.15.0+cu132` unmeasured for
this comparison because changing the image would confound a repeat of
[the earlier run](https://github.com/turian/torch2fmodel/pull/489).

### CUDA graph replay after clearing constant tables

Before capturing a constant-table lookup, we run it eagerly once on CUDA.
This stages pinned CPU data for each key. Attempting a first lookup during
capture raises a warmup error. During capture, even a warm lookup copies
from pinned memory into the graph's allocation pool. Clearing the eager GPU
cache or evicting a key leaves the pinned source alive for replay. This
extra host-to-device transfer applies on each graph replay. The check covers
private constant-table lookups only. It makes no claim that an entire
scoring call supports CUDA graph capture.

```sh
MODAL_PROFILE=turian uv run --script tools/multigpu_audit.py modal --cells P0.3 --commit HEAD --timeout 120
```

We install a wheel built from the selected commit and check its package
files against the staged source. In a fresh process we require a warmup error
for seven keys across six helpers, then replay a marker in the same graph.
After warmup we capture the remaining-band counts from 109 down to 1. After
a clear and separately after FIFO eviction, we overwrite the retired buffer
with sevens, replay, restore and replay again. We hold the retired allocation
to make the overwrite deterministic. A control that borrows its address
must read the sevens while the real lookup still returns the original counts.
We run this on two GPUs because capture on device 1 must work with device 0
current. Hosted CPU checks cover the error and cache classification, with
live graph replay reserved for this bounded run.

### Device comparisons

We compare each `score_batch` Hessian-vector product with the first two
aligned calls. Each schedule specifies the current device at forward,
first backward and second backward, in that order. We also run the second
backward twice on one retained graph after the sweep. If only the first
call differs, the aligned schedule in the sweep must agree with the
second call. We retain the first changed element, the largest ULP gap and
both operands, since even a large ULP count can represent a small absolute
error near zero.

**MEASURED on [two L4 GPUs](https://modal.com/apps/turian/main/ap-fnNf7D8tR6fIyOz96df19y).**
At [the tested commit](https://github.com/turian/torch2fmodel/commit/99c51bd8b80ddbc03e74050693d72e4fcb8a188b)
the first two aligned calls on device 0 differed at 33,118 entries.
The peak at flat index 27,245 was 32,768 ULPs
(`0x1.d1865af7b0000p-48` to `0x1.d1865af7b8000p-48`), about
2.585 × 10⁻²⁶ in absolute value. On the next aligned call the maximum
gap to **each** earlier call was 64,384 ULPs. All seven shifted schedules
gave that same maximum. Device 1 showed zero ULPs throughout.
Both devices gave bitwise equal results when we repeated only the second
backward pass on a retained graph. This rules out a lone first-call
outlier and shows we can reproduce the difference without changing
devices. We have yet to isolate the responsible operation.

For the side-stream control we measure cache state before each call.
Clearing the GPU tables leaves the pinned CPU copies warm. We check both
that state and the fully warm state. We require a numerical mismatch or
a specific device fault in the mutation block. The separate `ldexp-repro`
command attempts all three probes and reports a nonzero exit on any
failed process or value mismatch.

## Limitations

- Passing these checks establishes numerical, memory-initialization, and
  state-management properties on the tested NVIDIA L4 / CUDA 13.0 environment.
  It does not establish ITU conformance, listener preference, or downstream
  training effectiveness.
- On one GPU, `tools/cuda_audit.py` exercises only the current CUDA device.
  Scoring on a non-current device had a fault in `torch.ldexp`
  ([torch2fmodel#435](https://github.com/turian/torch2fmodel/issues/435), since
  guarded) that the audit looks for only in section 6, which needs two visible
  GPUs and which we have not run.

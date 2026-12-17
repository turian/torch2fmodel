# CUDA verification and audit for torch2fmodel

We verify CUDA execution of `torch2fmodel` with an out-of-package audit harness
at [tools/cuda_audit.py](../tools/cuda_audit.py) and fast unit tests at
[tests/test_cuda_metric.py](../tests/test_cuda_metric.py). Both files stay
outside the published source distribution and wheel, verified by
[scripts/check_dist.py](../scripts/check_dist.py).

## Execution scope

`torch2fmodel` executes on CUDA using pure PyTorch ATen and cuFFT operations
with zero custom CUDA C++ or NVRTC kernels (`tools/cuda_audit.py` scans
`torch2fmodel/` programmatically on every run to enforce this invariant).
Because no custom device kernels exist in the package, custom-kernel
`compute-sanitizer` tools (`memcheck`, `racecheck`, and `synccheck`) do not
apply. Our CUDA audit targets the failure modes that apply to pure ATen/cuFFT
pipelines and stateful TorchMetrics wrappers:

1. **Device-independent constants parity (`constants_parity`)** — Walks all 23
   constant tables, cached spreading and retention tables, scalar constants,
   and `TwoFModel` state tensors on CPU and CUDA and requires strictly `0 ULP`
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
   1st-order VJP, and 2nd-order HVP.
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

## Running the audit

Without `--run`, host mode stages the requested commit via `git archive` and
prints the execution plan without allocating a GPU:

```sh
python tools/cuda_audit.py --commit HEAD
```

With `--run`, host mode launches one ephemeral Modal NVIDIA L4 sandbox on the
digest-pinned `pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44`
image (`Python 3.12.3`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`,
`torchmetrics 1.9.0`, `cuda-sanitizer-13-0`):

```sh
MODAL_PROFILE=turian python tools/cuda_audit.py --commit HEAD --run
```

Inside an existing CUDA environment, pass `--worker` to run the five sections
directly without Modal.

## Modal L4 verification results

We record Modal GPU spend receipts on
[torchzimtohrli#229](https://github.com/turian/torchzimtohrli/issues/229).
An initial run of this harness caught live CPU-vs-CUDA constant-table drift
across device-constructed float64 lookup tables
([torch2fmodel#428](https://github.com/turian/torch2fmodel/issues/428), up to
46 ULP on `power._calibrated_window` and 35 ULP on
`excitation._excitation_constants.gain`), which
[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) resolved by
constructing all fixed float64 lookup tables on CPU and caching them per
device.

After [torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429)
merged, all five audit sections pass on NVIDIA L4 (`PyTorch 2.14.1+cu130`,
`CUDA 13.0`, host CPU `AVX512`) with exit code `0`:

- `constants_parity`: **passed** (`controls_ok: true`; all `23/23` constant
  tables, cached spreading/retention tables, scalar constants, and `TwoFModel`
  state tensors match at strictly `0 ULP` between CPU and CUDA).
- `sanitizer_initcheck`: **passed** (0 custom kernels; planted `torch.empty`
  control caught with exit `42`; full `torch2fmodel` workload exited `0` with
  `0 errors`).
- `deterministic_nan_fill`: **passed** (planted `torch.empty` NaN-fill control
  confirmed; `0 ULP` bitwise match across forward, 1st-order VJP, 2nd-order HVP,
  and `TwoFModel.compute()`).
- `heterogeneous_200_batches`: **passed** across 200 batches / 1,200 lanes /
  400 inactive lanes (`0` NaN/Inf, `0` failures; exact `100.0` score and exact
  `0.0` VJP/HVP on inactive lanes; singleton CUDA parity within strict
  tolerances across forward, 1st-order VJP, and 2nd-order HVP).
- `two_f_model_cuda_lifecycle`: **passed** across all 11 CPU and CUDA unit
  tests in [tests/test_cuda_metric.py](../tests/test_cuda_metric.py).

## Limitations

- Passing these checks establishes numerical, memory-initialization, and
  state-management properties on the tested NVIDIA L4 / CUDA 13.0 environment.
  It does not establish ITU conformance, listener preference, or downstream
  training effectiveness.

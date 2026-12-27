# Qualifying the release wheel on CUDA

We use the wheel produced by the release build, the SHA-256 recorded by that build and
the full commit containing the verification harnesses. The launcher stages these inputs
locally by default. Use a revision including the [five-case batch challenge](https://github.com/turian/torch2fmodel/pull/228).
The mounted archive contains the harnesses and frozen observations. Staging rejects a wheel
whose bytes differ from the recorded digest, and a qualification revision whose frozen
challenge cannot run on CUDA. The [build job](../../.github/workflows/waveform-score.yml)
rehearses both rejections on CPU with its freshly built wheel.
The scorer is installed offline from the supplied wheel into an empty directory. The
worker fetches the published AudioLabs corpus and checks it against pinned hashes.

From the checkout, with Python 3.11 or later, stage a candidate with:

~~~sh
python3 experiments/cuda/modal_wheel.py --wheel "$wheel" --sha256 "$wheel_sha256" --commit "$commit"
~~~

For a funded run, use that command with the Modal SDK (reference launcher version 1.7.0) and append
`--run`. By default the launch uses `--gpu A100-40GB` (`cc=8.0`), `--image-profile cu126`
(the pinned PyTorch 2.13.0+cu126 image), at most two CPU cores, 16 GiB, and a 300-second
sandbox timeout. Supported `--gpu` SKUs are `T4` (`7.5`), `A10` (`8.6`), `A100-40GB` (`8.0`),
`L40S` (`8.9`), `H100!` (`9.0`), `H200` (`9.0`), `B200` (`10.0`), `B300` (`10.3`), and
`RTX-PRO-6000` (`12.0`). Pre-Blackwell GPUs default to `--image-profile cu126` and accept
explicit `--image-profile cu130` (pinned PyTorch 2.14.1+cu130). Blackwell GPUs (`B200`, `B300`,
`RTX-PRO-6000`) default to and require `--image-profile cu130`. The worker enforces the
requested model name, model-specific GiB range, compute capability and pinned Torch/CUDA versions.
We allow for driver reservations in the memory ranges in [check_wheel.py](check_wheel.py).
An 80 GB A100 or A30 cannot stand in for the 40 GB A100, and an H200 cannot stand in for
`H100!`. `--matrix` replaces `--gpu` and attempts every release row once, as the
[release runbook](../../docs/release.md#which-gpus-must-each-release-run-on) describes.
[`pypi_check.py`](pypi_check.py) checks a
[published package](../../docs/release.md#check-the-published-package-on-gpus). Use the launcher from the same revision as the worker for historical replays,
since older workers lack the `--gpu` argument. We record the observed GPU name,
VRAM, compute capability, SM count, driver version, `torch.__version__`, `torch.version.cuda`,
and `torch.cuda.get_arch_list()` in its JSON header. Each invocation makes one
attempt and terminates the sandbox. Save stdout, the exit status and Modal app ID with
the release receipt. A successful run exercises the six historical traces, all 182
published comparisons, five frozen asymmetric challenges (763 retained frames),
batch controls, cross-item gradients and the sustained-tie and asymmetric gradient probes.
The sustained per-sample discrepancy has its own result.

The [earlier A100 receipt](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929)
covers the predecessor package. We need a passing run on the identified release wheel
to claim CUDA qualification for those bytes. The [release environment decision](https://github.com/turian/torch2fmodel/issues/136)
records the scope and funding requirement.

## Checking the installed wheel on two L40S devices

To test [device isolation](https://github.com/turian/torch2fmodel/issues/397), we separately pin
the release metadata and synthetic tests (`--commit`) and the probe (`--probe`). We stage
only those files and the wheel. From the probe revision, run

~~~sh
uv run --script experiments/cuda/modal_isolation.py --wheel "$wheel" --sha256 "$wheel_sha256" \
  --commit "$release_commit" --probe "$(git rev-parse HEAD)"
~~~

Append `--run` for one funded attempt on two L40S devices with four CPU cores,
16 GiB host memory and a 180-second sandbox timeout. We use the cu130 image above
with TorchMetrics 1.9.0 and install the wheel offline. Keep the `ISOLATION` JSON,
`LEDGER` and test output together. The public synthetic probe complements the
corpus qualification and covers only this wheel, fixture and runtime.

We score a stereo batch with two active items and one silent item. For each target we
make the other device current, clear the target cuFFT cache, then compare synchronized
snapshots around scoring and differentiation. We require new allocations and cuFFT
plans on the target, unchanged peer plan count, live and reserved bytes and cumulative
PyTorch allocation count. A temporary peer allocation must fail the same check.
These counters exclude allocations outside PyTorch's allocator and cannot detect
plan replacement at constant cache size.

We compare float64 scores and gradient bytes in both directions under eager execution,
non-reentrant checkpointing and bfloat16 autocast, then repeat on device 1 with TF32
allowed for matmul and cuDNN. We also run the release multi-GPU suite and the metric
cast and autocast test. We sample `/proc/self/maps` before import, after installation,
before scoring, inside and after forward and backward. A mapping already present
before scoring gives no evidence that Jiterator loaded the library during scoring.
The snapshots cannot establish whether any kernel was compiled.

## Diagnosing the frozen detection branches

For a funded diagnostic on the same wheel and image, use the harness commit
from [the frame-84 investigation](https://github.com/turian/torch2fmodel/issues/256).
The extra flag selects the five frozen pairs only.

~~~sh
python3 experiments/cuda/modal_wheel.py --wheel "$wheel" --sha256 "$wheel_sha256" \
  --commit "$harness_commit" --diagnose-frozen --run
~~~

`DETECTION_CENSUS` lists each changed absolute frame, channel and band for CPU
batch and CUDA batch compared with CPU scalar. It includes the three-way sign
and the strict positive test used to select the detection exponent.
`DETECTION_WITNESS` records binary64 operands at each CUDA sign difference.
`replay_signed` re-evaluates the same detector inputs on the opposite device.
`DETECTION_OUTPUTS` gives maximum per-band and pooled differences and the two
MOVs, raw score and clipped score, in that order.
`DETECTION_DIAGNOSIS_COMPLETE` marks a completed census even if differences
are present. The qualification command above still fails a branch mismatch.

## Rerunning the CUDA stress tests

`tests/test_cuda_stress.py` holds the CUDA stress battery of
[the CUDA catalog](https://github.com/turian/torch2fmodel/issues/347). One CPU CI job
runs it against the installed wheel with `TORCH2FMODEL_STRESS_DEVICE=cpu`. That
exercises the harness and its controls, skips the two CUDA memory tests and says
nothing about CUDA kernels. A rented-GPU run tests source at a commit, not the
release wheel, and is not CUDA qualification. `modal_stress.py` runs it on one
A100-40GB with the same image, two CPU cores, 16 GiB and 300-second limit as the
wheel launcher. It stages `torch2fmodel/` from `--commit` and the tests from
`--harness`, which defaults to `HEAD`. A pull request head can therefore be
checked against these tests before it contains them. Fetch a head first with
`git fetch origin pull/N/head:refs/remotes/origin/pr/N`. The launcher refuses a
scorer or harness commit that no remote-tracking ref contains; `--allow-unpushed`
admits a local mutant on the Modal route. Run from this directory with the Modal SDK:

~~~sh
python modal_stress.py --commit "$scorer_commit" --run
python modal_stress.py --commit "$scorer_commit" --gpu none --run   # CPU-only dry run
python modal_stress.py --commit "$scorer_commit" --platform hf --run  # one T4 on Hugging Face Jobs
~~~

Optional trailing arguments select unittest targets, such as
`tests.test_cuda_stress.CudaStress.test_ambient_state`. The Hugging Face route
downloads both commits from GitHub, so they must be pushed. It always rents a T4
and refuses `--gpu`. It has never completed a run: our token lacked the
`job.write` permission and the request failed with HTTP 403. Each test prints
`STRESS` lines with its measurements before it asserts. The worker prints the
device, driver, CUDA runtime, Torch build and precision and determinism flags
first and a `STRESS_RESULT` summary last. It fails on any GPU other than the one we
asked for, and when every test was skipped. The launcher prints a `LEDGER` line
with the application, start time, exit status and wall time. Record that line and the
stdout with the catalog.

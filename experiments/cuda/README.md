# Qualifying the release wheel on CUDA

We use the wheel produced by the release build, the SHA-256 recorded by that build and
the full commit containing the verification harnesses. The launcher stages these inputs
locally by default. The mounted archive contains the harnesses and frozen observations.
The scorer is installed offline from the supplied wheel into an empty directory. The
worker fetches the published AudioLabs corpus and checks it against pinned hashes.

From the checkout, with Python 3.11 or later, stage a candidate with:

~~~sh
python3 experiments/cuda/modal_wheel.py --wheel "$wheel" --sha256 "$wheel_sha256" --commit "$commit"
~~~

For a funded run, use the same invocation with the installed Modal SDK and append
`--run`. The launch uses one A100-40GB, at most two CPU cores, 16 GiB, a 300-second
sandbox timeout and the pinned PyTorch 2.13.0+cu126 image. Each invocation makes one
attempt and terminates the sandbox. Save stdout, the exit status and Modal app ID with
the release receipt. A successful run exercises the six historical traces, all 182
published comparisons, batch controls, cross-item gradients and the sustained-tie and
asymmetric gradient probes. The sustained per-sample discrepancy has its own result.

The [earlier A100 receipt](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929)
covers the predecessor package. We need a passing run on the identified release wheel
to claim CUDA qualification for those bytes. The [release environment decision](https://github.com/turian/torch2fmodel/issues/136)
records the scope and funding requirement.

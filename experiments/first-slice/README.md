# First implementation and checks

**Execution is pending a compatible warm worker.** The [devbox issue](https://github.com/turian-2027/devbox/issues/1271) records the controller limitation and pool inventory.

The first public function accepts two already-computed, same-shape CPU float64 tensors. For example, `twof.score_from_features(avg_mod_diff_1b, adb_b).clipped` returns the April 2020 AudioLabs score in [0, 100]. The same call exposes the raw score. Only the two-feature head participates in autograd in this slice.

| Component | Question the worker checks |
|---|---|
| [Native PyTorch](torch_smoke.py) | Do five independent calibration anchors match? Can a centered finite difference detect a deliberately detached ADBB input? Does an independent unwindowed 2,048-point RFFT produce its analytic spectrum? |
| [Borrowed stereo Rust](rust/src/lib.rs) | Do the publications interpretation and McGill v1r0 pick their predicted starts on the same PCM16 inputs? Do the tests catch admitting equality and skipping four overlapping samples? |
| [Lean](lean/PcmBounds.lean) | For every finite aligned stereo PCM16 input, does channel exchange preserve all qualifying complete window starts and the inclusive bounds? The kernel prints axiom dependencies. |
| [Original McGill on Octave](mcgill/README.md) | What does the original implementation actually do on the 1504/4096 stereo and short-prefix witnesses? The driver records its sample and frame evidence. |

The PyTorch check runs independently on a warm plain `python` worker with `make test`, the existing hash-locked environment, and an empty seed directory. The Rust and Lean checks need a warm worker with the opt-in `lean` profile. The seed directory contains one empty file named `first-slice`. Inside that worker the admitted `make torchlean-smoke` entry checks both formal implementations and runs the same PyTorch smoke as `make test`. It uses stock Lean. Stage verdicts are in `first-slice.jsonl` and each stage has its own log. A Cargo mutation passes only when the named test fails with its expected signature.

The McGill check uses the [native-audio worker and data recipe](mcgill/README.md). Submit each job only through a devbox path that can claim an existing worker of the appropriate profile and return pending when none are ready. An ordinary pool-preferred run can fall back to creating a VM. Jobs wait when warm capacity is unavailable.

The Lean theorem concerns its publication-derived scanner. Establishing that the Rust implementation refines this definition requires a separate extraction and proof. Neither the theorem nor the RFFT control establishes waveform-score equivalence.

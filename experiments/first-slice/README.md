# First implementation and checks

The [GitHub Actions workflow](../../.github/workflows/first-slice.yml) runs three independent checks on Blacksmith Ubuntu 24.04 x86-64 runners. The PyTorch job uses the pinned 2.13.0 CPU wheel, the formal job uses Rust 1.96.0 and Lean 4.36.0, and the reference job runs the digest-checked McGill release under Octave. Each job writes its numerical results or proof output to its log. The warm devbox recipe is also available below.

The first public function accepts two already-computed, same-shape CPU float64 tensors. For example, `twof.score_from_features(avg_mod_diff_1b, adb_b).clipped` returns the April 2020 AudioLabs score in [0, 100]. The same call exposes the raw score. Only the two-feature head participates in autograd in this slice.

| Component | Question the worker checks |
|---|---|
| [Native PyTorch](torch_smoke.py) | Do five independent calibration anchors match? Can a centered finite difference detect a deliberately detached ADBB input? Does an independent unwindowed 2,048-point RFFT produce its analytic spectrum? |
| [Borrowed stereo Rust](rust/src/lib.rs) | Do the publications interpretation and McGill v1r0 pick their predicted starts on the same PCM16 inputs? Do the tests catch admitting equality and skipping four overlapping samples? |
| [Lean](lean/PcmBounds.lean) | For every finite aligned stereo PCM16 input, does channel exchange preserve all qualifying complete window starts and the inclusive bounds? The kernel prints axiom dependencies. |
| [Original McGill on Octave](mcgill/README.md) | What does the original implementation actually do on the 1504/4096 stereo and short-prefix witnesses? The driver records its sample and frame evidence. |

### Replaying reference features in PyTorch

The plain Python worker can also exercise the head on features already extracted on devbox. The first replay uses the six pairs from the original McGill reducer running under Octave. The second uses the 182 audioeval-rs pairs, which include the same six recordings. The features come from the named implementations. The three-decimal targets come from AudioLabs. The replay compares all raw scores, including identities whose published score clips to 100. [McGill feature receipt](../six-pairs/results/native-retry-ef65456.jsonl) · [SASSEC feature receipt](../six-pairs/results/sassec-182-79007e9.jsonl)

For each row, an independent rational calculation treats the archived binary64 inputs and the published decimal coefficients as exact. The proposed worker check allows an absolute raw-score error of `1e-12` against that calculation and against the archived raw score. It requires each identity to clip to exactly 100. For each interior pair it also checks that the entire allowed error interval stays inside the published rounding bin. Clipping to [0, 100] can only reduce the error. These checks cover arithmetic downstream of the supplied features. They leave frame selection, feature extraction and waveform gradients open.

From the **archived Rust outputs**, the closest interior recording to a rounding boundary is `orig/nodrums_inst_sim_1.wav` against `Algo3/nodrums_inst_sim_1.wav`. Its stored score of 38.24050130825078 lies 0.00000130825078 above the 38.2405 boundary for the published 38.241. The Torch run will independently report the closest pair using its exact rational reference and the maximum observed raw error. [Archived values](../six-pairs/results/sassec-182-79007e9.jsonl)

### Running on warm workers

The standalone PyTorch check uses a plain `python` worker at size `small`, with `make test` and the existing hash-locked environment. All its feature inputs are committed. The normal devbox job log captures the stage verdicts and the numerical JSON output. Passing even an empty seed directory selects a different controller path that requires cold provisioning in the installed release. [Controller source](https://github.com/turian-2027/devbox/blob/8e5d17d0d1ee5506c8eeaa8b32b418bd946e3f85/cmd/devbox/run.go)

Once the installed controller advertises `-warm-only`, use the following command.

```sh
devbox run -warm-only -workload python -size small -src "$twof_src" \
  -expect os=debian-13,tool=go,tool=python3,tool=uv "turian-2027/2f-model@$sha" -- make test
```

Blacksmith CI runs the Rust, Lean and McGill jobs under the organization account. To replay them on a warm devbox, the controller must admit the transferred name `turian-2027/2f-model` for the specialized workload and provide compatible saved-data support. Their seed directory contains one empty file named `first-slice`. The admitted `make torchlean-smoke` entry checks both formal implementations and runs the same PyTorch smoke as `make test`. It uses stock Lean. Stage verdicts are in `first-slice.jsonl` and each stage has its own log. A Cargo mutation passes only when the named test fails with its expected signature.

The McGill check uses the [native-audio worker and data recipe](mcgill/README.md). Submit each job only through a devbox path that can claim an existing worker of the appropriate profile and return pending when none are ready. An ordinary pool-preferred run can fall back to creating a VM. Jobs wait when warm capacity is unavailable.

The Lean theorem concerns its publication-derived scanner. Establishing that the Rust implementation refines this definition requires a separate extraction and proof. Neither the theorem nor the RFFT control establishes waveform-score equivalence.

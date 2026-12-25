# First implementation and checks

In the [run of 14 December 2026](#measured-on-blacksmith-14-december-2026), the PyTorch score head reproduced every published score from six McGill feature pairs and 182 audioeval-rs feature pairs. Original McGill under Octave confirmed all five predeclared stereo witnesses. The [implementation status](../../README.md#implementation-status) summarizes the scope of the measurements and proofs.

The [GitHub Actions workflow](../../.github/workflows/first-slice.yml) runs two independent checks on Ubuntu 24.04 x86-64 runners (GitHub-hosted). The PyTorch job uses the pinned 2.13.0 CPU wheel and the reference job runs the digest-checked McGill release under Octave. All formal Rust and Lean verification now runs in [verify2fmodel](https://github.com/turian/verify2fmodel). Each job writes its numerical results to its log. The warm devbox recipe is also available below.

The calibration function accepts two already-computed, same-shape CPU or CUDA float64 tensors. For example, `torch2fmodel.score_from_features(avg_mod_diff_1b, adb_b).clipped` returns the April 2020 AudioLabs score in [0, 100]. The same call exposes the raw score. The separate temporal-spreading check exercises autograd across two frames of supplied per-band excitations.

| Component | Question the worker checks |
|---|---|
| [Native PyTorch](torch_smoke.py) | Do five independent calibration anchors match? Can a centered finite difference detect a deliberately detached ADBB input? Does an independent unwindowed 2,048-point RFFT produce its analytic spectrum? |
| [PyTorch temporal spreading](temporal/README.md) | Does carrying the filtered excitation state reproduce both original Octave outputs on the next frame? Does detaching that state erase a measured cross-frame gradient? |
| [Borrowed stereo Rust (verify2fmodel)](https://github.com/turian/verify2fmodel/blob/main/formal/rust/src/lib.rs) | Do the publications interpretation and McGill v1r0 pick their predicted starts on the same PCM16 inputs? Do the tests catch admitting equality and skipping four overlapping samples? |
| [Lean (verify2fmodel)](https://github.com/turian/verify2fmodel/blob/main/formal/lean/PcmBounds.lean) | For every finite aligned stereo PCM16 input, does channel exchange preserve all qualifying complete window starts and the inclusive bounds? The kernel prints axiom dependencies. |
| [Original McGill on Octave](mcgill/README.md) | What does the original implementation actually do on the 1504/4096 stereo and short-prefix witnesses? The driver records its sample and frame evidence. |

The standalone Lean module also characterizes the first reported start. For any finite stereo reference and natural index `i`, `starts_head_some_iff` says the first result is `i` exactly when its five-sample window qualifies and every earlier window fails. `starts_head_none_iff` characterizes the absence of any qualifying window. Both statements reuse the scanner’s per-window predicate and quantify over positions independently of its traversal. The first theorem reports `propext`, `Classical.choice` and `Quot.sound`. The second reports `propext` and `Quot.sound`. The connection from a generated Rust scanner to these statements requires a separate refinement. [Theorems and audit](https://github.com/turian/verify2fmodel/blob/main/formal/lean/PcmBounds.lean)

### Replaying reference features in PyTorch

The plain Python worker can also exercise the head on features already extracted on devbox. The first replay uses the six pairs from the original McGill reducer running under Octave. The second uses the 182 audioeval-rs pairs, which include the same six recordings. The features come from the named implementations. The three-decimal targets come from AudioLabs. The replay compares all raw scores, including identities whose published score clips to 100. [McGill feature receipt](../six-pairs/results/native-retry-ef65456.jsonl) · [SASSEC feature receipt](../six-pairs/results/sassec-182-79007e9.jsonl)

For each row, an independent rational calculation treats the archived binary64 inputs and the published decimal coefficients as exact. The worker check allows an absolute raw-score error of `1e-12` against that calculation and against the archived raw score. It requires each identity to clip to exactly 100. For each interior pair it also checks that the entire allowed error interval stays inside the published rounding bin. Clipping to [0, 100] can only reduce the error. These checks cover arithmetic downstream of the supplied features. They leave frame selection, feature extraction and waveform gradients open.

From the **archived Rust outputs**, the closest interior recording to a rounding boundary is `orig/nodrums_inst_sim_1.wav` against `Algo3/nodrums_inst_sim_1.wav`. Its stored score of 38.24050130825078 lies 0.00000130825078 above the 38.2405 boundary for the published 38.241. The Torch replay independently identified the same pair using its exact rational reference. [Archived values](../six-pairs/results/sassec-182-79007e9.jsonl)

### Measured on Blacksmith, 14 December 2026

The three jobs ran in parallel on separate four-vCPU Ubuntu 24.04 x86-64 runners. The longest job took 65 seconds from job start to completion. The numerical receipt includes the PR head, GitHub’s tested merge commit, the five calibration outputs, the proof audit and the five stereo observations. [Workflow run](https://github.com/turian-2027/2f-model/actions/runs/49215899305) · [Machine-readable results](results/blacksmith-49215899305.json)

| Source of the two input features | Rows passing the PyTorch head | Largest raw difference from archived score | Largest raw error against rational arithmetic | Largest clipped difference from published three-decimal score |
| --- | ---: | ---: | ---: | ---: |
| Original McGill v1r0 under Octave | 6/6 | 0 | 1.3442 × 10⁻¹⁴ | 0.000484710 |
| audioeval-rs on SASSEC | 182/182 | 7.1054 × 10⁻¹⁵ | 1.6187 × 10⁻¹⁴ | 0.000498692 |

All interior scores rounded as published and every identity clipped to exactly 100. On a synthetic interior example, autograd gave a feature-space directional derivative of 21.30874410161418, versus 21.308744101631305 by centered differences. Deliberately detaching ADBB gave −0.4073358983858212 and failed the same check. A separate unwindowed RFFT control matched its analytic spectrum on all 1,025 bins. [PyTorch job](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153596)

Rust passed eight scanner tests. Changing the threshold from `>` to `>=` failed the strict-threshold test. Dropping four overlapping samples failed the overlap test. Stock Lean 4.36.0 checked that exchanging the channels preserves qualifying windows, their starts and the resulting inclusive bounds for the specified complete-window scanner. Each of those three theorems uses only propositional extensionality. The signed-minimum example has no axiom dependencies. A proof connecting the Rust implementation to this Lean definition was open in this run. [Later refinements](#what-has-been-proved-about-the-rust-since) cover parts of it. [Formal job](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153417)

Original McGill v1r0 under Octave confirmed all five predeclared stereo witnesses. The two 1504-onset cases retained 31 frames. Moving the right onset to 4096 with the left active from zero retained 32. Appending one right-channel impulse to the eight-sample prefix moved the helper’s start from 0 to 4. Together these distinguish the channel-boundary rule from the frame-retention rule and give us a regression test for each. [Fixture-level observations](mcgill/README.md) · [Original McGill job](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153089)

### Why a single impulse distinguishes the hop boundary

With a silent right channel, a 2048-sample left channel containing +201 at samples 1024 through 1028 first qualifies at **1020**. Keeping +201 only at sample 1028 moves the first qualifying window to **1024**. Both onsets belong to frame 0 under the earliest-overlapping-frame rule. In [verify2fmodel](https://github.com/turian/verify2fmodel/blob/main/formal/lean/PcmBounds.lean), stock Lean proves both earliest indices for the full fixtures (`five201At1024` and `single201At1028`) by induction on the silent prefix, and the Rust suite exercises nearby block-edge onsets (`onsets_near_block_edges`). In the archived pre-prune baseline at [`95d8be29`](https://github.com/turian/torch2fmodel/tree/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1), the independent frame oracle and Rust differential test checked both exact inputs. CI also replaced the frame calculation with the unadjusted hop in an isolated copy of the Rust crate (`frame-hop-mutant`, tracked in [verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311) and ported in [verify2fmodel#313](https://github.com/turian/verify2fmodel/pull/313)). In that copy the five-loud-sample fixture passed, and then the isolated impulse failed specifically on frame 1 versus frame 0. [Archived regression test](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/rust/tests/differential.rs) · [verify2fmodel Rust suite](https://github.com/turian/verify2fmodel/tree/main/formal/rust/tests)

### Matched Rust test baseline

The [archived differential tests](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/rust/tests/differential.rs) (now maintained in [verify2fmodel](https://github.com/turian/verify2fmodel/tree/main/formal/rust/tests)) exercise the same scalar predicate and borrowed publications scanner as the [Rust-to-Lean trial](https://github.com/turian/verify2fmodel/tree/main/formal/aeneas). The independent oracle uses signed 64-bit magnitudes, searches channel windows separately, and enumerates candidate frames on the fixed file-origin grid. [Preregistered inputs and expected failures](https://github.com/turian-2027/2f-model/issues/17)

The scalar comparison exhausts a nine-value alphabet over five coordinates, and separately varies each single coordinate over every PCM16 value with the other four zero. The scanner comparison exhausts stereo sequences of length zero through six over four stereo sample pairs, then places competing onsets around hop and block boundaries out to sample 4096. This gives 59,049 scalar product cases, 327,680 single-coordinate cases, 5,461 short stereo cases and 104 placed stereo onsets, before the fixed controls. These counts include overlapping inputs across families. Separate fixed cases cover threshold sums 199, 200 and 201, the signed minimum, unequal channel lengths, a start at sample one, and a right-only hit.

In the archived pre-prune baseline at [`95d8be29`](https://github.com/turian/torch2fmodel/tree/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1), the four matched controls changed the threshold comparison, wrapped the absolute value before widening, skipped alternate candidate windows, and ignored the right channel. Each exited Cargo with a failing differential test and reported its preregistered witness. The harness then restored the original threshold code in the same working copy and verified that the same scalar test passed using the existing Cargo target. The threshold mutation is now enforced in [verify2fmodel](https://github.com/turian/verify2fmodel/blob/main/.github/workflows/boundaries.yml), while the remaining matched mutants and restore check are tracked in [verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311). Stage durations measured subprocess wall time including Cargo compilation where applicable. The restoration time measured mechanical reverification, with human diagnosis and repair effort unmeasured. The comparisons exercise finite test domains. They leave arbitrary sample tuples and arbitrary-length scans to the refinement proof.

### Running on warm workers

The standalone PyTorch check uses a plain `python` worker at size `small`, with `make test`. Outside GitHub Actions, `experiments/first-slice/run.py` synchronizes the repository's locked `uv.lock` environment into a temporary virtual environment via `uv sync --locked --no-default-groups --no-install-project` before running `torch_smoke.py` and `replay_torch.py` (on GitHub Actions, it uses the already-synchronized `locked-python` interpreter). All its feature inputs are committed. The normal devbox job log captures the stage verdicts and the numerical JSON output. Passing even an empty seed directory selects a different controller path that requires cold provisioning in the installed release. [Controller source](https://github.com/turian-2027/devbox/blob/8e5d17d0d1ee5506c8eeaa8b32b418bd946e3f85/cmd/devbox/run.go)

Use this example when the installed controller supports `-warm-only` and admits the repository. The Make target invokes `experiments/first-slice/run.py --torch-only`, which runs `uv sync --locked` on the devbox worker.

```sh
devbox run -warm-only -workload python -size small -src "$twof_src" \
  -expect os=debian-13,tool=python3,tool=uv "turian/torch2fmodel@$sha" -- make test
```

GitHub-hosted Linux runners execute the PyTorch and McGill checks here, while [verify2fmodel](https://github.com/turian/verify2fmodel) runs the Rust and Lean verification workflows.

The McGill check uses the [native-audio worker and data recipe](mcgill/README.md). Submit each job only through a devbox path that can claim an existing worker of the appropriate profile and return pending when none are ready. An ordinary pool-preferred run can fall back to creating a VM. Jobs wait when warm capacity is unavailable.

### What has been proved about the Rust since

The 14 December run left the connection between the Rust and its Lean definition open. We first proved parts of it later in this repository's [archived study](https://github.com/turian/torch2fmodel/tree/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas). verify2fmodel now checks two results about Rust that it extracts into Lean, as read at commit [`e7878b5`](https://github.com/turian/verify2fmodel/commit/e7878b5f2ef0039ec99859741353926af861633c):

* The [five-sample activity gate](https://github.com/turian/verify2fmodel/blob/e7878b5f2ef0039ec99859741353926af861633c/formal/aeneas/GateRefinement.lean) accepts a PCM16 window exactly when its magnitudes sum to more than 200.
* Its [scan proofs](https://github.com/turian/verify2fmodel/blob/e7878b5f2ef0039ec99859741353926af861633c/docs/scanner.md) cover the publication reading's onset on aligned channels, its inclusive end when the caller supplies both channels reversed, and the historical rule's forward start on aligned channels of at least five samples. The proofs trust the pinned translation and primitive semantics.

The historical upper endpoint, the final retained frame indices, the installed PyTorch code and the signal processing are outside these proofs. Neither they nor the RFFT control establishes waveform-score equivalence.

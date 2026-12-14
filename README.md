# 2f-model

A correctness-first PyTorch port of the April 2020 AudioLabs 2f calibration for McGill's Basic auditory model. Use `twof.features(reference, test)` for the two unrounded features and `twof.score(reference, test)` for the raw and clipped scores. The [waveform API](experiments/first-slice/waveform/README.md) accepts aligned, channel-first 48 kHz PCM on CPU. The reference uses signed int16 counts. The test also accepts continuous float64 amplitudes in the same units. On six historical waveform pairs, all 2,748 retained frame indices and detection decisions matched McGill, and the largest raw-score difference was 1.43 × 10⁻¹⁴ points. [Six-pair receipt](https://github.com/turian-2027/2f-model/pull/119#issuecomment-7699931820)

## Implementation status

Audited December 14, 2026 at [`901c787`](https://github.com/turian-2027/2f-model/commit/901c7876beeb5f1ffcfef6730fea2f2555ebab9e). The McGill rows target historical replication at 48 kHz. The publication row targets a separately frozen interpretation of complete five-sample windows. Each evidence link identifies the revision or job that established the result. [Finish lines and warning signs](research/next-port-and-fuzzing.md#finish-lines-and-warning-signs) · [Work and results since this snapshot](https://github.com/turian-2027/2f-model/issues/74)

| Stage and profile | What the evidence establishes | Remaining gap |
| --- | --- | --- |
| PCM16 bounds, publication reading | Lean refines the extracted Rust five-sample gate and lower-bound scan on aligned channels. The upper-bound theorem covers the inclusive endpoint or absence given correctly reversed slices. [Lower bound](experiments/first-slice/aeneas/paper/README.md) · [Upper bound and 32 native replays](https://github.com/turian-2027/2f-model/pull/57#issuecomment-7697768456) | WAV decoding and the native caller's buffer reversal sit outside the upper theorem. |
| [PCM16 frame selection](twof/frames.py), McGill | Torch matched Octave's endpoints and ordered retained indices on 12 probes, 32 structured cases and six SASSEC pairs. The six pairs contain 2,748 retained indices across five distinct references. [Six pairs](https://github.com/turian-2027/2f-model/pull/50#issuecomment-7696816592) · [Structured cases](https://github.com/turian-2027/2f-model/pull/49#issuecomment-7696942109) | A universal refinement of the historical block selector remains open. |
| [Calibrated spectral power](twof/power.py), McGill | On one supplied 2,048-sample frame, Torch met the per-bin Octave tolerance on all 1,025 bins. A directional derivative agreed with centered differences for floating-point PCM-count amplitudes. [Power replay](https://github.com/turian-2027/2f-model/actions/runs/49273098237/job/151596150505) | Bounds for arbitrary waveform FFT error remain open. |
| [Frequency spreading](twof/excitation.py) and [temporal state](twof/temporal.py), McGill | Torch reproduced 436 unsmeared excitation values and carried state over two frames of left-channel reference and test audio. Separate derivative checks cover supplied power and supplied excitation. [Excitation replay](https://github.com/turian-2027/2f-model/pull/59#issuecomment-7697540329) · [Temporal derivative](experiments/first-slice/temporal/README.md) | The gradient from earlier PCM to later state remains unmeasured. |
| Modulation, detection and feature reduction, McGill | McGill and PyEvalAudio agreed on six supplied reducer fixtures. Ordered waveform precursors are available for a controlled retention study. [Two upstream reducers](https://github.com/turian-2027/2f-model/pull/44#issuecomment-7692886692) · [Waveform study](https://github.com/turian-2027/2f-model/pull/24) | At the audited revision, native Torch still needs both waveform feature paths and their reducers. |
| [Feature-to-score calibration](twof/score.py), AudioLabs | From six archived McGill feature pairs and 182 archived Rust feature pairs, Torch reproduced the published rounded scores. A centered difference checked a local feature-space derivative. [Score replay](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153596) | Waveform-to-score parity and gradients remain open. |

**Why keep the native band table?** Substituting three printed ITU band edges into the original McGill scorer changed all five nonidentity scores in the six-pair comparison. The largest difference was 0.080375 points. The effect on agreement with listeners is unmeasured. [Six-pair intervention](https://github.com/turian-2027/2f-model/pull/62#issuecomment-7697899520)

Pull requests run the first-slice checks through GitHub Actions on Blacksmith. Devbox runs use already-provisioned warm workers. [Warm-worker availability](https://github.com/turian-2027/devbox/issues/1271)

**audioeval-rs reproduced all 182 published AudioLabs scores on devbox**, including 168 interior cases and 14 identities. [Full results and feature comparison](2f-model-research.md#full-sassec-result)

Start with the [tool-by-tool go/no-go register for the two equal goals](formal-methods-trials.md), the [preliminary plan and smoke tests](2f-model-research.md#preliminary-plan-and-first-smoke-tests), the [frozen publications-only specification](research/publications-only/spec.md), and the [three experts on tooling and process](panel-review.md#publications-mcgill-defects-and-process).

The [publications-only track](research/publications-only/README.md) records which source claims have Lean checks, where the papers leave choices open, and how to compare a frozen reading with code.

Read the [research report](2f-model-research.md) for the numerical parity plan, published implementations, listening studies, and evidence about differentiability.

- [Which architecture can serve PyTorch, TensorFlow and JAX, and what Lean can verify](2f-model-research.md#14-choosing-a-verified-implementation-and-a-path-to-three-frameworks)
- [What Neon, Opus and Astra recommend building first](2f-model-research.md#16-what-the-three-experts-would-build-first)
- [Which ideas from Growing Verified Systems transfer to 2f](2f-model-research.md#15-which-ideas-from-growing-verified-systems-transfer-to-2f)
- [Anneal’s Rust-to-Lean proof boundary](2f-model-research.md#google-anneal-and-other-leads-from-the-lean-tooling-review) and [what the isolated TorchLean retry established](2f-model-research.md#what-the-isolated-allocator-retry-established)
- [TorchLean devbox sizing and upstream issue audit](2f-model-research.md#were-the-devboxes-too-small)
- [Rust-to-Lean tools](2f-model-research.md#what-the-rust-to-lean-ecosystem-can-genuinely-prove) and [C-GRiD requirements discovery](2f-model-research.md#where-c-grid-fits)
- [Existing stereo scorers and six-pair comparison](2f-model-research.md#13-which-public-implementations-can-reproduce-the-six-reference-pairs)
- [TorchLean maturity, smoke-test design and the latest panel review](2f-model-research.md#12-torchlean-maturity-and-the-next-smoke-test)
- [Expert advice on Lean, ONNX and multiple frameworks](2f-model-research.md#what-the-panel-recommended-about-generating-multiple-implementations)
- [What the score can measure](2f-model-research.md#5-what-the-score-can-measure)
- [How DeePAQ and other metrics compare](2f-model-research.md#7-which-modern-alternatives-actually-beat-2f)
- [PyTorch implementations and waveform gradients](2f-model-research.md#8-existing-pytorch-implementations-and-gradients)
- [Annotated literature guide](2f-model-research.md#10-annotated-literature-guide)
- [Panel feedback and the three follow-up experiments](2f-model-research.md#11-panel-review-of-the-expanded-report-and-follow-up-work)
- [Full replies from all three panelists](panel-review.md)
- [First reference-trace milestone](https://github.com/turian/2f-model/issues/1)

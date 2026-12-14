# 2f-model

A correctness-first port of the AudioLabs 2f perceptual audio quality score to PyTorch. Native Torch now exposes [McGill frame selection](twof/frames.py), [calibrated spectral power on a supplied frame](twof/power.py), [temporal spreading from supplied band excitation](twof/temporal.py) and the [score from two supplied features](twof/score.py). The [implementation plan and measured comparisons](research/next-port-and-fuzzing.md#implementation-and-verification) identify the next waveform stage. The [first-slice checks](experiments/first-slice/README.md) exercise calibration, feature gradients and stereo boundary conventions. Waveform-to-score extraction is still in development.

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

# Verification record for the two feature reductions

The translator read the [previous English specification](spec.md), the cited ITU pages and the AudioLabs April 2020 formula. The translator reports writing the new English and Lean without project implementation code, reference outputs or a compiler. The attribution of one ADB numerator rule to Kabal came from the earlier English specification. The translator did not independently inspect Kabal’s report. [Source-access statement and clause references](features.md)

| Author submission | SHA-256 at [source freeze](https://github.com/turian-2027/2f-model/commit/1074ed34569e53645f14802a342c8c4825a1f8a7) |
| --- | --- |
| [English feature specification](features.md) | `1540aeabbf33142028e79acb9dec6c9ae71758eb06616edc8fa96f6fbaa34bb5` |
| [Archived Lean feature specification](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperFeatures.lean) | `f2a5f431d874337b9f446a5613ac5828ffa7fdb371f6c5a5c4f46f2ba10d9535` |

The `paper-features` stage asks stock Lean 4.36.0 to elaborate the complete file with warnings treated as errors. The 18 closed examples exercise rational values, two ADB numerator interpretations, the modulation clock and initial state, and calibration. An example at a given input proves that instance. A proof of real logarithm enclosure, general invariance under exchanging channels and empirical agreement on audio would each require separate evidence. [Check invocation](../../experiments/first-slice/run.py) · [Blacksmith workflow and toolchain pin](../../.github/workflows/first-slice.yml)

The score entry point receives retained per-frame observations. A waveform caller must still supply a frame grid, ear-model inputs and channel-local detection values. The cold-start, clock and numerator choices remain explicit at their respective interfaces. [Archived definitions and witnesses](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperFeatures.lean)

## Kernel receipt

The first run preserved the submitted files exactly. Stock Lean 4.36.0 reported that the elaborator's `decide` tactic got stuck reducing closed rational examples, including the ordinary and zero-weight stereo means. The integration changes the proof tactic of all 18 examples from `decide` to `decide +kernel`. Reversing those 18 substitutions reproduces the frozen Lean source byte for byte. Every definition, proposition and English byte is preserved. SHA-256 of the repaired Lean file is `b18f473eb11d42755f3680311395139afe0ce20aa63eb3d8e078a69d805668f1`. The `+kernel` option runs kernel reduction and requires no native compiler evaluation axiom. [Initial diagnostics](https://github.com/turian-2027/2f-model/actions/runs/49242204574/job/151491206087) · [Lean reference for decision procedures](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/#decision-procedures) · [Verification receipts](https://github.com/turian-2027/2f-model/pull/41)

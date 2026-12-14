# Verification record for the two feature reductions

The translator read the [previous English specification](spec.md), the cited ITU pages and the AudioLabs April 2020 formula. The translator reports writing the new English and Lean without project implementation code, reference outputs or a compiler. The attribution of one ADB numerator rule to Kabal came from the earlier English specification. The translator did not independently inspect Kabal’s report. [Source-access statement and clause references](features.md)

| Author submission | SHA-256 at [source freeze](https://github.com/turian-2027/2f-model/commit/1074ed34569e53645f14802a342c8c4825a1f8a7) |
| --- | --- |
| [English feature specification](features.md) | `1540aeabbf33142028e79acb9dec6c9ae71758eb06616edc8fa96f6fbaa34bb5` |
| [Lean feature specification](PaperFeatures.lean) | `f2a5f431d874337b9f446a5613ac5828ffa7fdb371f6c5a5c4f46f2ba10d9535` |

The `paper-features` stage asks stock Lean 4.36.0 to elaborate the complete file with warnings treated as errors. The 18 closed examples exercise rational values, two ADB numerator interpretations, the modulation clock and initial state, and calibration. An example at a given input proves that instance. A proof of real logarithm enclosure, general invariance under exchanging channels and empirical agreement on audio would each require separate evidence. [Check invocation](../../experiments/first-slice/run.py) · [Blacksmith workflow and toolchain pin](../../.github/workflows/first-slice.yml)

The score entry point receives retained per-frame observations. A waveform caller must still supply a frame grid, ear-model inputs and channel-local detection values. The cold-start, clock and numerator choices remain explicit at their respective interfaces. [Definitions and witnesses](PaperFeatures.lean)

# Comparing genuine mono WAVs with McGill

We ask whether one-channel signals take the intended auditory and pooling path through the original McGill Basic v1r0 driver and the installed CPU PyTorch wheel. We also ask whether copying the same signal into two physical channels gives the same two features and calibrated score in both programs. We fixed the WAV inputs, discrete predictions, numerical budgets and controls before running either scorer. [Preregistration](https://github.com/turian/torch2fmodel/issues/122#issuecomment-7730751497)

On all six cases, both programs kept one channel for each mono pair and two for the duplicate, retained the same 353 frames in order and produced identical raw and clipped float64 scores ([measurements](#what-we-measured)).

The [generator](fixtures.py) and [manifest](inputs.json) define five genuine mono pairs and one duplicated stereo pair. We verify both the WAV bytes and their interleaved signed PCM16 values after decoding. The original WAV adapter reports the stream dimensions. We inspect both buffers at the driver's actual FFT reads, including the zero-filled tail. We compare the unchanged driver's two full-precision MOVs, reconstructed and matched to its printed values by the established McGill adapter, with the observed driver's own MOV bits. We derive the raw and clipped scores by applying the AudioLabs calibration.

We compare each installed public scalar and single-item batch call to the original. The checks cover sample bounds, read offsets, stored frame order, preroll, per-channel modulation and weights, pooled detection probabilities and steps, both MOVs, and raw and clipped scores. We infer eligibility from the native warmup and McGill's 24-hop rule; we do not observe that clock inside the original time reducer. We derive detection from native pooled probability above 0.5, and physical sample counts from the actual read positions and original WAV length. We check both native output buffers for zeros beyond the physical end.

The two interventions expose different mistakes. An early disturbance in the test precedes the first retained frame. Resetting the original filter memory at that frame should remove its effect. We also remove the final stored column from the original reducer on an EOF-localized distortion, leaving its preceding auditory states and warmup intact. We repeat the original runs after each intervention. The runner reports first failures with the case and checkpoint and prints per-case errors on success. See the [Linux workflow](../../.github/workflows/mono.yml) for the installed wheel build and original archive setup.

Each case's `MONO_CASE` record also carries the native decoder dimensions and driver buffer channel counts we observed, the McGill source archive with its SHA-256, and the Octave, Python, Torch and torch2fmodel versions that ran.

## What we measured

The native WAV decoder and both original frame buffers preserved one channel on five pairs and two channels on the physical duplicate. All 353 retained frames matched in order across the six pairs, including every detection decision. All six raw and clipped scores agreed exactly in float64 across the original-derived calibration and the installed scalar and batch APIs. [Executed candidate and detailed per-case values](https://github.com/turian/torch2fmodel/actions/runs/49513097180/job/152432659722)

| Input | Retained frames | Detected frames | Clipped 2f |
| --- | ---: | ---: | ---: |
| Active identity | 61 | 0 | 100 |
| Broadband distortion | 61 | 61 | 9.992387 |
| Delayed identity | 53 | 0 | 100 |
| Early test-only disturbance | 53 | 5 | 53.098563 |
| Distortion at padded EOF | 64 | 1 | 51.255153 |
| Physically duplicated broadband pair | 61 | 61 | 9.992387 |

The delayed and early-disturbance pairs have identical inputs from the first retained frame (8) onward. The modulation clock first admits frame 24. When we reset the original filter memory just before frame 8, the early-disturbance score rose from 53.098563 to 100. On the EOF case, frame 63 contained 1,524 physical samples and 524 right zeros. Omitting that single retained column from native averaging raised the score from 51.255153 to 100. Restoring each original execution reproduced its previous observation. These changes give the fixtures power to distinguish both mistakes.

Native and batch identity modulation was zero. Scalar identity modulation was less than 9 × 10⁻¹⁶ on both references. The two features need numerical tolerances even when the calibrated scores happen to agree exactly. This evidence covers the listed aligned 48 kHz synthetic cases and the installed CPU wheel. Listener preference, naturally recorded mono material and CUDA arithmetic remain separate questions.

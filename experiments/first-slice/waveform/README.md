# Waveform features and score

For equal-length CPU or CUDA pairs, see the [batch API and measured throughput](../../../README.md#batch-on-cpu-or-cuda).

The single-pair historical McGill Basic waveform API takes a decoded, aligned reference and test recording at 48 kHz. Supply CPU tensors shaped `[channels, samples]` with one or two channels, in the same order in both recordings. The reference uses signed int16 PCM counts. The test accepts either int16 or continuous float64 values in PCM-count units, including fractional amplitudes in [−32768, 32767]. At this interface, 1.0 means one PCM count. The caller handles decoding and scale conversion.

```python
from torch2fmodel.score import score_from_features
from torch2fmodel.waveform import features, score

movs = features(reference_pcm16, test_samples, sample_rate=48000)
result = score_from_features(movs.avg_mod_diff_1b, movs.adb_b)
# For just the scores in a single call
result = score(reference_pcm16, test_samples, sample_rate=48000)
print(result.raw.item(), result.clipped.item())
```

Each call uses the reference to select and pad ordered reads for both streams. The temporal filter and modulation history advance on every read from file frame zero, including preroll. The former carries its filtered state and emits the per-band maximum. The latter consumes unsmeared excitation. Only retained frames supply detection and modulation precursors. The modulation reducer applies its own 24-hop clock. These independent choices matter when a disturbance stops before the first retained frame.

An empty retained interval produces two zero features. Modulation with no eligible frames produces zero, and detection with no detected frames produces zero. A nonempty eligible interval with zero total modulation weight has a historical NaN feature. The score calibration rejects nonfinite features. Unequal stream shapes, other sample rates, nonfinite test samples and out-of-range floating amplitudes raise errors. One invocation processes a single aligned pair. The read loop holds one frame's excitation calculation at a time during inference; autograd can retain intermediates across the sequence for backward.

The independent six-pair replay compares the public path to the original-driver [precursor rows and EOF study](../mcgill/sassec-end.md). The [contract check](contract.py) also tests the 109 temporal retention coefficients against the archived original-driver coefficients, plus empty and invalid inputs.

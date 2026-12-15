# Changelog

## 0.9.0 (unreleased)

- Use `torch2fmodel` for the distribution and Python import. Replace the
  development checkout’s `import twof` with `import torch2fmodel as twof`.
- Score aligned mono and stereo 48 kHz PCM-count waveforms in native PyTorch.
  Inspect both features and the raw and clipped scores. Evaluate equal-length
  batches on CPU or CUDA and differentiate continuous test amplitudes.
- Check private distributions against original McGill observations and
  published SASSEC scores. See [verification](docs/verification.md) for scope.

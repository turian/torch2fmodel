# Changelog

## [0.9.0](https://pypi.org/project/torch2fmodel/0.9.0/) (2026-12-15)

- Require Python 3.11 or newer so every supported interpreter can use a patched filelock.
- Use `torch2fmodel` for the distribution and Python import. Replace the
  development checkout’s `import twof` with `import torch2fmodel as twof`.
- Score aligned mono and stereo 48 kHz PCM-count waveforms in native PyTorch.
  Inspect both features and the raw and clipped scores. Evaluate equal-length
  batches on CPU or CUDA and differentiate continuous test amplitudes.
- Test the installed wheel against original McGill observations and published
  SASSEC scores. See [verification](docs/verification.md) for scope.
- Check gradients on fixed branches. At the exact clipping endpoints, the
  tested Torch 2.13 and 2.14 CPU builds select different derivatives. At
  modulation ties, scalar and batch gradients can differ even when scores agree.
- On the A100 the published wheel reproduced all 182 scores. Strict branch
  agreement and the sustained samplewise gradient comparison failed.
  See the [0.9.0 measurements](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0).

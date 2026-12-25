# Numerical sources and third-party material

We license our original code under Apache-2.0. We use two sets of numerical
parameters to reproduce the historical 2f-model.

- **Critical bands.** The 109 triples of lower, centre and upper frequencies in
  `torch2fmodel/_basic_bands.py` match the Basic table in `CB/PQCB.m` from
  Peter Kabal’s [PQevalAudio v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Software/)
  (McGill University, February 2004;
  [exact archive](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz),
  SHA-256 `3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a`).
  We use the tabulated frequencies in Hz for compatibility with the
  implementation used for calibration. A
  [reproducible comparison](https://github.com/turian/torch2fmodel/blob/main/experiments/first-slice/excitation/README.md#grouping-on-every-unit-basis-spectrum)
  runs the original grouping routine on each FFT bin and checks our output
  against it.
- **Score.** The five coefficients in `torch2fmodel/score.py` implement the
  [April 2020 AudioLabs calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
  of [Kastner and Herre’s 2f-model](https://doi.org/10.1109/WASPAA.2019.8937179)
  for the McGill features AvgModDiff1B and ADBB.

The wheel and source distribution exclude the reference implementations,
audio, listener ratings and verification traces. Vendored code used for port
verification retains its own license. Our license grants no additional
rights to third-party material.

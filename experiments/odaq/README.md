# Score the same ODAQ pairs as Zimtohrli

We reuse the [pinned Torch ODAQ reader](https://github.com/turian/torchzimtohrli/blob/ece944926a161d2cd4dab900d4e70b8ee0d942d8/benchmarks/odaq.py)
for its manifest checks, file validation and equal-length batches. It accepts the
complete private `odaq-v1-bsu` stage with 30 trials and seven estimates per
trial. A repeated recording can occur in several of the 210 rows.

We use this only where the [source terms](https://github.com/turian/verifyzimtohrli/issues/6)
permit the study. The recordings include noncommercial material. Keep the
stage, credits, grades, output and logs private. Our [CI test](../../.github/workflows/odaq.yml)
uses generated PCM and exercises the installed wheel without downloading ODAQ.

## Run offline

Use Python 3.12 on a little-endian worker with the wheel installed in a
clean environment. Save the pinned reader as `odaq.py` before going offline.
Set `STAGE` to the prepared directory and `MANIFEST_SHA256` to the separately
recorded digest from [staging](https://github.com/turian/verifyzimtohrli/pull/31).
Use the same wheel file for installation and replay. Choose a new output path.

```sh
umask 077
python -I experiments/odaq/score_stage.py odaq.py "$WHEEL" "$STAGE" \
    "$MANIFEST_SHA256" "$PRIVATE_OUTPUT" --device cpu
```

The adapter verifies the reader's SHA-256 before loading it and compares
the installed Python modules with the supplied wheel. The receipt identifies
that wheel by SHA-256. Each channel-major float32 sample multiplied by 32768
must be an exact signed PCM16 count. We preserve the entire 48 kHz waveform
and score both channels jointly.

Each `reference_sha256` and `estimate_sha256` covers exactly the bytes of one staged
`.f32le` file, which holds `2 * samples_per_channel` little-endian IEEE-754 float32
values in channel-major order, all of the left channel and then all of the right.
The file has no header. These digests identify decoded samples. They differ from
the hashes of the WAV or other source containers, which the adapter does not read.
A calibration or feature rejection names the offending pair and writes no receipt. We reject partial inventories and restore
the original row order after batching. We write one complete receipt without
replacing an existing file.

The scalar CPU path and the selected batch device must agree on both features,
raw and clipped scores, and clipping decisions. With `--device cuda` we require
the batched output on CUDA. [Independent McGill verification](https://github.com/turian/verify2fmodel/issues/30)
requires separate original-driver evidence for the same operands. The reader
does not use listener ratings in the comparison.

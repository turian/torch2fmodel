# How implementations differ

We compare the April 2020 AudioLabs score on aligned stereo PCM16 recordings.
On six SASSEC calibration pairs, three implementations reproduce all six
published scores within 0.0005. They are the original McGill v1r0 code under
Octave, the McGill audioread fork and audioeval-rs. audioeval-rs also passes
all 182 SASSEC pairs. The eight other implementations we ran miss at least two
of the six, by up to 35.4 score points.

This measures agreement with a particular calibration. A PEAQ implementation
can follow a different interpretation of the standard and serve its intended
purpose even if these scores differ.

We use the original McGill PQevalAudio Basic v1r0 functions under Octave as our
historical target. For programs that expose only printed features, we apply
the AudioLabs formula ourselves. Rounding those features can affect the result.
We distinguish fresh executions from archived predictions and a wrapper from
its backend. In particular, the peaqb-fast experiment below adapts a reduction
used in the Zimtohrli repository. It does not measure Zimtohrli itself.

## What the published artifacts establish

| Implementation | What the upstream artifact establishes | What it can contribute to the Torch port |
| --- | --- | --- |
| **PyEvalAudio** · Python, NumPy/Numba | The saved notebook shows all 182 SASSEC rows processed and reports RMSE **0.086155** and maximum absolute error **0.721777** score points. Its scoring cell uses 48 kHz files at their native rate with both channels. The README instead gives a maximum of 0.712. The notebook imports `peaq_numpy` without a recorded module revision, and stores no per-row scores. | The current callable is `PyEvalAudio.PEAQ(mode="basic", Amax=1).compute_2fmodel_from_waveform(x_T=test, x_R=reference)`. Compare NumPy arrays at the first stage that disagrees. Its normal API supplies no PyTorch waveform gradient. The package metadata lists MIT, but the inspected root lacks a license file. [Source](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/Installation/PyEvalAudio/main.py) · [Saved notebook](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/test_csv.ipynb) · [README](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/readme.md) |
| **audioeval-rs** · Rust, Apache-2.0 | The example reads the official CSV in order, handles the anchor directory alias, asserts 48 kHz and checks that every absolute error is **strictly below 0.001**. Its transcript format rounds results to three decimals. The assertion specifies a test. The repository evidence we found gives neither the six full-precision outputs nor a passing run log. The current Cargo package is `audioeval-2f`. | The stereo API returns clipped and raw scores plus AvgModDiff1 and ADB. These are especially useful for a clipped identity. Compare full-precision outputs at **0.0005** on the five interior pairs, and require exactly 100 on the identity. It exposes ordinary Rust values and has no PyTorch backward path. [Scorer](https://github.com/valadaptive/audioeval-rs/blob/bc70c427edd30b88ae4ff166aed37781fc072e0b/crates/2f/src/lib.rs) · [Authors’ parity example](https://github.com/valadaptive/audioeval-rs/blob/bc70c427edd30b88ae4ff166aed37781fc072e0b/crates/2f/examples/parity_test.rs) |
| **Seabass** · Python | The repository publishes predictions keyed by both filenames. Comparing the six records with the official CSV gives **one match in six** at our criterion, the clipped identity. See the values below. | A ready-made discrepancy to trace, including stored MOVs from the Seabass authors. The 63.714 case has by far the largest error. [Stored profile](https://github.com/kwatcharasupat/2f-model/blob/1e4623ed42d0756f41da81a2193624b6e2e0c225/tests/assets/sassec/reference_mms_est_profile.csv) |

## Six calibration pairs

An interior score passes when it differs from the published value by at most 0.0005. The unchanged file must score exactly 100. The largest difference is the absolute error over these six pairs, in score points. This is a test of reproducing AudioLabs’ numbers. It provides no preference ranking from listeners.

| Implementation on stereo 48 kHz PCM16 | Pairs passed | Largest difference | Score on identical files |
| --- | ---: | ---: | ---: |
| Original McGill v1r0 on Octave, WAV and filename adapters | 6/6 | 0.000485 | 100 |
| McGill audioread fork on Octave | 6/6 | 0.000485 | 100 |
| audioeval-rs | 6/6 | 0.000485 | 100 |
| McGill AFsp C v9r0, final printed features | 4/6 | 0.000825 | 100 |
| PyEvalAudio | 3/6 | 0.721777 | 100 |
| GstPEAQ Basic, final printed features | 1/6 | 0.080261 | 100 |
| Seabass 0.1.0 | 1/6 | 0.721432 | 100 |
| Sori Metrics | 1/6 | 0.737216 | 100 |
| EAQUAL, final printed features | 1/6 | 9.234872 | 100 |
| peaqb-fast, Google's averaging and AudioLabs clipping | 0/6 | 25.399998 | 74.600002 |
| Original peaqb beta, final features | 0/6 | 35.391491 | 64.608509 |

Each test file is paired with the original file of the same basename. These are 48 kHz, stereo, signed PCM16 files. The Seabass wheel and its authors’ stored predictions agree at all six displayed decimals. Each devbox scorer receives the same ten hash-identified WAVs with both channels. The PyEvalAudio waveform adapter divides signed PCM16 samples by 32768 to produce float32. Seabass receives the files through its public scoring API. [Official CSV](https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/ReferenceNumbers.csv.zip) · [Ten WAV hashes and pinned source digests](../experiments/six-pairs/inputs.json)

| Test file under Signals/ | AudioLabs | Seabass (devbox and published) | PyEvalAudio (devbox) |
| --- | ---: | ---: | ---: |
| Algo14/wdrums_inst_sim_1.wav | 0.533 | 0.531933 | 0.533084 |
| Algo9/wdrums_inst_sim_3.wav | 21.413 | 21.418056 | 21.418230 |
| Algo2/female_inst_sim_4.wav | 34.550 | 34.545279 | 34.549621 |
| Algo7/wdrums_inst_sim_3.wav | 63.714 | 64.435432 | 64.435777 |
| Algo8/nodrums_inst_sim_3.wav | 89.367 | 89.371070 | 89.371163 |
| orig/female_inst_sim_1.wav | 100.000 | 100.000000 | 100.000000 |

### Why the final frame matters

For Algo7 the reference contains 479,998 samples per channel. The last retained
frame starts at 478,208 and uses 258 padded zeros. We removed just this
observation from the McGill reductions, keeping the filter history and
modulation clock fixed. The raw score rose from 63.713515 to 64.435777.
Across the six pairs the modified result agrees with our PyEvalAudio
measurements to within 1.43 × 10⁻¹⁴. This intervention isolates the effect
of omission in McGill. Establishing causation in another implementation
requires inspecting that execution path.
[Inputs, controls and per-pair results](../experiments/first-slice/mcgill/sassec-end.md)

### Feature and score comparisons

**MEASURED on devbox.** PyEvalAudio matched **three of six** at the preregistered criterion, including two of five interior pairs. The error on Algo7 was **+0.721777322994825**, equal at all displayed digits to the stored output of the notebook cell computing the maximum over 182 cases. [Pinned notebook, maximum-error cell](https://github.com/peladeaucome/PyEvalAudio/blob/f6850b207a15d5722ae988b1eb169e2f8a7ba68e/test_csv.ipynb) Seabass’s published prediction on the same row was within 0.000346 of PyEvalAudio, despite both missing AudioLabs by over 0.72. Their agreement is a reason to compare the features on this file. It does not establish a shared cause. The same job attempted audioeval-rs and recorded **BLOCKED** because Cargo or rustc was unavailable. The score job exited nonzero, exported the six Python scores successfully, and devbox confirmed teardown. The job ran at `e724b495c1c2` on Debian 13 under Python 3.13.5 using the committed wheel hashes. [Exact devbox output](../experiments/six-pairs/results/pyeval-e724b49.jsonl) · [Experiment record](https://github.com/turian/2f-model/issues/1#issuecomment-7677421132)

The separate run of Seabass 0.1.0 at project commit `0871665b` matched **one of six** at the preregistered criterion. Its six fresh outputs agree with the authors’ stored values to within 2 × 10⁻¹⁴ points. The identity returned zero for both features. [Devbox scores and MOVs](../experiments/six-pairs/results/seabass-0871665.jsonl)

On the 63.714 case, the Seabass validation CSV lets us separate the two terms. Its comparison features give ADB 1.6044412651 and AvgModDiff1 15.4212184405. Substitution in the published formula gives 63.71351529, which rounds to the official target. Its own computed features are 1.5877625132 and 14.9528714053. The change in ADB raises the score by **0.452746**, and the change in modulation raises it by **0.269170**, giving 64.43543172. Both terms contribute. This arithmetic identifies what to inspect in a stage trace. It does not identify the frame or operation that first differed. Applying the same formula to all 182 pairs of reference features in that CSV reproduces every official score to its printed precision. The largest absolute difference is 0.000498692 on Algo3/nodrums_inst_sim_1.wav. This makes the reference columns useful additional checks for a port. Their provenance is the Seabass authors’ CSV. [Full-precision feature rows](https://github.com/kwatcharasupat/2f-model/blob/1e4623ed42d0756f41da81a2193624b6e2e0c225/tests/assets/sassec/reference_mms_est_profile.csv)

**Rust and C on devbox.** Both Rust libraries built offline on Debian 13. The separate toolchain receipt records rustc and Cargo 1.96.0 on the fresh Rust profile. [Experiment ledger and profile record](https://github.com/turian/2f-model/issues/1#issuecomment-7677421132) These are their full stereo outputs, alongside two C comparators. AFsp uses its final printed features. The peaqb-fast column uses the averaging in Google’s wrapper, with the separately applied AudioLabs clipping. The source program’s raw scores are preserved in the results. [Exact outputs, both features and execution status](../experiments/six-pairs/results/rust-and-c-0871665.jsonl)

| Test file | AudioLabs | audioeval-rs | Sori Metrics | AFsp v9r0 | peaqb-fast |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algo14/wdrums_inst_sim_1.wav | 0.533 | 0.533084 | 0.552568 | 0.532955 | 0.000000 |
| Algo9/wdrums_inst_sim_3.wav | 21.413 | 21.412897 | 21.554575 | 21.412682 | 20.976913 |
| Algo2/female_inst_sim_4.wav | 34.550 | 34.549621 | 34.546308 | 34.549278 | 36.817715 |
| Algo7/wdrums_inst_sim_3.wav | 63.714 | 63.713515 | 64.451216 | 63.713175 | 63.836311 |
| Algo8/nodrums_inst_sim_3.wav | 89.367 | 89.367411 | 89.376416 | 89.367306 | 93.954846 |
| orig/female_inst_sim_1.wav | 100.000 | 100.000000 | 100.000000 | 100.000000 | 74.600002 |
| **Matches** | | **6/6** | **1/6** | **4/6** | **0/6** |

On Algo7, audioeval-rs returned ADB **1.604441265096325** and AvgModDiff1 **15.421218440499564**. Across all six cases, its largest differences from the two published comparison feature columns were 4.9 × 10⁻¹⁵ for ADB and 3.8 × 10⁻¹⁴ for AvgModDiff1. Its raw identity score was **118.5308928246**, with both features exactly zero and a clipped score of 100. AFsp passed all six at the looser 0.001 tolerance. Six-significant-digit printing alone cannot explain its two misses. Allowing each reported feature to vary by half its last significant digit bounds the Algo2 score to [34.549127, 34.549429] (target 34.550) and the Algo7 score to [63.713010, 63.713339] (target 63.714). Both intervals lie outside their target rounding intervals. These bounds use the monotonicity of the head in both positive features. The peaqb-fast wrapper even gave **74.600002** for the identical files, with mean ADB about 1.618373. That disqualifies this combination as the reference. [Devbox rows](../experiments/six-pairs/results/rust-and-c-0871665.jsonl)

### Measurement adapters and limits

**The published McGill audioread fork passed all six pairs on Octave.** Its ADB values were identical to audioeval-rs’s six binary64 results. The largest differences between the programs were **5.68 × 10⁻¹⁴** in AvgModDiff1 and **1.42 × 10⁻¹⁴** in score. This compares actual waveform calculations from two different codebases. It provides a practical McGill-compatible execution path for stage tracing. The original, untouched v1r0 distribution stopped before reading the first WAV because this Octave installation lacks `wavread`. Native MATLAB itself remains unmeasured. [Native devbox transcript](../experiments/six-pairs/results/native-14b776b.jsonl) · [McGill-derived entry point](https://github.com/jholfelt/PEAQ/blob/362996fd5041c6bfdf9a5d31d5d137d9ce29d512/PQevalAudio_fn.m)

**The original McGill v1r0 scoring source also passed 6/6 under Octave with compatibility adapters.** We supplied its legacy WAV calls through `audioinfo` and `audioread` and added two case-sensitive filename aliases. The original entry point, feature calculations and reducer were unedited. After the program returned, we replayed its own reducer on the saved global precursors using its original warm-up count. Both full-precision MOVs matched its original printed output at the original precision for every pair. The full-precision results, raw scores and clipped scores also equaled those from the published audioread fork on all six. The native retry then repeated the audioread fork on two files before its one-hour deadline. The exported JSONL includes the six completed original-source rows and the two partial repeat rows. The independent first run of the fork supplies its full six. [Native run](../experiments/six-pairs/results/native-retry-ef65456.jsonl) · [Reducer replay and checks](../experiments/six-pairs/mcgill_compat.m) · [PCM16 reader adapter](../experiments/six-pairs/wavread.m)

GstPEAQ Basic with the published head applied to its final printed features returned **0.509470, 21.493261, 34.581511, 63.715754, 89.367802 and 100.000000**, in the frozen order. Only the identity matched at 0.0005. The largest absolute difference was **0.080261** on Algo9. These results use the actual GStreamer element and its stereo input pads. [Scores and extracted features](../experiments/six-pairs/results/native-14b776b.jsonl)

**The remaining native programs.** The EAQUAL build required Unix line endings in its old build scripts, current host-detection files and a compiler setting for redundant C++ class qualification. The original peaqb beta required the system `errno` declaration for the modern C runtime. These changes allow the packages to build without changing their scoring equations. EAQUAL matched **1/6**. The original peaqb beta, using its final MOV summary, matched **0/6** and gave **64.608509** on identical files. Google's averaging of the fast fork's running outputs also fails identity. [Devbox rows for the legacy programs](../experiments/six-pairs/results/native-retry-ef65456.jsonl)

| AudioLabs target | EAQUAL | peaqb beta, final features |
| ---: | ---: | ---: |
| 0.533 | 9.767872 | 0.470696 |
| 21.413 | 21.364552 | 24.512253 |
| 34.550 | 36.284240 | 34.909700 |
| 63.714 | 62.711915 | 64.272328 |
| 89.367 | 89.165627 | 89.334633 |
| 100.000 | 100.000000 | 64.608509 |

## Beyond the six pairs

We compare the [installed Torch scorer](../docs/verification.md) and the
[original McGill driver](../experiments/original-mcgill-182/README.md) on all
182 ordered comparisons. Only 14 reference waveforms occur, and the six
calibration pairs form a subset of the same corpus.

**audioeval-rs passed 182/182** on the original checksum-verified corpus. All 168 interior outputs met the 0.0005 criterion, all 14 identity outputs were exactly 100, and the 14 anchor paths were resolved against the archive. Mean absolute difference from the printed scores was 0.0002361463. The maximum, **0.00049869175**, was on Algo3/nodrums_inst_sim_1.wav. The public CSV gives three decimals, so score agreement cannot distinguish smaller differences. The devbox result is pinned to project `79007e9` and Rust source `bc70c427`. [All 182 scores and both features](../experiments/six-pairs/results/sassec-182-79007e9.jsonl) · [Reproduction command](../experiments/six-pairs/README.md#full-audioeval-rs-comparison)

We also joined every result to the *reference* feature columns in the Seabass validation CSV by both filenames. The maximum absolute differences across all 182 were **5.33 × 10⁻¹⁵ ADB** and **5.12 × 10⁻¹³ AvgModDiff1**. The official AudioLabs CSV contains scores only. The feature comparison gives independent numerical evidence about the two inputs to the regression, including the identities where clipping could hide a discrepancy. [Seabass feature data](https://github.com/kwatcharasupat/2f-model/blob/1e4623ed42d0756f41da81a2193624b6e2e0c225/tests/assets/sassec/reference_mms_est_profile.csv)

### Where Rust and McGill choose different frames

A test outside SASSEC supplies 32,768 stereo sample frames. The left channel stays at PCM16 level 400. The right stays at zero for 4,096 samples and then steps to 400. On the same WAV (SHA-256 `4d0788eb20bffdc24eec9ec121f85c4ff632f629a05a2b56f6604771d6e83e13`), the pinned Rust boundary functions returned **[4092, 32767]**. Both the McGill audioread fork’s boundary finder on GNU Octave and the released McGill AFsp C program reported **[0, 32767]**. With the shared 1,024-sample hop those starts select frames **3** and **0**. This test measures boundary selection only. The effect on a final score depends on the degraded signal and the per-frame features. [Rust diagnostic](../experiments/six-pairs/results/sassec-182-79007e9.jsonl) · [McGill MATLAB diagnostic on Octave](../experiments/six-pairs/results/boundary-2c07c1c.jsonl) · [McGill C diagnostic](../experiments/six-pairs/results/native-retry-ef65456.jsonl)

The source explains the difference. The audioeval-rs code finds the first qualifying five-sample window separately over each complete channel, then takes the later of those starts. McGill’s MATLAB routine searches 2,048-sample blocks, accepts the first block containing any active channel, then takes the later qualifying start *within that block*. The right channel's delayed onset falls in a later block, so MATLAB's original code does not consult it for the starting position. We preserve the block search and keep this fixture as well as the real-file comparisons. [Rust search](https://github.com/valadaptive/audioeval-rs/blob/bc70c427edd30b88ae4ff166aed37781fc072e0b/crates/2f/src/lib.rs#L651-L674) · [McGill MATLAB routine](https://github.com/jholfelt/PEAQ/blob/362996fd5041c6bfdf9a5d31d5d137d9ce29d512/PQevalAudio/Misc/PQdataBoundary.m)

## Other implementations and training interfaces

| Candidate | Observed implementation | Can the public path backpropagate to the waveform? |
| --- | --- | --- |
| **Watcharasupat’s Seabass, `seabass-2f==0.1.0`** | Apache-2.0 Python source. Computes the McGill-derived features and applies the April 2020 constants. The callable in the wheel is `estimated_mean_mushra_score(test, ref, _return_movs=True)`, with a “d” in “estimated”. The array entry expects 48 kHz channels-first audio and the file entry can resample. | **No.** We ran the wheel on NumPy arrays and passed a Torch test waveform with `requires_grad=True`. The conversion to NumPy raised an error. Numba, NumPy and SciPy implement the feature path. [Package](https://pypi.org/project/seabass-2f/) · [Pinned scorer](https://github.com/kwatcharasupat/2f-model/blob/1e4623ed42d0756f41da81a2193624b6e2e0c225/src/seabass/core/models/mms.py) |
| **lsg1213/PEAQ_python** | Actual PyTorch PEAQ Basic. After `process(ref,test)` and `avg_get()`, read attributes `AvgModDiff1B` and `ADBB`. The returned dictionary omits ADB. The released head returns ordinary ODG. Adding the AudioLabs formula is enough to produce a candidate mono 2f value. The loop uses `len(sigR)` for time and fixes warm-up to zero. The repository has no explicit license at the inspected revision. | **Forward demonstrated, backward failed** on a paired mono excerpt. A second input hit an empty bandwidth reduction, part of full PEAQ which 2f need not compute. This is a concrete implementation lead. [Pinned Torch source](https://github.com/lsg1213/PEAQ_python/blob/147a868fe2cf966db410e0fca43635e5be6ab01f/torch_PEAQ.py) · [Author’s example and MOVs](https://github.com/lsg1213/PEAQ_python/blob/147a868fe2cf966db410e0fca43635e5be6ab01f/test_PEAQ.py) |
| **UniverSR `torch_peaq`** | The maintainer says a colleague wrote a PyTorch 2f implementation for their audio super-resolution evaluation. The public project imports `PEAQBasic` and skips 2f when the import fails. The maintainer explicitly recommends **Watcharasupat’s Seabass** and cautions that implementations may disagree. There is no evidence the two projects share code. | The published caller averages channels when appropriate, clamps samples, scores at 48 kHz inside `torch.no_grad()`, and converts the mean to a Python float. Its evaluation path does not backpropagate. The private module’s capabilities and parity are unknown. [Maintainer’s explanation](https://github.com/woongzip1/UniverSR/issues/7#issuecomment-4460646940) · [Maintainer’s recommendation](https://github.com/woongzip1/UniverSR/issues/7#issuecomment-5656347914) · [Pinned caller](https://github.com/woongzip1/UniverSR/blob/d8636623fe0c0704296239c1d3d3c5b911ecb2e0/universr/trainer/trainer.py#L340-L361) |
| **AQUA-Tk `PEAQ2F`** | Merged public implementation. Uses NumPy/SciPy, its author cites `peaqb-fast` as the PEAQ starting point, and then applies the AudioLabs coefficients. Current source exposes a score and its MOVs and can resample to 48 kHz. Preliminary comparator with another feature implementation. | No in the inspected path. The toolkit has incidental Torch support in other modules. The 2f path operates on NumPy data and clips in NumPy. [Merged pull request](https://github.com/Ashvala/AQUA-Tk/pull/9) · [Implementation discussion](https://github.com/Ashvala/AQUA-Tk/issues/5) · [Pinned source](https://github.com/Ashvala/AQUA-Tk/blob/4cfeb6ba840e3e96650d4e3d87b99260a05185c9/src/aquatk/metrics/PEAQ/peaq.py) |
| **VERSA 2f contribution** | Open PR with Python glue and MATLAB routines. Maintainer documentation lists 2f without an enabled command. A reference-harness lead, subject to terms. | No in the proposed wrapper. MATLAB processing is outside Torch. [VERSA PR](https://github.com/wavlab-speech/versa/pull/5) · [Current metric catalog](https://wavlab-speech.github.io/versa/docs/metrics/) |
| **Sori Metrics `twof`** | Public Rust path with its own Basic ear model, two MOVs and an explicitly documented 48 kHz contract. | No Torch backward path documented. [Crate documentation](https://docs.rs/sori-metrics/latest/sori_metrics/) |
| **SCOREQ** | Public PyTorch/Fairseq model, code and checkpoints, with ONNX Runtime as the default inference path. The 16 kHz reference mode is a scoring alternative for speech. | The public `Scoreq.predict` path uses `torch.no_grad()` and `.item()` even in Torch mode. The underlying model is exposed as an `nn.Module` that takes a waveform tensor. A project can call that model and apply the embedding distance directly with tensor-valued preparation, avoiding the inference wrapper. Verify waveform gradients through the selected checkpoint before relying on it in training, including any Fairseq feature-extractor gradient multiplier or explicitly detached embedding. [Public package](https://github.com/alessandroragano/scoreq) · [Pinned inference/model source](https://github.com/alessandroragano/scoreq/blob/878039ea4a3c785849bceddb826e9b88963448a4/src/scoreq/scoreq.py) |
| **DeePAQ 0.1.0** | Official MIT-licensed PyTorch code, published by the first author on November 18, 2026. See the [checkpoint and calibration details](listening-evidence.md#evidence-for-learned-metrics). | Public embedding and evaluation APIs use `torch.no_grad()`, NumPy, and a SciPy distance. The inner `MERT4AudioQuality.forward` works on tensors. A tensor-only waveform-to-distance path is plausible. A gradient with the trained weights remains unmeasured. [PyPI release and source](https://pypi.org/project/DeePAQ/0.1.0/) |
| **PEAQ-CSM, SAQM, PEAQ ensemble** | Papers describe the methods. We did not identify an official installable, end-to-end Torch score for these three implementations. | Unverified. SAQM's Grad-CAM is evidence for a network-to-feature derivative. PEAQ-CSM and the ensemble inherit the frontend's branch issues if a Torch implementation is attempted. [DeePAQ](https://arxiv.org/abs/2510.12326) · [PEAQ-CSM](https://arxiv.org/abs/2411.18222) · [SAQM](https://arxiv.org/abs/2610.35810) · [PEAQ ensemble](https://arxiv.org/abs/2610.06569) |
| **MAPSS** | Public PyTorch-backed package for separation. The paper formulates differentiable measures. The concrete evaluator uses inference-only feature extraction and NumPy/scalar conversions. | The released end-to-end evaluation path does not maintain a Torch autograd graph. Using its formulas for loss would need a different tensor path and a check of eigenvalue, nearest-neighbor, and embedding operations. [Paper](https://amir-ivry.github.io/assets/papers/MAPSS_ICLR26.pdf) · [Pinned feature extraction](https://github.com/Amir-Ivry/MAPSS-measures/blob/c6489e2e4c224f7639c2fa6a84f25a31b3dfc726/src/mapss/models.py) · [Pinned metric code](https://github.com/Amir-Ivry/MAPSS-measures/blob/c6489e2e4c224f7639c2fa6a84f25a31b3dfc726/src/mapss/metrics.py) |
| **ViSQOL and Zimtohrli** | Both publish C++ implementation paths and Python interfaces. | No end-to-end Torch waveform backward identified in their documented reference APIs. Python bindings or conversion of outputs to tensors do not preserve the originating waveform's graph. [ViSQOL repository](https://github.com/google/visqol) · [Zimtohrli repository](https://github.com/google/zimtohrli) |
| **torchpaqm, differentiable PAQM** | Public PyTorch loss for audio enhancement, also tested by its authors on bandwidth extension and MP3 restoration. PAQM has a different algorithm and scale from 2f. | **Measured backward** through the raw score on one 44.1 kHz waveform pair. All 22,050 gradient entries were finite. Details and licensed revision are in the [training-loss annotations](listening-evidence.md#training-losses-metric-optimization-and-unpaired-generation). [Paper](https://arxiv.org/abs/2608.02918) · [Source](https://github.com/bvm810/torchpaqm/tree/b3046dbe5280985519e996a773a913e3a808e4ef) |
| **Available Torch training losses** | AudioLabs `torch-pesq` is inspired by PESQ and documents differences such as time and level alignment. CDPAM is an explicit learned perceptual similarity loss with a Torch package. `auraloss` provides multi-resolution STFT and other native losses. | These are the best immediate experiments when we need gradients now. Their validation tasks differ from 2f and the listening comparisons. [Torch-PESQ](https://github.com/audiolabs/torch-pesq) · [CDPAM](https://github.com/pranaymanocha/PerceptualAudio/tree/master/cdpam) · [auraloss](https://github.com/csteinmetz1/auraloss) |

### Evidence from the Seabass export

**MEASURED from the published files.** We joined Seabass’s profile to the original AudioLabs ZIP by the ordered reference/test paths. All 182 unique row keys and all 182 stored target scores matched. Seabass’s stored predictions have mean absolute score error **0.05202** and maximum absolute error **0.72143** on the 0–100 scale. Only 15 of 182 are within 0.0005 of the three-decimal target, including 14 identities. The largest discrepancy is `Algo7/wdrums_inst_sim_3.wav`, with a target of 63.714 and Seabass at 64.43543. The profile also records reference and computed values for both MOVs. Maximum absolute differences are **0.02066 ADB** and **2.34784 AvgModDiff1B**. The MOV reference columns come from Seabass’s archive. The official three-column AudioLabs CSV can authenticate only the scores. This calculation reads published results. It does not rerun all 182 waveforms. [Pinned validation profile](https://github.com/kwatcharasupat/2f-model/blob/1e4623ed42d0756f41da81a2193624b6e2e0c225/tests/assets/sassec/reference_mms_est_profile.csv) · [Upstream regression tolerances](https://github.com/kwatcharasupat/2f-model/blob/1e4623ed42d0756f41da81a2193624b6e2e0c225/tests/core/models/test_sebass.py) · [AudioLabs scores](https://www.audiolabs-erlangen.de/content/resources/00_2019-WASPAA-SEBASS/ReferenceNumbers.csv.zip)

### Related implementations

- **Sori Metrics** implements the complete 2f score in Rust. Its authors compare 92 MP3 pairs against Seabass and report median absolute score difference **0.011** and maximum **0.531**. That is a different corpus and comparator from the AudioLabs six. It is a reasonable third implementation if the first two disagree. [Authors’ comparison](https://github.com/p14jeffwest/sori-metrics/tree/ef86c13e9b3f8cbe82d945a5970c05d25c066a71#2f-vs-seabass-2f-92-pairs) · [Two-file example](https://github.com/p14jeffwest/sori-metrics/blob/ef86c13e9b3f8cbe82d945a5970c05d25c066a71/examples/twof.rs)
- **Google’s Zimtohrli repository** contains a separate external 2f comparator. Its installer pins `akinori-ito/peaqb-fast`, builds a Go wrapper that averages ADB and AvgModDiff1 over the backend’s printed updates and returns the *unclipped* regression. On the stereo path those lines are printed inside the frame loop. Averaging the running MOVs gives a different quantity from reading the final pair of MOVs. That ordering and the precision of the printed fields matter. The wrapper is a plausible additional check on the two features. Its unmodified output does not implement AudioLabs’ clipped score. [Installer and wrapper](https://github.com/google/zimtohrli/blob/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94/install_external_metrics.sh) · [Pinned backend frame loop and final summary](https://github.com/akinori-ito/peaqb-fast/blob/2fa1c8ddf6f4ee30a0ca206944fd7b180f059400/src/peaqb.c#L555)
- **SCOREQ**, the Python/Torch repository associated with Ragano et al., implements a learned speech-quality metric. Its file loader defaults to 16 kHz and its reference score uses the distance between two embeddings. There is no 2f predicted score to enter in this table. **lsg1213/PEAQ_python**, another distinct Python repository, does compute the two relevant PEAQ features in Torch, but its published time-axis and channel handling support our mono experiment only. Downmixing these six recordings would change the experiment. [SCOREQ implementation](https://github.com/alessandroragano/scoreq/blob/878039ea4a3c785849bceddb826e9b88963448a4/src/scoreq/scoreq.py) · [Torch mono study and backward result](#other-implementations-and-training-interfaces)

The Welch and Cohen teaching repository is another genuine Python PEAQ implementation. Its class implements critical-band excitation, bandwidth and noise-to-mask ratio. It omits the modulation and detection features used by the 2f score and explicitly simplifies channel handling. Its bundled MATLAB serves as a reference for those notebooks. [Python class](https://github.com/stephencwelch/Perceptual-Coding-In-Python/blob/2993f57570663768c02745019185091a23f021fe/PEAQPython/PEAQ.py)

## A shared mono excerpt

On the first 33,792 samples from [the Torch PEAQ example](https://github.com/lsg1213/PEAQ_python/tree/147a868fe2cf966db410e0fca43635e5be6ab01f),
we compared `test_clean.wav` with `test_recons.wav` at 48 kHz. We used CPU Torch 2.10.0
in float64 with `Amax=32768` and multiplied normalized inputs by 32,768. We ran
[Seabass 0.1.0](https://pypi.org/project/seabass-2f/0.1.0/) on independent normalized
copies with NumPy 1.26.4 and Numba JIT disabled.

| Implementation | AvgModDiff1B | ADBB | Clipped 2f |
| --- | ---: | ---: | ---: |
| Torch PEAQ with the April 2020 calibration | 60.9287 | 3.0647 | 10.487407 |
| Seabass | 62.8294 | 3.06566 | 10.202656 |

McGill agreement on this excerpt remains unmeasured. On the full ten-second pair,
Seabass returned 9.829040. The printed MATLAB features imply 9.81152 at their
published precision. The full-length Torch attempt yielded no score within 28 seconds.

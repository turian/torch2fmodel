# Which branches explain the sustained waveform gradient discrepancy?

In a historical CPU build, two families of absolute-value sign choices in batch
backward explained the discrepancy. Supplying the scalar signs at both sites
reduced the raw-gradient coordinates outside budget from 29,165 to 0, and
either family alone left thousands outside it. The
[historical result](#historical-cpu-result) gives the details.

For the current CPU wheel we test a different prediction. The [release measurements](../../docs/verification.md#release-qualification-matrix) report zero failed coordinates on the sustained fixture. We run `diagnose_tied_gradients.py --expect-agreement` to require matching signs at all three observed sites and zero gradient failures for each feature and raw score across all six arms. If the native gradient already agrees, we report `both_sites_sufficient` as `null` because there is no discrepancy to explain. Without the option the CLI still requires the historical sign changes and raw-gradient failures.

## Historical CPU result

On the 65,536-sample stereo fixture, we recovered the scalar CPU raw-score gradient across all 131,072 sample coordinates by replacing two families of local derivatives in the batch backward pass. We kept the batch forward calculation fixed. Each family on its own left thousands of coordinates outside the original error budget. [Preregistered experiment](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731111400)

The sustained lane shares the batch with a late-onset identity. Its test and reference right channels are identical. In this run their modulation-pattern difference at absolute frame 15, right channel, band 108 was +1.70e−15 in scalar evaluation and zero in batch evaluation. The derivative chosen by PyTorch for an absolute value changes from +1 to 0. We found 40 scalar-versus-batch sign differences in the test-minus-reference modulation pattern and 98 in the frame-to-frame change in compressed excitation. The first envelope difference was at frame 18, reference stream, left channel, band 42 (zero versus −1.78e−15). [CPU observation](results/sustained-cpu-49515256864.jsonl)

| Scalar signs supplied during batch backward | Raw-gradient coordinates outside budget | Largest absolute residual | AvgModDiff1B-gradient coordinates outside budget |
| --- | ---: | ---: | ---: |
| Native batch | 29,165 | 2.15e−6 | 29,331 |
| Native signs through custom backward | 29,165 | 2.15e−6 | 29,331 |
| Envelope change only | 29,165 | 2.15e−6 | 29,331 |
| Modulation-pattern difference only | 3,026 | 1.99e−6 | 3,030 |
| Both | 0 | 5.80e−20 | 0 |
| Restored native batch | 29,165 | 2.15e−6 | 29,331 |

We applied the original criterion to every coordinate: absolute error at most `1e-10 + 1e-6 × abs(scalar gradient)`. For both-site replacement the largest modulation-feature gradient residual was 5.81e−20. The ADBB gradient stayed bitwise identical across arms. Its maximum residual against scalar was 2.65e−23 throughout. All six arms had zero gradient in the other batch lane. The same-sign and restored-native controls reproduced the original gradients bitwise. The two MOVs, raw score (57.23275430556345), clipped score and observed absolute-value operands agreed bitwise with the native batch baseline in every instrumented arm. [CI measurement](https://github.com/turian/torch2fmodel/actions/runs/49515256864/job/152440338367)

This result localizes the discrepancy to choices in backward on this waveform and build, conditional on the tested tolerance. We repeated the intervention on [eight CUDA profiles with 0.9.5](../cuda/decisions.md). The earliest floating-point operation that produced a different modulation operand remains open. The production scorer continues to use native PyTorch derivatives.

To replay, we install the project wheel in an isolated environment containing CPU Torch and run `python /path/to/checkout/experiments/batch/diagnose_tied_gradients.py` outside the checkout. The recorded run used Python 3.12.12, Torch 2.13.0+cpu, one Torch thread, float64, B=2 and 16-frame chunks. The measured script SHA-256 was `055f7c3f5cb4a0e0b180f31a7d0526813fbbfc34684baff1ba2596de4e4c27ec`. The script reports each arm before classifying whether the intervention sufficed. Counts depend on which floating-point signs differ in that execution. [Measured source](https://github.com/turian/torch2fmodel/blob/b66a1ed6bb31d73cadc3e680dc35c1ed4670feb8/experiments/batch/diagnose_tied_gradients.py)

# Preregistered feature-reduction fixtures

These expectations were written before opening upstream reducer source or running any implementation for this study. They are conditional predictions at the per-frame reduction interfaces. They do not claim that arbitrary independent P and Q values can be obtained from PCM. The frozen English description, including its two readings of the ADB numerator, is at commit `dfbd311`. [Specification](https://github.com/turian-2027/2f-model/blob/dfbd311/research/publications-only/spec.md#stereo-feature-reductions) · [ITU-R BS.1387-1 (2001), Annex 2 §§4.7.2, 5.2.1 and 5.3, pp. 64–67](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=64) · [Kabal v2 (2002), §5.6.1, eqs. 131–132](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=49)

## Inputs and predictions

Each modulation row gives X and W on eligible frames, separately for left and right. Each ADB row gives the already-combined per-frame detection probability P and step count Q. Comparisons use absolute error at most 1e−6. Report measured full precision. The split row has two predictions, so report which one each implementation matches separately. Do not collapse the two readings into one conformance total.

| ID | Numerical input | Predicted output | Discriminates |
| --- | --- | --- | --- |
| M1 | L X=(2,2), W=(1,1). R X=(8,8), W=(9,9). | (2+8)/2 = 5 | Pooling channels before dividing produces 7.4. |
| M2 | L X=(2,6), W=(1,3). R X=(4,12), W=(3,1). | (5+6)/2 = 5.5 | Equal weighting across time produces 6. |
| A1 | P=(0.5,0.75), Q=(0,2) | D=1, log10(2) = 0.3010299956639812 under both readings | Counting the exact tie would give D=2 and 0. |
| A2 | P=(0.25,0.375), Q=(1,2) | D=0, result 0 under both readings | Nonzero Q on undetected frames cannot override the no-detection branch. |
| A3 | P=(0.75,0.25), Q=(2,1) | Kabal: D=1, log10(2) = 0.3010299956639812. All-valid-frame reading of ITU: D=1, log10(3) = 0.47712125471966244. | Isolates whether Q from undetected frames enters the numerator. |
| A4 | P=(0.75), Q=(0) | D=1, sumQ=0, result −0.5 under both readings | Separates zero accumulated steps from zero detected blocks. |

The strict comparison makes P=0.5 unambiguous. A native interface that accepts all frames may require 24 leading neutral frames to position the fixture after the 0.5 s modulation delay at 48 kHz/1024. Give those frames X=W=P=Q=0 and record the padding. Upstream routines that consume eligible frames directly receive the listed values without padding. An empty modulation denominator or no eligible frames has no paper-defined numerical prediction and is outside the scored rows.

## Measurement boundary

Use the pinned McGill reference and try an independently authored implementation from PyEvalAudio or audioeval-rs. Call an original upstream reducer or an exposed per-frame accumulation stage plus its genuine finalizer. A test-only adapter may set up state, supply arrays, call a private upstream function using a test in its own module, or instrument the same stage at its entry without changing its arithmetic. Record the stage and source pin. A wrapper that computes the target reduction itself does not qualify. Do not derive hidden counts, channel weights or intermediate stages from final 2f scores. Distinguish a feature observed directly from internal D or sumQ inferred as a prediction. Mark any inaccessible stage unobservable and retain the denominator when reporting coverage.

Only these six numerical cases are preregistered. Frame boundary behavior, p/q frequency aggregation, codec performance, gradient behavior and waveform-level parity are outside their scope. Avoid sending implementation results to the independent paper/specification reviewers.

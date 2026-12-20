# Do CUDA branch and gradient differences change the reported features?

## Predictions fixed before the replay

We compare the [0.9.5 PyPI wheel](https://pypi.org/project/torch2fmodel/0.9.5/#files)
(`2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2`)
with the pinned McGill v1r0 observations for
[the frozen stereo cases](../mcgill-reference/frozen-challenge/runs.json)
and [the sustained signal](../first-slice/results/mcgill-trace-49228900211.json).
We use one five-lane batch in A–E order and the two-lane sustained and
late-identity batch, float64 with 16-frame chunks. We expect A–C to
disagree in the sign of the level difference at frame 85, band 101, while
D and E serve as controls. We predict that none of those disagreements
changes the pooled detection decision or breaches the absolute limits of
1e-8 for AvgModDiff1B, 1e-9 for ADBB and 4e-8 each for raw and clipped
scores. We reject a planted twice-budget change in each field.

We compare the sustained gradients coordinate by coordinate at
`1e-10 + 1e-6 × abs(scalar)`. We predict that substituting the scalar
absolute-value signs for both the test envelope and the modulation
difference restores the raw gradient within budget with identical forward
values. We track the same right-channel coordinates 37895 and 26605 across
arms. We record reference sign changes separately because that stream is
detached. We keep the strict sign and gradient verdicts independent of
the forward verdict.

We plan one five-minute worker per release GPU profile (T4, A10,
A100-40GB, L40S, H200, B200, RTX-PRO-6000 and advisory B300). We use the
existing pinned CUDA images, stop for unexpected results before extending
the sweep, and keep unavailable devices unmeasured. We treat these probes
as diagnostics and leave the release gate unchanged.

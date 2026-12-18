# Optional boundary rejection and signed frame starts

This post-review repair covers two cases in the frozen English reading that `PaperBounds.lean` could not express directly. Its `keep` function takes a natural-number frame start and always applies the boundary gate. The companion adds a Boolean switch and signed physical frame starts. The source is the existing reading of ITU-R BS.1387-1, Annex 2 §5.2.4.4, and Kabal §6.8. [Frozen reading, clauses 3–5](spec.md#reference-samples-and-frame-coordinates) · [Archived Lean companion](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperFramePolicy.lean)

| Case | Acceptance criterion |
| --- | --- |
| Disabled gate | Keep the supplied candidate list in order, even when the reference is silent and has no bounds. Candidate availability is decided before this gate. |
| Enabled gate | For an absent bound, return an empty list. For valid inclusive bounds `[lo, hi]`, keep a frame starting at signed sample `s` exactly when `s ≤ hi` and `lo < s + 2048`. On every nonnegative start the answer must equal the frozen `PaperBounds.keep`. |
| Negative start at the edge | With inclusive bound `[0, 0]`, start `−2048` misses and `−2047` hits. The exclusive frame endpoint distinguishes the two. |
| Three choices at the file ends | Supply length 2,048 and inclusive bounds `[0, 2047]`. Zero-origin complete frames give `[0]`. Zero-origin padded frames containing any real sample give `[0, 1024]`. Starting the latter grid half a frame earlier, at `−1024`, gives `[−1024, 0, 1024]`. |

The 1,024-sample hop and the 2,048-sample frame width are fixed. A caller chooses the grid origin and available frames. The examples exercise the choices recorded in the original reading and make no claim about which finite-file convention a scorer uses. The silent example computes its bounds from five zero-valued stereo PCM16 samples. The grid examples supply the bound directly.

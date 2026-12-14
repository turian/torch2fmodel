# Selecting from a supplied list of frame starts

The selector takes an on/off flag, optional bounds and a finite ordered list of available frame starts. Bounds, when present, are a pair (lo, hi) of nonnegative integers. Starts are signed integers, so a candidate can start before sample zero. Each start s denotes the 2048 integer sample positions from s through s + 2047.

With the flag off, keep every supplied start for every choice of bounds. With the flag on and bounds absent, keep none. With the flag on and bounds (lo, hi) present, keep precisely those s satisfying both s ≤ hi and lo < s + 2048, comparing signed integers after converting the bounds. For lo ≤ hi this means intersection with the inclusive interval [lo, hi]. The calculation accepts arbitrary pairs and applies the same inequalities without first checking their order. Filtering preserves the order and multiplicity of surviving entries. The selector obtains its candidates from the caller. It takes no recording length, and does not itself generate a grid, choose a boundary convention, or construct or pad any samples.

Two universal guarantees establish that selecting with the flag off returns the original list and selecting with the flag on and absent bounds returns the empty list. A third establishes that on every nonnegative start, converted to a signed integer, selection with the flag on gives the same single-start decision as the imported reference-bounds rule, for every choice of optional bounds. That rule computes reference bounds from first and last passing five-sample stereo windows. For the concrete reference consisting of five pairs of silence codes (32,768 in each channel), its bounds are proved absent. For every supplied candidate list, that same silent reference therefore allows all candidates with the flag off and yields the empty list with it on.

A separate grid constructor accepts any signed origin g and nonnegative count c and emits g + 1024n in order, for n = 0 through c − 1. A count of zero yields an empty list. Two independent candidate predicates take a nonnegative source length L and a signed start s. The complete-frame test requires 0 ≤ s and s + 2048 ≤ L. The real-sample test requires L > 0, s < L and s + 2048 > 0, so the frame contains at least one sample from the source positions 0 through L − 1. These operations make different candidate lists possible before the bounds filter.

Three proved examples share L = 2048, bounds (0, 2047) and enabled selection:

- Start a three-point grid at 0 and require a complete frame. Only start 0 survives.
- Use the same grid and require any real sample. Starts 0 and 1024 survive, in that order.
- Start a four-point grid at −1024 and require any real sample. Starts −1024, 0 and 1024 survive, in that order.

A separate edge case fixes bounds (0, 0) and enables selection. A frame starting at −2048 ends at −1 and is rejected. A frame starting at −2047 ends at 0 and is kept.

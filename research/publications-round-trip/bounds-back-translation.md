# Finding bounds and deciding whether a frame intersects them

The input reference is a finite ordered list of stereo samples. Each sample is a pair of 16-bit codes, each an integer from 0 through 65,535. Subtract 32,768 from a code in signed integer arithmetic, then take the absolute value as a nonnegative integer. Thus 32,768 represents zero, 32,727 represents −41, and code 0 has magnitude 32,768. Conversion does not wrap at the most negative value.

Given a list of stereo samples and a function that selects a code from a pair, sum the magnitudes of its selected codes over the whole list. The channel test is true precisely when that sum is strictly greater than 200. The stereo test calls this test once on the first component of every pair and once on the second component. Either channel passing suffices. The two channel sums are evaluated separately.

For a reference of length N, consider the five consecutive stereo samples starting at each zero-based index i in increasing order from 0 through N − 5 inclusive. When N < 5 the candidate list is empty. The result of the start-index calculation is the list of all such i for which the stereo test passes. If this list is empty, return absent bounds. Otherwise return the pair (first passing start, last passing start + 4). These are inclusive sample indices. Gaps between passing windows remain inside the returned pair.

The frame decision takes optional bounds and an arbitrary nonnegative integer start s. With absent bounds it returns false for every s, a universally proved result. With a pair (lo, hi) it returns the truth of both inequalities s ≤ hi and lo < s + 2048. For ordered inclusive bounds this tests whether [s, s + 2047] and [lo, hi] have a sample in common. The predicate takes the pair as supplied and does not check its order. Neither a particular grid of starts nor a source length is an argument to this decision.

Bounds are computed from the reference alone. One theorem fixes a reference r and proves that passing either of two arbitrary additional stereo lists to a function which always returns the bounds of r gives the same answer. The additional lists are ignored by construction.

The following cases are established individually. Sample pairs are written as signed values after subtracting 32,768.

- Four copies of (+201, 0) give absent bounds, since there is no complete window.
- Five copies of (−40, −40) give absent bounds. Each channel sums to exactly 200.
- One (0, −41) followed by four (0, −40) gives (0, 4), since the second channel sums to 201.
- Four (0, 0), one (+201, 0), then four (0, 0) give (0, 8). The five windows starting from 0 through 4 all contain the middle sample.
- For bounds (2048, 2056), starts 0 and 3072 are rejected. Starts 1024 and 2048 are kept.

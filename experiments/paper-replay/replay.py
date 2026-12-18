"""Pure-Python sliding-sum reference for the publication-derived PCM16 boundary reading."""
import struct


def materialize(case):
    data = bytearray(4 * case["length"])
    for index, channel, value in case["events"]:
        if not (0 <= index < case["length"] and channel in (0, 1)):
            raise ValueError(case["name"])
        struct.pack_into("<h", data, 4 * index + 2 * channel, value)
    return data


def expected(data):
    samples = list(struct.iter_unpack("<hh", data))
    # Two independent running sums of the most recent five sample magnitudes.
    sums = [0, 0]
    lo = hi = None
    for i, pair in enumerate(samples):
        for ch in (0, 1):
            sums[ch] += abs(pair[ch])
            if i >= 5:
                sums[ch] -= abs(samples[i - 5][ch])
        if i >= 4 and max(sums) > 200:
            if lo is None:
                lo = i - 4
            hi = i
    candidates = list(range(-1024, len(samples), 1024))
    if lo is None:
        return None, [None, [], candidates]
    retained = [s for s in candidates if s <= hi and lo < s + 2048]
    earliest = next(s // 1024 for s in candidates if 0 <= s <= lo < s + 2048)
    return [lo, earliest, hi], [[lo, hi], retained, candidates]

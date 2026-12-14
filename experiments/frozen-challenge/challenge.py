#!/usr/bin/env python3
"""Independent synthetic 48 kHz stereo challenge, revision 1.

Run with Python 3.8+ and one NEW output directory as its sole argument. Every
file is a two-channel signed 16-bit little-endian PCM RIFF WAVE. Channel order
is L,R. Each file has 196608 stereo samples (192 hops, 4.096 seconds).
Index i is the zero-based stereo sample position from file origin, j=i//1024.
All half-open intervals below are in hops. No quantization, dithering, resampling
or file alignment is performed after the transformations below.

Pairs in observation order:
 A  Asymmetric anchor. Two active reference blocks [12,70) and [114,184)
    have different dominant channels. The test alters the two differently.
 B  Exchange L,R in BOTH A waveforms, after constructing the complete pair.
 C  Negate every sample in BOTH A waveforms after construction. No input
    sample reaches -32768. Integer negation is exact and involutive.
 D  Keep A reference bit-identical. Insert high-energy stereo test-only bursts
    in [0,7), [82,102), and [187,192), before, between and after the reference
    active blocks. A and D have exactly the same test everywhere else.
 E  Keep D test bit-identical and zero the entire first active block of its
    reference. Preserve the second active block and all file coordinates.

Freeze these observations and decisions BEFORE running the scorer:
 1. Record the tested commit, invocation, profile, precision and WAV hashes.
    Verify transformations on decoded integers (every sample of both channels).
    Require a genuinely asymmetric A, a differing test in each D burst, and
    a nonzero reference in each active block. Record any failed precondition
    as an invalid execution. Run A,B,C,D,E in this order. Reset scorer state
    between files, preserve all normal within-file state and analyze from the
    file origin. Compare on native file coordinates (FFT 2048, hop 1024).
 2. First record the reference-gating output (native boundaries, ranges or
    admitted-frame booleans as implemented). A versus D must match exactly
    in coordinates and decisions because the contract makes gating depend
    only on the reference. Keep this distinct from later test-dependent
    selection or feature branches. A changed A/D gate falsifies this contract
    on this case. E is the sensitivity control: predict that loss of the first
    active reference block removes an early admission or moves the start
    later versus D. This prediction assumes a gate sensitive to sustained
    reference activity; the contract alone gives no threshold or boundary.
    If sensitivity is absent or unavailable, label the A/D equality result
    nondiscriminating or unmeasured, respectively. There is no D/E score
    prediction and no A/D score prediction.
 3. For B then C, record shapes and native gate/branch decisions, then
    ordered per-channel magnitude/energy features where exposed, pooled
    features, raw score, and clipped score, in that diagnostic order.
    B predicts exchange of channel-indexed values, preservation of pooled
    scalar values, and exact discrete agreement after exchanging channel
    labels wherever applicable. This is a hypothesis of symmetric channel
    processing and pooling; stereo input alone does not guarantee symmetry.
    C predicts preserved gate decisions, magnitude/energy features, downstream
    magnitude-derived decisions and scores, under common exact polarity
    inversion. Its rationale is sign-equivariant linear analysis followed by
    magnitude and level comparisons. A sign-sensitive operation could falsify
    this hypothesis. Signed intermediates are outside this equality test.
    No comparison of branch decisions unrelated to these symmetries is implied.
 4. Require exact shapes and discrete values for the registered comparisons.
    For every compared scalar u,v in floating features or scores, require
    finiteness and abs(u-v) <= 1e-12 + 1e-10*max(abs(u),abs(v)). This is a
    challenge budget for CPU binary64, not a published model tolerance. Record
    the first mismatching file/frame/channel/feature and the two values. Report
    score agreement and stage coverage independently. An unavailable trace is
    unmeasured. A clipped tie alone cannot establish a raw-score prediction.
    No historical score target is assumed.

The generator uses only integer operations and Python's standard library.
"""
import hashlib
import struct
import sys
from pathlib import Path

HOP = 1024
SAMPLES = 192 * HOP
NAMES = ("A", "B", "C", "D", "E")


def tri(i, period, phase, amplitude):
    pos = (i + phase) % period
    signed = 4 * pos - period if 2 * pos < period else 3 * period - 4 * pos
    return amplitude * signed // period


def advance(x):
    # Xorshift32. Each channel advances once at every sample, even in silence.
    x ^= (x << 13) & 0xffffffff
    x ^= x >> 17
    x ^= (x << 5) & 0xffffffff
    return x


def anchor(i, hop, noise_l, noise_r, prev_l):
    if 12 <= hop < 70:
        l = tri(i, 137, 11, 10500) + tri(i, 53, 3, 1700) + noise_l
        r = tri(i, 83, 7, 3700) + noise_r
        tl = (3 * l + prev_l) // 4
        tr = r // 2 + tri(i, 29, 13, 1200)
    elif 114 <= hop < 184:
        l = tri(i, 109, 2, 4300) + noise_l
        r = tri(i, 167, 31, 9400) + tri(i, 67, 5, 2200) + noise_r
        tl = max(-1550, min(1550, l))
        tr = (7 * r) // 8 + tri(i, 37, 17, 900)
    else:
        l = r = tl = tr = 0
    return (l, r), (tl, tr)


def riff(payload):
    fmt = struct.pack("<HHIIHH", 1, 2, 48000, 192000, 4, 16)
    return (b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVEfmt "
            + struct.pack("<I", 16) + fmt + b"data"
            + struct.pack("<I", len(payload)) + payload)


def generate(out):
    out.mkdir()
    buffers = {name: (bytearray(), bytearray()) for name in NAMES}
    state_l = 0x611e3d71
    state_r = 0x8a52c1bd
    prev_l = 0
    pack = struct.Struct("<hh").pack
    for i in range(SAMPLES):
        hop = i // HOP
        state_l = advance(state_l)
        state_r = advance(state_r)
        noise_l = (state_l >> 22) - 512
        noise_r = (state_r >> 23) - 256
        ref, test = anchor(i, hop, noise_l, noise_r, prev_l)
        prev_l = ref[0]
        if hop < 7 or 82 <= hop < 102 or 187 <= hop:
            test_burst = (tri(i, 61, 4, 16300), tri(i, 89, 17, 14900))
        else:
            test_burst = test
        late_ref = (0, 0) if 12 <= hop < 70 else ref
        cases = ((ref, test),
                 (ref[::-1], test[::-1]),
                 ((-ref[0], -ref[1]), (-test[0], -test[1])),
                 (ref, test_burst),
                 (late_ref, test_burst))
        for name, (r, t) in zip(NAMES, cases):
            buffers[name][0].extend(pack(*r))
            buffers[name][1].extend(pack(*t))
    for name in NAMES:
        for role, pcm in zip(("ref", "test"), buffers[name]):
            filename = name + "-" + role + ".wav"
            data = riff(pcm)
            (out / filename).write_bytes(data)
            print(hashlib.sha256(data).hexdigest(), filename)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: challenge.py NEW_OUTPUT_DIRECTORY")
    generate(Path(sys.argv[1]))

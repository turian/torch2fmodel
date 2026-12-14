"""Recreate issue 111's frozen corpus and check each transform on decoded stereo PCM."""
import hashlib
import struct
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = "ABCDE"
HOP = 1024
SAMPLES = 192 * HOP
BURSTS = ((0, 7), (82, 102), (187, 192))
GENERATOR = "5ecaf6267779341b4df55efa50074a0e87d8390a99c93dd9ce801f145aacf3c9"
MANIFEST = "cea81690c50ab9eee22d066906a5d5c62d1893be6790aa644079929c0765e5c7"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs(out):
    generator = HERE / "challenge.py"
    manifest = HERE / "wav-sha256.txt"
    require(digest(generator) == GENERATOR, "Frozen generator SHA-256 changed")
    require(digest(manifest) == MANIFEST, "Frozen WAV manifest SHA-256 changed")
    subprocess.run([sys.executable, generator, out], check=True)
    expected = {name: sha for sha, name in
                (line.split() for line in manifest.read_text().splitlines())}
    require(sorted(expected) == sorted(p.name for p in out.iterdir()), "Unexpected WAV names")
    streams = []
    for case in CASES:
        for role in ("ref", "test"):
            path = out / f"{case}-{role}.wav"
            require(digest(path) == expected[path.name], f"Unexpected WAV hash {path.name}")
            with wave.open(str(path), "rb") as f:
                require((f.getnchannels(), f.getsampwidth(), f.getframerate(),
                         f.getnframes(), f.getcomptype()) == (2, 2, 48000, SAMPLES, "NONE"),
                        f"Unexpected WAV layout {path.name}")
                data = f.readframes(SAMPLES)
                require(len(data) == 4 * SAMPLES, f"Incomplete PCM {path.name}")
                streams.append(struct.iter_unpack("<hh", data))
    asymmetric = [False, False]
    active = [False, False]
    changed = [0, 0, 0]
    for i, (ar, at, br, bt, cr, ct, dr, dt, er, et) in enumerate(zip(*streams, strict=True)):
        hop = i // HOP
        require(br == ar[::-1] and bt == at[::-1], f"B channel exchange at {i}")
        require(cr == (-ar[0], -ar[1]) and ct == (-at[0], -at[1]), f"C polarity at {i}")
        require(dr == ar and et == dt, f"D/E repeated data at {i}")
        require(er == ((0, 0) if 12 <= hop < 70 else ar), f"E reference at {i}")
        asymmetric[0] |= ar[0] != ar[1]
        asymmetric[1] |= at[0] != at[1]
        if 12 <= hop < 70:
            active[0] |= ar != (0, 0)
        if 114 <= hop < 184:
            active[1] |= ar != (0, 0)
        for n, (first, stop) in enumerate(BURSTS):
            if first <= hop < stop:
                changed[n] += dt != at
                break
        else:
            require(dt == at, f"D test outside a burst at {i}")
    require(all(asymmetric) and all(active) and all(changed), "Degenerate challenge")
    return {"wav_sha256": expected, "changed_burst_samples": changed}

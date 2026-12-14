"""Deterministic stereo source shared by native capture and tensor replay."""
import struct
import wave


def write_signal(path, degraded):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        pcm = bytearray()
        for i in range(65536):
            left = (6000 if (i // 37) % 2 else -6000) if i >= 1504 else 0
            right = (4500 if (i // 53) % 2 else -4500) if i >= 1504 else 0
            if degraded and i < 1024:
                left = 22000 if (i // 7) % 2 else -22000
            pcm.extend(struct.pack("<hh", left, right))
        wav.writeframes(pcm)

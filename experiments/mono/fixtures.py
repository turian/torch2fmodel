"""Generate the frozen, signed-PCM16 48 kHz WAVs using exact integer arithmetic."""
import hashlib
import struct
import wave


CASES = {
    "identity": ("active", "active"),
    "broadband": ("active", "broadband"),
    "delayed-identity": ("delayed", "delayed"),
    "preroll": ("delayed", "early"),
    "padded-eof": ("full", "tail"),
    "duplicated-stereo": ("duplicate-active", "duplicate-broadband"),
}


def generate(directory):
    records = {}
    for name in sorted({signal for pair in CASES.values() for signal in pair}):
        duplicate = name.startswith("duplicate-")
        kind = name.removeprefix("duplicate-")
        tail = kind in ("tail", "full")
        count = 66036 if tail else 65536
        onset = 8196 if kind in ("delayed", "early") else 0
        end = count if tail else 62464
        noise = 0x5EA5
        pcm = bytearray()
        for i in range(count):
            noise = (1664525 * noise + 1013904223) & 0xFFFFFFFF
            x = (6000 if i // 37 % 2 else -6000) if onset <= i < end else 0
            if (kind == "broadband" and i < end) or (kind == "tail" and i >= count - 600):
                x += (noise >> 20) - 2048
            if kind == "early" and 6144 <= i < 8192:
                x = 22000 if i // 7 % 2 else -22000
            sample = struct.pack("<h", x)
            pcm.extend(sample * (2 if duplicate else 1))
        path = directory / (name + ".wav")
        with wave.open(str(path), "wb") as wav:
            wav.setparams((2 if duplicate else 1, 2, 48000, 0, "NONE", ""))
            wav.writeframes(pcm)
        records[name] = {"channels": 2 if duplicate else 1, "samples": count,
                         "wav_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "interleaved_s16le_sha256": hashlib.sha256(pcm).hexdigest()}
    return records

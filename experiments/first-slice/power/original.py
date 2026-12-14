"""Capture the calibrated power bins of the existing temporal trace's test frame."""
import base64
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "temporal"))
from capture import extract, write_signal


def main():
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        source = extract("mcgill", tmp) / "PQevalAudio"
        write_signal(tmp / "test.wav", degraded=True)
        with wave.open(str(tmp / "test.wav"), "rb") as wav:
            assert wav.getparams()[:3] == (2, 2, 48000)
            frame = [left for left, _ in struct.iter_unpack("<hh", wav.readframes(2048))]
        frame_bytes = struct.pack("<2048h", *frame)
        (tmp / "counts").write_text("".join(f"{x}\n" for x in frame))
        subprocess.run(["octave", "--no-gui", "--quiet", "--norc", HERE / "capture.m"],
                       check=True, env=dict(os.environ, MCGILL_SOURCE=str(source),
                                            POWER_INPUT=str(tmp / "counts"), POWER_OUTPUT=str(tmp / "bins")))
        bins = (tmp / "bins").read_bytes()
        print("power-input-sha256", hashlib.sha256(frame_bytes).hexdigest())
        print("power-output-sha256", hashlib.sha256(bins).hexdigest())
        frozen = HERE / "mcgill-test-left-0.f64le"
        if frozen.exists():
            if frozen.read_bytes() != bins:
                raise ValueError("Original McGill trace changed")
        else:
            data = base64.b64encode(zlib.compress(bins, 9)).decode()
            for i in range(0, len(data), 800):
                print("POWER_TRACE", data[i:i + 800])


if __name__ == "__main__":
    main()

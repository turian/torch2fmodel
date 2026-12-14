"""Capture the calibrated power bins of the existing temporal trace's test frame."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "temporal"))
from capture import extract, write_signal


def main():
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        source = extract("mcgill", tmp) / "PQevalAudio"
        write_signal(tmp / "test.wav", degraded=True)
        with wave.open(str(tmp / "test.wav"), "rb") as wav:
            if wav.getparams()[:3] != (2, 2, 48000):
                raise ValueError("Expected stereo PCM16 at 48 kHz")
            frame = [left for left, _ in struct.iter_unpack("<hh", wav.readframes(2048))]
        frame_bytes = struct.pack("<2048h", *frame)
        if hashlib.sha256(frame_bytes).hexdigest() != "3d067bd7cc8e2679683721383422180c5155a7f00e3babd19728a30d43fd4e48":
            raise ValueError("Decoded power-probe samples differ from the frozen input")
        (tmp / "counts").write_text("".join(f"{x}\n" for x in frame))
        subprocess.run(["octave", "--no-gui", "--quiet", "--norc", HERE / "capture.m"],
                       check=True, env=dict(os.environ, MCGILL_SOURCE=str(source),
                                            POWER_INPUT=str(tmp / "counts"), POWER_OUTPUT=str(tmp / "bins")))
        bins = (tmp / "bins").read_bytes()
        print("power-input-sha256", hashlib.sha256(frame_bytes).hexdigest())
        print("power-output-sha256", hashlib.sha256(bins).hexdigest())
        frozen = HERE / "mcgill-test-left-0.f64le"
        if frozen.read_bytes() != bins:
            raise ValueError("Original McGill power bins changed")


if __name__ == "__main__":
    main()

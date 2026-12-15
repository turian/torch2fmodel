"""Observe the installed public API, without loading expected answers."""
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import platform
import sys
import wave

import torch
import torch2fmodel as product


def read_stereo():
    samples = bytearray(sys.stdin.buffer.read(65536 * 4))
    if len(samples) != 65536 * 4:
        raise ValueError("Incomplete stereo PCM16LE input")
    wav = io.BytesIO()
    with wave.open(wav, "wb") as output:
        output.setparams((2, 2, 48000, 0, "NONE", ""))
        output.writeframes(samples)
    signal = torch.frombuffer(samples, dtype=torch.int16).reshape(-1, 2).T.contiguous()
    return hashlib.sha256(wav.getvalue()).hexdigest(), signal


def main():
    dist = metadata.distribution("torch2fmodel")
    install = Path(product.__file__).resolve()
    owned = {dist.locate_file(file).resolve() for file in dist.files or []}
    loaded = {Path(mod.__file__).resolve() for name, mod in sys.modules.items()
              if name == "torch2fmodel" or name.startswith("torch2fmodel.")}
    prefix = Path(sys.prefix).resolve()
    if (dist.version != "0.9.0" or not sys.flags.isolated or not loaded <= owned
            or not all(path.is_relative_to(prefix) for path in loaded) or sys.byteorder != "little"):
        raise RuntimeError(f"Unexpected installation: {dist.version} {install} in {prefix}")
    torch.set_num_threads(1)
    if platform.python_version() != "3.12.12" or torch.__version__ != "2.13.0+cpu":
        raise RuntimeError(f"Unexpected runtime: {platform.python_version()}, {torch.__version__}")
    Path(sys.argv[1]).write_text(json.dumps(dict(install=str(install), python=platform.python_version(), torch=torch.__version__,
                          architecture=platform.machine(), threads=torch.get_num_threads())))

    ref_hash, reference = read_stereo()
    test_hash, test = read_stereo()
    if sys.stdin.buffer.read(1):
        raise ValueError("Trailing stereo PCM16LE input")

    def emit(key, *values):
        print(f"{key}\t" + " ".join(map(str, values)))

    emit("reference_wav_sha256", ref_hash)
    emit("test_wav_sha256", test_hash)
    plan = product.mcgill_read_plan(reference)
    emit("bounds", *plan.bounds)
    for left, right in zip(plan.reads(reference), plan.reads(test), strict=True):
        emit("read", left.sample_start, right.sample_start, left.retained_relative)
    for frame in plan.retained:
        emit("retained", frame)
    features = product.features(reference, test)
    score = product.score(reference, test)
    emit("AvgModDiff1B", features.avg_mod_diff_1b.item())
    emit("ADBB", features.adb_b.item())
    emit("raw", score.raw.item())
    emit("clipped", score.clipped.item())


if __name__ == "__main__":
    main()

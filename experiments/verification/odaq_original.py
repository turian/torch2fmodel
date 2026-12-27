"""Run the original McGill driver on staged pairs, in a process that never loads the wheel.

We start this file with `python -I -S`. Without site-packages, neither the package under test
nor Torch can be imported here, so it uses the standard library alone.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import wave

# The same reader as experiments/odaq/score_stage.py, which we cannot import because it loads Torch.
READER_SHA256 = "0a48b80c61e71ab6cda813679a7c699a1bc679565fdb717f8be33a63c7ee37c3"


def emit(data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def load_reader(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != READER_SHA256:
        raise ValueError("unexpected torchzimtohrli ODAQ reader")
    reader = ModuleType("odaq")
    exec(compile(source, str(path), "exec"), vars(reader))
    return reader


def pcm16(data):
    """Return the interleaved PCM16 bytes of planar stereo float32, which must be exact."""
    planar = array("f", data)
    counts = array("h", [int(x * 32768) for x in planar])
    if array("f", [c / 32768 for c in counts]) != planar:
        raise ValueError("staged samples are not exact PCM16")
    n = len(counts) // 2
    stereo = array("h", bytes(4 * n))
    stereo[::2], stereo[1::2] = counts[:n], counts[n:]
    return stereo.tobytes()


def save_wav(path, raw):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", ""))
        f.writeframes(raw)
    with wave.open(str(path), "rb") as f:
        if 4 * f.getnframes() != len(raw) or f.readframes(f.getnframes()) != raw:
            raise ValueError("WAV round trip")


def study(product, request):
    from evaluate import observe, prepare_observer
    from trace import ARCHIVES

    stage = Path(request["stage"])
    reader = load_reader(Path("reader.py"))
    # The authenticated manifest also carries listener ratings. Return only the PCM inputs.
    fields = ("id", "samples_per_channel", "reference_sha256", "estimate_sha256")
    pairs = [{key: pair[key] for key in fields}
             for pair in reader.inventory(stage, request["manifest"])]
    emit(dict(pairs=pairs, python=sys.version.split()[0],
              octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
              ffmpeg=json.loads((stage / "manifest.json").read_text())["ffmpeg"],
              mcgill_archive_sha256=ARCHIVES["mcgill"][0],
              observer_revision=subprocess.check_output(
                  ["git", "-C", str(product), "rev-parse", "HEAD"], text=True).strip()))

    @lru_cache(maxsize=32)  # Many pairs share one reference.
    def samples(digest, n):
        return pcm16(reader.checked(stage / f"{digest}.f32le", digest, 2 * n * 4))

    with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=request["workers"]) as pool:
        source, shims = prepare_observer(Path(tmp))

        def original(pair):
            with TemporaryDirectory() as work:
                root = Path(work)
                for name, role in (("ref", "reference"), ("test", "estimate")):
                    save_wav(root / f"pair-{name}.wav",
                             samples(pair[role + "_sha256"], pair["samples_per_channel"]))
                row, _ = observe("pair", root, source, shims, root)
            scores = row["features_and_score"]
            return dict(pair=[pair["reference_sha256"], pair["estimate_sha256"]],
                        bounds=row["bounds"], warmup=row["warmup"], stored=row["stored"],
                        reads=row["reads"], detected=row["pc_mask"],
                        avg_mod_diff_1b=scores["avg_mod_diff1"], adb_b=scores["adb"],
                        raw=scores["raw"], clipped=scores["clipped"])

        for line in sys.stdin:
            emit(list(pool.map(original, json.loads(line))))


def main():
    if not sys.flags.isolated or not sys.flags.no_site or sys.byteorder != "little":
        raise RuntimeError("Expected a little-endian interpreter started with -I -S")
    product = Path(sys.argv[1])
    sys.path.insert(1, str(product.resolve() / "experiments" / "frozen-challenge"))
    study(product, json.loads(input()))


if __name__ == "__main__":
    main()

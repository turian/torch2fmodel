"""Call the installed public selector on raw mono PCM16LE. We receive no predictions."""
from hashlib import sha256
from importlib import metadata
import inspect
import json
from pathlib import Path
import platform
import struct
import sys
import zipfile

import torch
import torch2fmodel as product


def portable(wheel):
    print(json.dumps(dict(schema="verify2fmodel-results-v1", implementation="torch2fmodel",
                          revision=sha256(wheel.read_bytes()).hexdigest(),
                          stages=["calibration", "boundary"])))
    for case in json.load(sys.stdin):
        recipe = case.pop("recipe")
        if case["stage"] == "calibration":
            mod, adb = [torch.tensor(recipe[k], dtype=torch.float64) for k in ("AvgModDiff1B", "ADBB")]
            data = struct.pack("<dd", mod.item(), adb.item())
            result = product.score_from_features(mod, adb)
            case.update(raw=result.raw.item(), clipped=result.clipped.item())
        elif case["stage"] == "boundary":
            pcm = torch.zeros((2, recipe["samples"]), dtype=torch.int16)
            for channel, key in enumerate(("left", "right")):
                for start, stop, level in recipe[key]:
                    pcm[channel, start:stop] = level
            data = bytes(pcm.T.contiguous().untyped_storage())
            result = product.mcgill_frames(pcm)
            case.update(start=result.bounds[0], end=result.bounds[1], retained=result.frames.tolist())
        else:
            raise ValueError("Unsupported portable stage")
        print(json.dumps(dict(case, input_sha256=sha256(data).hexdigest()), allow_nan=False))


def main():
    dist = metadata.distribution("torch2fmodel")
    wheel = Path(sys.argv[1])
    module = Path(inspect.getfile(product.mcgill_frames)).resolve()
    owned = {dist.locate_file(file).resolve() for file in dist.files or []}
    if not sys.flags.isolated or sys.byteorder != "little" or dist.version != "0.9.0":
        raise RuntimeError("Expected isolated little-endian run with torch2fmodel 0.9.0")
    with zipfile.ZipFile(wheel) as archive:
        for source in [Path(product.__file__).resolve(), module,
                       Path(inspect.getfile(product.score_from_features)).resolve()]:
            name = f"torch2fmodel/{source.name}"
            if (source not in owned or not source.is_relative_to(Path(sys.prefix).resolve())
                    or source.read_bytes() != archive.read(name)):
                raise RuntimeError(f"Installed {source} does not match {wheel}")
    torch.set_num_threads(1)
    if sys.argv[2:] == ["--portable"]:
        return portable(wheel)
    rows = []
    while pcm := sys.stdin.buffer.read(10):
        reference = torch.frombuffer(bytearray(pcm), dtype=torch.int16).view(1, 5)
        digest = sha256(bytes(reference.untyped_storage())).hexdigest()
        result = product.mcgill_frames(reference)
        rows.append(dict(pcm_sha256=digest, bounds=result.bounds, frames=result.frames.tolist()))
    print(json.dumps(dict(wheel_sha256=sha256(wheel.read_bytes()).hexdigest(), rows=rows,
                          module=str(module), module_sha256=sha256(module.read_bytes()).hexdigest(),
                          python=platform.python_version(), torch=torch.__version__, device="cpu")))


if __name__ == "__main__":
    main()

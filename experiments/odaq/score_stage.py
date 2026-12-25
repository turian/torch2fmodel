"""Compare the installed 2f wheel's scalar and batched scores on a private ODAQ stage."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType
import zipfile

import torch
import torch2fmodel as twof
from torch2fmodel.batch import features_batch
from torch2fmodel.score import score_from_features
from torch2fmodel.waveform import features as waveform_features


READER_SHA256 = "0a48b80c61e71ab6cda813679a7c699a1bc679565fdb717f8be33a63c7ee37c3"
LIMITS = {"avg_mod_diff_1b": 1e-8, "adb_b": 1e-9, "raw": 4e-8, "clipped": 4e-8}


def load_reader(path):
    # Execute exactly the reviewed bytes, independent of import paths and cached bytecode.
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != READER_SHA256:
        raise ValueError("unexpected torchzimtohrli ODAQ reader")
    reader = ModuleType("odaq")
    exec(compile(source, str(path), "exec"), vars(reader))
    return reader


def wheel_hash(path):
    package = Path(twof.__file__).resolve().parent
    if Path(sys.prefix).resolve() not in package.parents:
        raise ValueError("expected an installed wheel")
    payload = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(payload)) as wheel:
        paths = sorted(p for p in wheel.namelist() if p.startswith("torch2fmodel/") and p.endswith(".py"))
        local = sorted(str(p.relative_to(package.parent)) for p in package.rglob("*.py"))
        if paths != local or any(wheel.read(p) != (package.parent / p).read_bytes() for p in paths):
            raise ValueError("installed modules differ from the supplied wheel")
    return hashlib.sha256(payload).hexdigest()


def pcm(reader, stage, pair, role):
    digest, n = pair[role + "_sha256"], pair["samples_per_channel"]
    data = reader.checked(stage / f"{digest}.f32le", digest, 2 * n * 4)
    counts = torch.frombuffer(bytearray(data), dtype=torch.float32).view(2, n) * 32768
    if not ((counts >= -32768) & (counts <= 32767) & (counts == counts.trunc())).all():
        raise ValueError(f"{pair['id']}: {role} is not exact PCM16")
    return counts.to(torch.int16)


def values(features):
    score = score_from_features(*features)
    return torch.stack((*features, *score), -1)


@torch.inference_mode()
def compare(reader, stage, pairs, device):
    if sys.byteorder != "little":
        raise RuntimeError("the ODAQ stage requires a little-endian host")
    results = {}
    for batch in reader.batches(pairs):
        refs, tests = (torch.stack([pcm(reader, stage, pair, role) for pair in batch])
                       for role in ("reference", "estimate"))
        # The scalar path goes first, so that a rejection by the calibration names its pair.
        scalar = []
        for pair, ref, test in zip(batch, refs, tests, strict=True):
            try:
                scalar.append(values(waveform_features(ref, test)))
            except ValueError as error:
                raise ValueError(f"{pair['id']}: {error}") from error
        features = features_batch(refs.to(device), tests.to(device))
        for pair, finite in zip(batch, torch.stack(tuple(features), -1).isfinite().all(-1).tolist()):
            if not finite:
                raise ValueError(f"{pair['id']}: nonfinite batch feature")
        actual = values(features)
        if actual.device.type != device or actual.shape != (len(batch), 4):
            raise ValueError("expected one joint-stereo result per pair on the requested device")
        actual = actual.cpu()
        for pair, ref, expected, observed in zip(batch, refs, scalar, actual, strict=True):
            if not (torch.isfinite(expected).all() and torch.isfinite(observed).all()):
                raise ValueError(f"{pair['id']}: nonfinite score or feature")
            for name, limit, a, b in zip(LIMITS, LIMITS.values(), expected.tolist(), observed.tolist(), strict=True):
                if abs(a - b) > limit or (name == "raw" and (a <= 0, a >= 100) != (b <= 0, b >= 100)):
                    raise ValueError(f"{pair['id']}: {name} differs, scalar {a}, batch {b}")
            results[pair["id"]] = {
                "id": pair["id"], "reference_sha256": pair["reference_sha256"],
                "estimate_sha256": pair["estimate_sha256"], "samples_per_channel": ref.shape[1],
                "scalar": dict(zip(LIMITS, expected.tolist(), strict=True)),
                "batch": dict(zip(LIMITS, observed.tolist(), strict=True)),
            }
    return [results[p["id"]] for p in pairs]


def run(reader_path, wheel, stage, manifest_sha256, output, device="cpu"):
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new private output file")
    reader = load_reader(reader_path)
    digest = wheel_hash(wheel)
    pairs = reader.inventory(stage, manifest_sha256)
    result = dict(version=reader.VERSION, manifest_sha256=manifest_sha256,
                  reader_sha256=READER_SHA256, wheel_sha256=digest, torch=torch.__version__,
                  profile="twof-mcgill-v1r0", batch_device=device, limits=LIMITS,
                  rows=compare(reader, stage, pairs, device))
    with NamedTemporaryFile(mode="w", dir=output.parent) as temp:
        json.dump(result, temp, allow_nan=False)
        temp.flush()
        os.link(temp.name, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reader_path", "wheel", "stage", "manifest_sha256", "output"):
        parser.add_argument(arg, type=str if arg == "manifest_sha256" else Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(parser.parse_args()))

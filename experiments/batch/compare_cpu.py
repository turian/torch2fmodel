"""Check one CPU forward case per process. See compare_cpu.md for staging and scope."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import sys
from tempfile import TemporaryDirectory
import time
import wave

import numpy as np
import torch
import torch2fmodel
from torch2fmodel.frames import mcgill_frames

HERE = Path(__file__).resolve().parent
PROBES = HERE.parent / "wheel-probes"
sys.path[:0] = [str(HERE), str(PROBES), str(HERE.parent / "first-slice")]
import matched
import timing

WHEEL = "1d6c42bcde8a061b7a1b1e256d34a9f75c0db0b31b5e5367ce8e32d588b4e6bd"
BOUNDARY = {
    "torch2fmodel": "warm two_f_model, normalized tensors, chunk_frames=16, including planning",
    "PyEvalAudio": "warm Basic waveform including array copies",
    "Seabass": "warm waveform including array copies",
    "audioeval-rs": "warm release build including pipe transfer and conversion",
    "McGill": "cold Octave per pair including WAV reads, reducer replay and Python head",
}


def pinned_cpu():
    cpus = os.sched_getaffinity(0)
    if len(cpus) != 1:
        raise ValueError(f"Pin the process to one logical CPU, for example with taskset -c 2, not {len(cpus)}")
    cpu, = cpus
    return cpu


def allocation(path, cpu, model):
    if path is None:
        return None
    content = path.read_bytes()
    record = json.loads(content)
    if not isinstance(record, dict):
        raise ValueError(f"Expected the allocation record to be a JSON object, not {type(record).__name__}")
    identifier = record.get("allocation_id")
    if (record.get("tenancy") != "single-tenant-physical"
            or not isinstance(identifier, str) or not identifier.strip()
            or not model or record.get("cpu_model") != model
            or type(record.get("cpu")) is not int or record["cpu"] != cpu):
        raise ValueError("Expected an identified single-tenant physical allocation matching this CPU")
    if os.getenv("CI") or os.getenv("GITHUB_ACTIONS"):
        raise ValueError("No timings in CI")
    return {"allocation_id": identifier, "record_sha256": hashlib.sha256(content).hexdigest()}


def wav(path):
    with wave.open(str(path), "rb") as stream:
        channels, width, rate, count, compression, _ = stream.getparams()
        if (width, rate, compression) != (2, 48000, "NONE") or channels not in (1, 2) or not count:
            raise ValueError("Expected nonempty 48 kHz mono or stereo PCM16")
        return np.frombuffer(stream.readframes(count), "<i2").reshape(count, channels).T.copy()


def inputs(args):
    if args.wav:
        if len(args.wav) != args.batch:
            raise ValueError("Provide one --wav REF PRED per lane")
        return [(None, wav(r), wav(p)) for r, p in args.wav]
    fixtures = {name: (r, p) for name, r, p in matched.pairs()}
    names = ["gain", "identity", "distorted", "left-flip", "gain-flip", "repeat", "gain", "identity"]
    return [(name, *fixtures[name]) for name in names[:args.batch]]


def prepare(engine, engines, root, rows):
    refs, preds = (np.stack([pair[i] for pair in rows]) for i in (1, 2))
    if refs.shape != preds.shape:
        raise ValueError("Expected equal shapes")
    if engine == "torch2fmodel":
        r, p = (torch.from_numpy(matched.normalized(x)) for x in (refs, preds))
        return lambda: torch2fmodel.two_f_model(p, r, channel_dim=1, chunk_frames=16).tolist()

    import legacy

    if engine == "McGill":
        source, shims = legacy.trace.prepare_observer(root)
        files = []
        for index, pair in enumerate(zip(refs, preds, strict=True)):
            paths = []
            for role, pcm in zip(("ref", "pred"), pair, strict=True):
                path = root / f"{index}-{role}.wav"
                with wave.open(str(path), "wb") as out:
                    out.setparams((pcm.shape[0], 2, 48000, 0, "NONE", ""))
                    out.writeframes(pcm.T.tobytes())
                if not np.array_equal(wav(path), pcm):
                    raise ValueError("Different staged PCM")
                paths.append(path)
            files.append(paths)
        return lambda: [legacy.measure.evaluate(source, shims, *paths)[1]["clipped"] for paths in files]

    if engine == "audioeval-rs":
        score = legacy.rust_peer.prepare(engines, root, release=True)
    else:
        score = legacy.python_peers.prepare(engines, root)[engine]
    pairs = list(zip(matched.normalized(refs), matched.normalized(preds), strict=True))
    return lambda: [score(r, p) for r, p in pairs]


def check(engine, rows, scores):
    header, *lines = (PROBES / "observed.tsv").read_text().splitlines()
    column = header.split().index(engine)
    expected = {line.split()[0]: line.split()[column] for line in lines}
    for (name, _, _), score in zip(rows, scores, strict=True):
        if not 0 <= score <= 100 or (name and abs(score - float(expected[name])) > matched.TOL):
            raise ValueError(f"{engine} {name} unexpected clipped score {score}")
    return [score.hex() for score in scores]


def stable(bits, values):
    if [value.hex() for value in values] != bits:
        raise ValueError(f"Unstable clipped scores: {values} vs {bits}")


def stats(durations, batch, samples):
    median = statistics.median(durations)
    return dict(seconds=durations, median_seconds=median, min_seconds=min(durations),
                max_seconds=max(durations), pairs_per_second=batch / median,
                audio_seconds_per_second=batch * samples / 48000 / median)


def run(args, root):
    if ("site-packages" not in Path(torch2fmodel.__file__).resolve().parts
            or timing.wheel_digest(args.wheel) != WHEEL or torch.__version__ != "2.13.0+cpu"):
        raise ValueError("Expected installed 0.9.1 wheel sources and Torch 2.13.0+cpu")
    cpu = pinned_cpu()
    model = timing.cpu_model()
    evidence = allocation(args.allocation, cpu, model)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if os.getenv(key) != "1":
            raise ValueError(f"Set {key}=1 before starting Python")

    rows = inputs(args)
    channels, samples = rows[0][1].shape
    lanes = []
    for name, ref, pred in rows:
        bounds, frames = mcgill_frames(torch.from_numpy(ref))
        if name and (bounds != (1500, 65535) or frames.tolist() != list(range(1, 64))):
            raise ValueError("Unexpected Torch reference plan")
        lanes.append(dict(case=name, torch_plan_bounds=bounds, torch_plan_frames=len(frames),
                          pcm_sha256=[hashlib.sha256(x.T.tobytes()).hexdigest() for x in (ref, pred)]))

    operation = prepare(args.engine, args.engines.resolve(), root, rows)
    scores = operation()
    bits = check(args.engine, rows, scores)
    durations = []
    stable(bits, operation())  # Warmup, or another cold call for Octave.
    if args.dry_run:
        stable(bits, operation())
    else:
        for _ in range(10):
            start = time.perf_counter()
            values = operation()
            durations.append(time.perf_counter() - start)
            stable(bits, values)
    if os.sched_getaffinity(0) != {cpu}:
        raise ValueError("CPU affinity changed")
    result = dict(engine=args.engine, boundary=BOUNDARY[args.engine], batch=args.batch,
                  calls=1 if args.engine == "torch2fmodel" else args.batch,
                  mode="native batch" if args.engine == "torch2fmodel" else "single-pair loop",
                  samples=samples, channels=channels, hz=48000, lanes=lanes,
                  clipped=scores, clipped_hex=bits, stable=True, dry_run=args.dry_run,
                  cpu=cpu, cpu_model=model, allocation=evidence, tenancy_verified=False,
                  wheel_sha256=WHEEL, torch=torch.__version__)
    memory = dict(process_peak_rss_bytes=timing.peak_rss_bytes())
    if args.engine == "McGill":
        memory["max_child_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    if args.engine == "audioeval-rs":
        pid, = Path("/proc/thread-self/children").read_text().split()
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
        memory["worker_peak_rss_bytes"] = next(int(s.split()[1]) * 1024 for s in status if s.startswith("VmHWM:"))
    if durations:
        result.update(stats(durations, args.batch, samples), **memory)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=BOUNDARY, required=True)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 8), required=True)
    parser.add_argument("--wav", nargs=2, action="append", metavar=("REF", "PRED"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--allocation", type=Path)
    with TemporaryDirectory() as tmp:
        run(parser.parse_args(), Path(tmp))

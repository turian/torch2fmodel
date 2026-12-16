"""Live instrumentation for the isolated wheel preflight, using synthetic PCM only."""
from array import array
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch
from torch2fmodel import batch, waveform


class Synthetic:
    @staticmethod
    def checked(path, digest, size):
        data = path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("fixture PCM")
        return data


def fixtures(stage):
    def store(signal):
        data = array("f", (signal.double() / 32768).flatten().tolist()).tobytes()
        digest = hashlib.sha256(data).hexdigest()
        (stage / f"{digest}.f32le").write_bytes(data)
        return digest

    i = torch.arange(28 * 1024 + 37)
    ref = torch.stack([6000 * ((i // k) % 2 * 2 - 1) for k in (37, 53)])
    delayed = ref.clone()
    delayed[:, :1504] = 0
    delayed[:, -2048:] = 0
    return [dict(id=key, samples_per_channel=len(i), reference_sha256=store(x),
                 estimate_sha256=store(y))
            for key, (x, y) in zip(("DE_0", "LP_1", "DE_2"),
                                   ((ref, ref), (ref, ref // 3), (delayed, -ref)), strict=True)]


def two_pass(observer, args):
    """Read the precursors separately, then score with the hooks removed."""
    refs, tests = observer.inputs(*args)
    trace = {}
    with observer.instrument(*args, trace):
        batch._batch_precursors(refs, tests)
        for ref, test in zip(refs, tests, strict=True):
            waveform._precursors(ref, test)
    return observer.scores(*args) | trace


def measure(observer, args, separate):
    calls = []

    def count(name, original):
        def counted(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)
        return counted

    with patch.object(batch, "_batch_precursors", count("batch", batch._batch_precursors)), \
            patch.object(waveform, "_precursors", count("scalar", waveform._precursors)):
        start = perf_counter()
        result = two_pass(observer, args) if separate else observer.observe_group(*args)
        elapsed = perf_counter() - start
    return dict(observation=result, calls=calls, seconds=elapsed)


def interrupted(observer, args, request):
    """Run a supplied public call sequence and expose hook state after unwinding."""
    tool = args[0]
    refs, tests = observer.inputs(*args)
    refs, tests = refs[request["references"]], tests[request["estimates"]]
    trace = {}

    class StopProbe(Exception):
        pass

    try:
        with observer.instrument(*args, trace):
            for lane in request["calls"]:
                if lane is None:
                    tool.twof.features_batch(refs, tests)
                else:
                    tool.twof.features(refs[lane], tests[lane])
            raise StopProbe
    except StopProbe:
        return trace


@torch.inference_mode()
def synthetic(tool, observer):
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        group = fixtures(stage)
        observer.emit(dict(pairs=group, threads=torch.get_num_threads()))
        for line in sys.stdin:
            request = json.loads(line)
            if "calls" in request:
                observer.emit(interrupted(observer, (tool, Synthetic, stage, group), request))
            else:
                part = [group[i] for i in request["indices"]]
                observer.emit(measure(observer, (tool, Synthetic, stage, part), request["separate"]))

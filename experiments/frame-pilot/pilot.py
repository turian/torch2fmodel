"""Replay or shrink a sparse PCM case against actual McGill storage decisions."""
import argparse
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from corpus import SEED, cases

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "upstream-paper"))
from matrix import install_mcgill_observer, observe_mcgill, save_wav
from torch2fmodel.frames import mcgill_frames
import torch2fmodel.frames as frames_module


def emit(kind, **fields):
    print("FRAME_PILOT " + json.dumps({"kind": kind, **fields}, allow_nan=False), flush=True)


def samples(case):
    pcm = torch.zeros((2, case["length"]), dtype=torch.int16)
    for i, channel, value in case["events"]:
        if not (0 <= i < pcm.shape[1] and channel in (0, 1)):
            raise ValueError(f"Invalid event in {case}")
        pcm[channel, i] = value
    return pcm


def read_native(select, pcm):
    result = select(pcm)
    return {"bounds": list(result.bounds), "frames": result.frames.tolist()}


def changed(expected, actual):
    return (expected["bounds"][0] != actual["bounds"][0],
            expected["bounds"][1] != actual["bounds"][1],
            expected["frames"] != actual["frames"])


def mutants():
    edits = {"inclusive": (".sum(dim=-1) > 200", ".sum(dim=-1) >= 200"),
             "left-only": ("reference[:, start:start + width]", "reference[:1, start:start + width]"),
             "high-plus-one": ("return start + int(last) + window - 1", "return start + int(last) + window")}
    source = inspect.getsource(frames_module)
    for name, (original, replacement) in edits.items():
        if source.count(original) != 1:
            raise ValueError(f"Cannot apply {name} uniquely")
        namespace = {"__name__": frames_module.__name__}
        exec(compile(source.replace(original, replacement), f"<{name}>", "exec"), namespace)
        yield name, namespace["mcgill_frames"]


def reductions(case):
    events = case["events"]
    for i in range(len(events)):
        yield {**case, "events": events[:i] + events[i + 1:]}
    if events:
        start = min(event[0] for event in events)
        if start:
            yield {**case, "length": case["length"] - start,
                   "events": [[i - start, channel, value] for i, channel, value in events]}
    last = max((event[0] for event in events), default=0) + 1
    if last < case["length"]:
        yield {**case, "length": last}


def run(selected, *, full_corpus):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        source, shims = install_mcgill_observer(root)
        folder = root / "inputs"
        folder.mkdir()

        def observe(case):
            pcm = samples(case)
            reference = pcm.T.tolist()
            digest = save_wav(folder / "reference.wav", reference)
            save_wav(folder / "test.wav", reference)
            start = monotonic()
            row = observe_mcgill(source, shims, folder)
            return pcm, {k: row[k] for k in ("bounds", "frames")}, digest, monotonic() - start

        def shrink(case, select, fields):
            calls = 0
            while calls < 24:
                for trial in reductions(case):
                    pcm, expected, _, _ = observe(trial)
                    calls += 1
                    if changed(expected, read_native(select, pcm)) == fields:
                        case = trial
                        break
                    if calls >= 24:
                        break
                else:
                    break
            pcm, expected, digest, _ = observe(case)
            actual = read_native(select, pcm)
            if changed(expected, actual) != fields:
                raise ValueError("Octave replay did not reproduce the same discrepancy")
            return dict(case=case, reference_wav_sha256=digest, expected=expected,
                        observed=actual, native_control=read_native(mcgill_frames, pcm),
                        shrinking_calls=calls, replay_calls=1)

        observed_rows = []
        timings = []
        retained_frames = 0
        faults = dict(mutants())
        witnesses = {}
        for case in selected:
            pcm, expected, digest, elapsed = observe(case)
            timings.append(elapsed)
            retained_frames += len(expected["frames"])
            actual = read_native(mcgill_frames, pcm)
            emit("case", case=case, reference_wav_sha256=digest, expected=expected,
                 observed=actual, octave_seconds=elapsed)
            fields = changed(expected, actual)
            if any(fields):
                emit("unexplained", **shrink(case, mcgill_frames, fields))
                raise ValueError(f"Torch/McGill mismatch: {case['name']}")
            observed_rows.append(dict(case=case, reference_wav_sha256=digest, expected=expected))
            for name, fn in faults.items():
                fields = changed(expected, read_native(fn, pcm))
                if any(fields) and name not in witnesses:
                    witnesses[name] = case, fields
        emit("timing", seed=SEED, cases=len(timings), octave_seconds=sum(timings),
             cases_per_minute=60 * len(timings) / sum(timings))
        if not full_corpus:
            return
        frozen = [json.loads(line) for line in (HERE / "reference.jsonl").read_text().splitlines()]
        if len(frozen) != 32 or observed_rows != frozen:
            raise ValueError("The frozen PCM cases or native McGill observations have changed")
        if not retained_frames:
            raise ValueError("No actual stored frame reached the observer")
        if set(witnesses) != set(faults):
            raise ValueError(f"Surviving controls: {set(faults) - set(witnesses)}")
        for name, (case, fields) in witnesses.items():
            report = shrink(case, faults[name], fields)
            if report["native_control"] != report["expected"]:
                raise ValueError(f"Unmodified selector fails on reduced {name} input: {report}")
            emit("mutation", name=name, initial_case=case["name"], **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="JSON containing one sparse case")
    args = parser.parse_args()
    run([json.loads(args.replay.read_text())] if args.replay else list(cases()),
        full_corpus=args.replay is None)

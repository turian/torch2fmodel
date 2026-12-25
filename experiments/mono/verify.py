"""Check genuine mono against the pinned McGill driver and the installed wheel."""
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import struct
import sys
import sysconfig
import tempfile
from unittest.mock import patch
import wave

import torch
import torch2fmodel as model
from torch2fmodel import batch, waveform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fixtures import CASES, generate
from oracle import ARCHIVES, capture, prepare

FIELDS = ("AvgModDiff1B", "ADBB", "raw", "clipped")
LIMITS = (1e-8, 1e-9, 4e-8, 4e-8)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def native_values(words):
    adb, mod = (struct.unpack(">d", bytes.fromhex(w))[0] for w in words)
    raw = 56.1345 / (1 + (-0.0282 * mod - 0.8628) ** 2) - 27.1451 * adb + 86.3515
    return [mod, adb, raw, min(100., max(0., raw))]


def compare_movs(label, actual, target):
    for field, a, e, tol in zip(FIELDS, actual, target, LIMITS, strict=True):
        require(math.isclose(a, e, rel_tol=0., abs_tol=tol), f"{label} {field}: {a} vs {e}, budget {tol}")
    branch = lambda x: (x <= 0, x >= 100)
    require(branch(actual[2]) == branch(target[2]), f"{label} clipping branch")


def inputs(paths, manifest):
    signals = []
    for path in paths:
        record = manifest[path.stem]
        with wave.open(str(path)) as wav:
            dims = (wav.getnchannels(), wav.getnframes())
            require(dims == (record["channels"], record["samples"]), f"{path.name} WAV dimensions")
            require((wav.getframerate(), wav.getsampwidth()) == (48000, 2), f"{path.name} WAV format")
            pcm = wav.readframes(wav.getnframes())
        require(hashlib.sha256(pcm).hexdigest() == record["interleaved_s16le_sha256"], path.name)
        signals.append(torch.frombuffer(bytearray(pcm), dtype=torch.int16).view(-1, dims[0]).T)
    return signals


def stages(label, streams, native, frames):
    # Compare in chronological order. Mt and Wt have one row per physical channel.
    specs = (("mt", 1e-9, 1e-9), ("wt", 1e-10, 1e-10), ("pc", 1e-10, 0.), ("qc", 1e-9, 1e-9))
    errors = {}
    failures = []
    for idx, ((key, absolute, relative), actual) in enumerate(zip(specs, streams, strict=True)):
        expected = torch.atleast_2d(torch.tensor(native[key], dtype=torch.float64))
        require(expected.shape == actual.shape, f"{label}, {key} expected {expected.shape}, got {actual.shape}")
        err = (actual - expected).abs()
        limit = absolute + relative * expected.abs()
        bad = ~torch.isfinite(err) | (err > limit)
        if key == "pc":
            bad |= (actual > .5) != (expected > .5)
        indices = bad.T.nonzero()
        if len(indices):
            i, ch = indices[0].tolist()
            failures.append((frames[i], idx, f"{label}, frame {frames[i]}, channel {ch}, {key}: "
                             f"{actual[ch,i].item()} vs {expected[ch,i].item()}, budget {limit[ch,i].item()}"))
        errors[key] = err.max().item()
    if failures:
        raise ValueError(min(failures)[2])
    return errors


def checked_path(label, signal, native):
    ref, test = signal
    batched = label == "batch"
    module, name = (batch, "_batch_precursors") if batched else (waveform, "_precursors")
    public_features, public_score = (batch.features_batch, batch.score_batch) if batched else (waveform.features, waveform.score)
    args = (ref[None], test[None]) if batched else (ref, test)
    called = []
    original = getattr(module, name)

    def observe(*args, **kwargs):
        called.append(original(*args, **kwargs))
        return called[-1]

    with patch.object(module, name, side_effect=observe):
        features = public_features(*args)
    rows, = called
    plan = rows.plans[0] if batched else rows.plan
    require(list(plan.bounds) == native["bounds"] and plan.warmup_frames == native["warmup"],
            f"{label} bounds/warmup: {plan} vs {native['bounds']}, {native['warmup']}")
    frames = native["stored"]
    require(list(plan.retained) == frames, f"{label} retained IDs {list(plan.retained)} vs {frames}")
    eligible = []
    for i, (r, t, expected) in enumerate(zip(plan.reads(ref), plan.reads(test), native["reads"], strict=True)):
        actual = [r.sample_start, t.sample_start, r.retained_relative, r.samples.size(0), t.samples.size(0),
                  r.samples.size(1), t.samples.size(1), r.physical_samples, t.physical_samples]
        require(actual == expected, f"{label} read {i}: {actual} vs {expected}")
        require(r.absolute_frame == t.absolute_frame == i, f"{label} absolute frame {i}")
        want = expected[2] >= max(0, 24 - native["warmup"])
        require(r.modulation_eligible == t.modulation_eligible == want, f"{label} eligibility at {i}")
        if want:
            eligible.append(i)
    if batched:
        retained = rows.retained_mask[0]
        require(retained.nonzero().flatten().tolist() == frames, "batch retained mask")
        require(rows.eligible_mask[0].nonzero().flatten().tolist() == eligible, "batch eligibility mask")
        streams = [x[0][..., retained] for x in (rows.modulation, rows.weights, rows.probability, rows.steps)]
    else:
        streams = [rows.modulation, rows.weights, rows.probability, rows.steps]
    errors = stages(label, list(map(torch.atleast_2d, streams)), native, frames)
    score = public_score(*args)
    values = [v.item() for v in (*features, *score)]
    compare_movs(label, values, native_values(native["words"]))
    return values, errors


def check_case(case, names, directory, manifest, oracle):
    paths = [directory / (name + ".wav") for name in names]
    native = capture(oracle, *paths)
    require(native["words"] == native["pristine_words"], f"{case}: observer changed native MOV words")
    for i, name in enumerate(names):
        channels, n = manifest[name]["channels"], manifest[name]["samples"]
        require(native["decoder"][i] == [n, channels, n, channels], f"{case} native WAV/driver dimensions")
        require(native["pcm"][i] == manifest[name]["interleaved_s16le_sha256"], f"{case} native PCM digest")
    digest, folder = ARCHIVES["mcgill"]
    observed = {"decoder": [dict(zip(("samples", "channels", "driver_nframe", "driver_nchan"), row, strict=True))
                            for row in native["decoder"]],
                "driver_buffer_channels": [sorted({read[3] for read in native["reads"]}),
                                           sorted({read[4] for read in native["reads"]})],
                "source": {"archive": folder + ".tar.gz", "sha256": digest},
                "versions": {"octave": native["octave"], "python": platform.python_version(),
                             "torch": torch.__version__, "torch2fmodel": version("torch2fmodel")}}
    values = native_values(native["words"])
    signal = inputs(paths, manifest)
    scalar, serr = checked_path("scalar", signal, native)
    batch_values, berr = checked_path("batch", signal, native)
    result = {"native": values, "scalar": scalar, "batch": batch_values,
              "native_feature_words_adb_mod": native["words"], "bounds": native["bounds"],
              "channels": channels, "frame_reads": len(native["reads"]), "retained": len(native["stored"]),
              "first_retained": native["stored"][0], "first_eligible": max(native["stored"][0],24),
              "final_physical": native["reads"][-1][-2:], "detected": sum(p > .5 for p in native["pc"]),
              "scalar_stage_max_abs": serr, "batch_stage_max_abs": berr, **observed}
    if case == "identity":
        require(result["first_eligible"] <= native["stored"][-1] and values[-1] == 100, "Inactive identity")
    if case == "broadband":
        require(values[0] > 0 and values[1] != 0 and 0 < values[2] < 100, "Broadband exposure missing")
    if case in ("preroll", "delayed-identity"):
        require((result["first_retained"], result["first_eligible"]) == (8, 24), "Delayed fixture timing")
    if case == "preroll":
        require(torch.equal(signal[0][:,8192:], signal[1][:,8192:]), "Late waveform equality")
        change = native_values(capture(oracle, *paths, mode="reset")["words"])
        result["reset"] = change
    if case == "padded-eof":
        require(native["stored"][-1] == 63 and result["final_physical"] == [1524,1524], "Padded EOF exposure")
        change = native_values(capture(oracle, *paths, mode="omit-last")["omitted_words"])
        result["omit_last"] = change
    if case in ("preroll", "padded-eof"):
        require(any(abs(a-b) > t for a,b,t in zip(values, change, LIMITS, strict=True)), "Unexposed control")
        require(capture(oracle, *paths) == native, "Restoration changed original observations")
    return result


def main():
    require(Path(model.__file__).resolve().is_relative_to(Path(sysconfig.get_path("purelib")).resolve()),
            f"Expected an installed wheel, imported {model.__file__}")
    require(sys.byteorder == "little", "Fixture decoder requires little-endian PCM")
    torch.set_num_threads(1)
    manifest = json.loads((HERE / "inputs.json").read_text())
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        directory = Path(tmp)
        require(generate(directory) == manifest, "Generated WAV/PCM differs from frozen input manifest")
        oracle = prepare(directory)
        results = {}
        for case, names in CASES.items():
            try:
                results[case] = check_case(case, names, directory, manifest, oracle)
            except Exception as exc:
                raise RuntimeError(f"{case} after {len(results)} completed pairs: {exc}") from exc
            print("MONO_CASE", case, json.dumps(results[case], allow_nan=False), flush=True)
        for engine in ("native", "scalar", "batch"):
            compare_movs(engine + " duplicated broadband", results["duplicated-stereo"][engine],
                         results["broadband"][engine])
        compare_movs("reset test-only event", results["preroll"]["reset"], results["delayed-identity"]["native"])
        print("MONO_PASS", len(results), "pairs; restored preroll and final-frame controls")


if __name__ == "__main__":
    main()

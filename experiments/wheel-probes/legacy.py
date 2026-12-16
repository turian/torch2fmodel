"""Optional peers for matched.py, using the pinned McGill and six-pair adapters."""

import math
from pathlib import Path
import sys
from unittest.mock import patch
import wave

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "six-pairs"), str(HERE.parent / "band-edge-impact")]
import alternatives as alt
from compare import pcm as read_pcm
# measure imports the McGill observer by the same name as the stdlib module.
sys.modules.pop("trace", None)
import measure
import trace
import python_peers
import rust_peer
from matched import TOL, check, normalized


FILES = {
    "sori": alt.sori,
    "afsp": alt.afsp,
    "eaqual": alt.eaqual,
    "gstpeaq": alt.gst,
    "peaqb-fast": alt.peaqb,
    "peaqb-beta": lambda folder: alt.peaqb(folder, "peaqb-beta"),
    "audioread": alt.modern_mcgill,
}


def inputs(root, rows):
    """Write the same signed PCM samples in interleaved WAV order."""
    files = []
    for name, ref, pred in rows:
        paths = []
        for role, pcm in (("ref", ref), ("pred", pred)):
            path = root / f"{name}-{role}.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((2, 2, 48000, 0, "NONE", ""))
                stream.writeframes(pcm.T.tobytes())
            if read_pcm(path) != pcm.T.tobytes():
                raise ValueError(f"Different WAV payload for {path}")
            paths.append(path)
        files.append((name, *paths))
    return files


def mcgill(folder, files, raw):
    source, shims = trace.prepare_observer(folder)
    results, observations = [], []
    for name, ref, pred in files:
        bits, values = measure.evaluate(source, shims, ref, pred)
        results.append((name, values["clipped"]))
        if name in ("gain", "gain-flip"):
            obs = trace.run(source, shims, ref, pred, "anchor")
            if obs["feature_bits"] != bits or abs(values["raw"] - raw) > TOL:
                raise ValueError(f"McGill {name} differed from original bits or Torch raw score")
            print("MCGILL", name, bits, values, obs["bounds"], obs["stored_frames"])
            observations.append(obs)
    first, second = observations
    for key in ("bounds", "stored_frames", "feature_bits", "modulation", "weights",
                "pc", "qc", "filter_history_sha256"):
        if first[key] != second[key]:
            raise ValueError(f"McGill changed {key} on left inversion")
    check("McGill", results)


def file_scores(adapter, folder, files):
    results = []

    def capture(engine, name, value, **features):
        if not math.isfinite(value):
            print("NONFINITE", engine, name, value, features)
            value = str(value)
        results.append((name, value))

    # Supply generated files and collect the actual adapter outputs in call order.
    with patch.object(alt, "cases", lambda: iter(files)), patch.object(alt, "score", capture):
        adapter(folder)
    return results


def waveform_scores(score, rows):
    for name, ref, pred in rows:
        try:
            value = float(score(normalized(ref), normalized(pred)))
        except (ValueError, IndexError, RuntimeError) as exc:
            print("EXCEPTION", name, repr(exc))
            if isinstance(exc, RuntimeError):
                if str(exc) != "error TooFewSamples":
                    raise
                yield name, "TooFewSamples"
            else:
                yield name, type(exc).__name__
        else:
            yield name, value if math.isfinite(value) else str(value)


def run(engines, root, rows, raw):
    files = inputs(root, rows)
    mcgill(root, files, raw)
    peers = python_peers.prepare(engines, root)
    peers["audioeval-rs"] = rust_peer.prepare(engines, root)
    for name, score in peers.items():
        check(name, list(waveform_scores(score, rows)))
    for name, adapter in FILES.items():
        print("RUN", name)
        folder = root / name
        folder.mkdir()
        check(name, file_scores(adapter, folder, files))
    if len(peers) + len(FILES) != 10:
        raise ValueError("Incomplete comparison")

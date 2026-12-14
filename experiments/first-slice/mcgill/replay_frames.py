"""Compare native frame selection to recorded McGill sample and frame decisions."""
import hashlib
import io
import json
import os
from pathlib import Path
import wave
import zipfile

import torch

from twof import mcgill_frames


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]


def check(reference, bounds, frames, name):
    observed = mcgill_frames(reference)
    if observed.bounds != tuple(bounds) or observed.frames.tolist() != frames:
        raise AssertionError(f"{name}: expected {bounds}/{frames}, got {observed}")


def frozen_probes():
    folder = EXPERIMENTS / "upstream-paper"
    inputs = json.loads((folder / "predictions.json").read_text())
    receipt = json.loads((folder / "blacksmith-49241462134.json").read_text())
    originals = {}
    for case in inputs["cases"]:
        name = case["id"]
        if "reference_like" in case:
            reference = originals[case["reference_like"]]
        else:
            reference = torch.zeros((2, inputs["samples_per_channel"]), dtype=torch.int16)
            for start, stop, left, right in case["reference"]:
                reference[0, start:stop] = left
                reference[1, start:stop] = right
        originals[name] = reference
        expected = receipt["observed"]["McGill"][name]
        check(reference, expected["bounds"], expected["frames"], name)
    # The reference-only selector also accepts single-channel PCM and short clips.
    check(torch.tensor([[-32768, 0, 0]], dtype=torch.int16), [0, 2], [], "short mono")
    return len(originals)


def anchor_replay():
    traces = json.loads((Path(os.environ["DEVBOX_OUT_DIR"]) / "mcgill-frame-trace.json").read_text())
    manifest = json.loads((EXPERIMENTS / "six-pairs/inputs.json").read_text())
    expected = [(case["reference"], case["test"]) for case in manifest["cases"]]
    if [(row["reference"], row["test"]) for row in traces["anchors"]] != expected:
        raise ValueError("Incomplete or reordered six-pair trace")
    corpus = Path(os.environ["DEVBOX_DATA_DIR"]) / "SASSEC.zip"
    with zipfile.ZipFile(corpus) as archive:
        for row in traces["anchors"]:
            name = row["reference"]
            content = archive.read("SASSEC/Signals/" + name)
            if hashlib.sha256(content).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Reference hash mismatch: {name}")
            with wave.open(io.BytesIO(content)) as wav:
                if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (48000, 2, 2):
                    raise ValueError(f"Expected stereo 48 kHz PCM16: {name}")
                pcm = torch.frombuffer(bytearray(wav.readframes(wav.getnframes())), dtype=torch.int16)
            check(pcm.reshape(-1, 2).T, row["bounds"], row["stored_frames"], name)
            print(json.dumps({"reference": name, "test": row["test"], "bounds": row["bounds"],
                              "matching_stored_frames": len(row["stored_frames"])}))


if __name__ == "__main__":
    anchor_replay()

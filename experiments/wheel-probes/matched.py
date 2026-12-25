"""Replay the 14 shared stereo PCM16 pairs on the installed wheel and optional peers."""

import argparse
import hashlib
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import torch2fmodel as model
from torch2fmodel import batch, waveform

HERE = Path(__file__).resolve().parent
TOL = 4e-8


def _fixtures():
    def square(i, half):
        return 2 * ((i // half) % 2) - 1

    i = np.arange(65536)
    ref = np.stack([6000 * square(i, 37), 4500 * square(i, 53) + 300 * square(i, 37)])
    pred = ref.copy()
    pred[0, :1024] = 22000 * square(i[:1024], 7)
    ref[:, :1504] = 0
    pred[:, 1024:1504] = 0
    yield "distorted", ref, pred
    yield "identity", ref, ref
    sign = np.array([[-1], [1]])
    yield "left-flip", ref, pred * sign
    gain = pred * 0.8
    yield "gain", ref, gain
    yield "gain-flip", ref, gain * sign

    # Only the nearest-even PCM16 version of the float32 boundary fits every path.
    short = np.zeros(8193)
    short[:1025] = 12000 * square(i[:1025], 17)
    short[2200] = 201
    test = (short * float.fromhex("0x1.f5ac24e108cd2p-1")).astype(np.float32)
    test[2048:3072] = 4000 * square(i[:1024], 3)
    yield "rounded-2", short, np.rint(test)

    i = np.arange(131072)
    base = 200 * square(i, 24)
    for index, frames in enumerate((128, 32, 0, 0)):
        target = (base + 8 * square(i, 13)) * (i < frames * 1024)
        yield f"mixed-{index}", target, base + (16 + index) * square(i, 13)

    rng = torch.Generator().manual_seed(249)
    shape = (26 * 1024 + 317,)
    values = torch.randint(500, 6001, shape, generator=rng)
    quiet = (values * (2 * torch.randint(2, shape, generator=rng) - 1)).numpy() // 8
    yield "quiet-zero", quiet, quiet * 0
    yield "quiet-active-rounded", quiet, np.rint(quiet * 0.5)
    constant = np.full(8193, 201)
    yield "running-mean-input", constant, constant
    yield "repeat", ref, pred


def pairs():
    """Return ordered (name, reference, prediction) triples, PCM16 [2, samples] at 48 kHz."""
    rows, hashes = [], []
    for key, ref, pred in _fixtures():
        channels = []
        for role, signal in (("ref", ref), ("pred", pred)):
            if signal.ndim == 1:
                signal = np.stack([signal, signal])
            pcm = signal.astype("<i2")
            if not np.array_equal(signal, pcm):
                raise ValueError(f"Lossy PCM conversion for {key} {role}")
            digest = hashlib.sha256(pcm.T.tobytes()).hexdigest()
            hashes.append(f"{key} {role} {digest}")
            channels.append(pcm)
        rows.append((key, *channels))
    if len(rows) != 14 or hashes != (HERE / "stereo.sha256").read_text().splitlines():
        raise ValueError("Stereo inputs differ from the 28 frozen PCM payloads or their order")
    return rows


def normalized(pcm):
    return pcm.astype(np.float32) / np.float32(32768)


def wheel(ref, pred):
    return model.two_f_model(torch.from_numpy(pred), torch.from_numpy(ref), channel_dim=0).item()


def observe(ref, pred):
    powers = []
    original = waveform.mcgill_frame_power

    def tap(frame):
        power = original(frame)
        powers.append(power)
        return power

    with patch.object(waveform, "mcgill_frame_power", tap):
        p = waveform._precursors(ref, pred)
    b = batch._batch_precursors(ref[None], pred[None], chunk_frames=16)
    if b.plans != (p.plan,):
        raise ValueError(f"Scalar and batch read plans differ: {p.plan} and {b.plans}")
    scalar = torch.stack((*waveform.features(ref, pred), *waveform.score(ref, pred)))
    tiled = torch.stack((*batch.features_batch(ref[None], pred[None]),
                         *batch.score_batch(ref[None], pred[None]))).flatten()
    torch.testing.assert_close(scalar, tiled, atol=TOL, rtol=0)
    print("TORCH features/raw/clipped", scalar.tolist(), tiled.tolist(),
          p.plan.bounds, p.plan.retained, int(b.eligible_mask.sum()))
    if not 0 < scalar[-2] < 100:
        raise ValueError("Polarity control requires an interior raw score")
    return p.plan, (torch.stack(powers), *p[1:], *b[1:], scalar, tiled)


def polarity(rows):
    data = {name: (torch.from_numpy(r), torch.from_numpy(y)) for name, r, y in rows}
    ref, pred = data["gain"]
    other, flip = data["gain-flip"]
    if not (torch.equal(ref, other) and torch.equal(pred[1], flip[1])
            and torch.equal(pred[0].long(), -flip[0].long())):
        raise ValueError("Expected only the left prediction channel to change sign")
    products = [int(x[0].long() @ x[1].long()) for x in (pred, flip)]
    if products != [74522112000, -74522112000]:
        raise ValueError(f"Unexpected cross products {products}")
    (plan, left), (flipped_plan, right) = observe(ref, pred), observe(ref, flip)
    if plan != flipped_plan:
        raise ValueError(f"The left inversion changed the read plan: {plan} and {flipped_plan}")
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    print("POLARITY", products, "equal Torch powers, precursors, masks, features and scores")
    return left[-2][-2].item()


def check(engine, results):
    header, *lines = (HERE / "observed.tsv").read_text().splitlines()
    column = header.split().index(engine)
    if [name for name, _ in results] != [line.split()[0] for line in lines]:
        raise ValueError(f"{engine} returned missing, extra or out-of-order cases")
    for (name, value), line in zip(results, lines, strict=True):
        expected = line.split()[column]
        print("RESULT", engine, name, value)
        if isinstance(value, str):
            match = value == expected
        else:
            try:
                match = math.isfinite(value) and abs(value - float(expected)) <= TOL
            except ValueError:  # The expectation is an exception label, not a score.
                match = False
        if not match:
            raise ValueError(f"{engine} {name} gave {value}, expected {expected}")
    scores = dict(results)
    first, gain = scores["distorted"], scores["gain"]
    if not (scores["identity"] == 100 and abs(first - scores["repeat"]) <= TOL
            and abs(first - scores["left-flip"]) <= TOL and abs(first - gain) > TOL
            and 0 < gain < 100 and abs(gain - scores["gain-flip"]) <= TOL):
        raise ValueError(f"{engine} failed identity, repeat, polarity or gain control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path, help="also run all 11 staged native adapters")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = pairs()
    print("MATCHED 28 PCM payloads", torch.__version__, model.__file__)
    check("torch2fmodel", [(k, wheel(normalized(r), normalized(y))) for k, r, y in rows])
    raw = polarity(rows)
    if args.engines:
        sys.path.insert(0, str(HERE))
        import legacy

        with TemporaryDirectory() as scratch:
            legacy.run(args.engines.resolve(), Path(scratch), rows, raw)
    else:
        print("N/A 11 optional paths not requested")


if __name__ == "__main__":
    main()

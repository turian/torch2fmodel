"""Small CPU public-waveform checks independent of the six-pair scorer replay."""
import csv
from pathlib import Path

import torch

from torch2fmodel.score import score_from_features
from torch2fmodel.waveform import features, score
from torch2fmodel._basic_bands import BANDS_HZ
from torch2fmodel.temporal import mcgill_retention


def main():
    fixture = Path(__file__).resolve().parent.parent / "temporal/mcgill-v1r0.tsv"
    with fixture.open() as src:
        original = {int(band): float(a) for start, stream, band, a, *_ in
                    csv.reader(src, delimiter="\t") if start == "0" and stream == "0"}
    if sorted(original) != list(range(109)):
        raise ValueError("Original McGill coefficient fixture is incomplete")
    centers = torch.tensor(BANDS_HZ, dtype=torch.float64)[:, 1]
    actual = mcgill_retention(centers, 0.030)
    expected = actual.new_tensor([original[i] for i in range(109)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-15)

    for shape in ((1, 0), (2, 2048)):
        ref = torch.zeros(shape, dtype=torch.int16)
        test = torch.full(shape, 0.25, dtype=torch.float64, requires_grad=True)
        observed = features(ref, test)
        zero = test.new_zeros(())
        for field in observed:
            torch.testing.assert_close(field, zero, rtol=0, atol=0)
        result = score(ref, test)
        torch.testing.assert_close(result, score_from_features(zero, zero), rtol=0, atol=0)
        grad, = torch.autograd.grad(result.raw, test)
        torch.testing.assert_close(grad, torch.zeros_like(test), rtol=0, atol=0)

    ref = torch.zeros((1, 2048), dtype=torch.int16)
    for value in (float("inf"), float("nan"), 32767.25, -32768.25):
        invalid = ref.to(torch.float64)
        invalid[0, -1] = value
        try:
            score(ref, invalid)
        except ValueError:
            continue
        raise AssertionError(f"Invalid PCM-count value passed on an unread sample: {value}")
    for test, rate in ((ref[:, :-1], 48000), (ref.expand(2, -1), 48000), (ref, 44100)):
        try:
            score(ref, test, sample_rate=rate)
        except ValueError:
            continue
        raise AssertionError("Invalid alignment, channels, or sample rate passed")
    print("Public waveform empty reductions and gradient, input rejection, and 109 temporal coefficients passed")


if __name__ == "__main__":
    main()

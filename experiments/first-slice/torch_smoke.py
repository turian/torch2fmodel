"""Exercise the native score head and a separate unwindowed RFFT control."""

import json
import math

import torch

from twof import score_from_features


def calibration():
    # Independent 50-digit decimal evaluations, rounded to nine decimal places.
    modulation = torch.tensor([10, 0, 100, 20, 0], dtype=torch.float64)
    adb = torch.tensor([1, 0, 4, 2, -0.5], dtype=torch.float64)
    expected_raw = torch.tensor(
        [83.501085689, 118.530892825, -18.374306926, 50.552396972, 132.103442825],
        dtype=torch.float64,
    )
    result = score_from_features(modulation, adb)
    torch.testing.assert_close(result.raw, expected_raw, rtol=0, atol=5.1e-10)
    torch.testing.assert_close(result.clipped, result.raw.clamp(0, 100), rtol=0, atol=0)
    return {"raw": result.raw.tolist(), "clipped": result.clipped.tolist()}


def directional_gradient(score):
    point = torch.tensor([10.0, 1.0], dtype=torch.float64, requires_grad=True)
    direction = torch.tensor([0.6, -0.8], dtype=torch.float64)
    step = 1e-4
    center = score(*point)
    minus = score(*(point - step * direction))
    plus = score(*(point + step * direction))
    if not all(0.0 < result.raw.item() < 100.0 for result in (minus, center, plus)):
        raise AssertionError("finite-difference probe crossed a clipping boundary")
    (gradient,) = torch.autograd.grad(center.clipped, point)
    backward = torch.dot(gradient, direction).item()
    finite_difference = (plus.clipped.item() - minus.clipped.item()) / (2 * step)
    if not all(map(math.isfinite, (backward, finite_difference))):
        raise AssertionError("non-finite directional derivative")
    return {
        "backward": backward,
        "finite_difference": finite_difference,
        "agrees": math.isclose(backward, finite_difference, rel_tol=1e-8, abs_tol=1e-8),
    }


def unwindowed_rfft():
    # A constant, an alternating signal, and an impulse delayed by a quarter frame.
    size = 2048
    frame = torch.ones(size, dtype=torch.float64)
    frame[::2] += 0.5
    frame[1::2] -= 0.5
    frame[size // 4] += 1.0
    spectrum = torch.fft.rfft(frame, norm="backward")
    phase = torch.tensor([1, -1j, -1, 1j], dtype=torch.complex128)
    expected = phase[torch.arange(size // 2 + 1) % 4]
    expected[0] += size
    expected[-1] += size / 2
    torch.testing.assert_close(spectrum, expected, rtol=0, atol=1e-11)
    return {"bins": spectrum.numel(), "max_abs_error": (spectrum - expected).abs().max().item()}


def main():
    values = calibration()
    native = directional_gradient(score_from_features)
    detached = directional_gradient(lambda mod, adb: score_from_features(mod, adb.detach()))
    if not native["agrees"] or detached["agrees"]:
        raise AssertionError(f"directional gradient check: native={native}, detached ADBB={detached}")
    print(json.dumps({
        "torch": str(torch.__version__),
        "calibration": values,
        "feature_gradient": native,
        "detached_adb_control": detached,
        "unwindowed_rfft_control": unwindowed_rfft(),
        "status": "PASS",
    }, allow_nan=False))


if __name__ == "__main__":
    main()

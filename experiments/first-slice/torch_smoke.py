"""Exercise the native score head and a separate unwindowed RFFT control."""

import json
import math
import os
from fractions import Fraction
from pathlib import Path

import torch

from detection.gradient import check_detection_gradient
from excitation.domain import check_stage_domains
from excitation.replay import captured_power_gradient, gradient_and_floor
from excitation.wave_gradient import replay_wave_gradient
from mcgill.replay_frames import frozen_probes
from temporal.replay import replay_temporal
from power.replay import replay_power
from read_plan_replay import replay_read_plan
from torch2fmodel.score import score_from_features


def exact_raw_score(modulation, adb):
    """Interpret the stored binary64 inputs and published decimal coefficients exactly."""
    offset = Fraction("0.0282") * Fraction(modulation) + Fraction("0.8628")
    modulation_term = Fraction("56.1345") / (1 + offset**2)
    return modulation_term - Fraction("27.1451") * Fraction(adb) + Fraction("86.3515")


def replay_features(filename, engine, expected_pairs):
    results = Path(__file__).resolve().parents[1] / "six-pairs" / "results" / filename
    rows = [r for r in map(json.loads, results.read_text().splitlines()) if r.get("engine") == engine]
    pairs = {(r["reference"], r["test"]) for r in rows}
    if len(rows) != expected_pairs or len(pairs) != expected_pairs:
        raise ValueError(f"{filename}: expected {expected_pairs} distinct ordered pairs")

    modulation = torch.tensor([r["avg_mod_diff1"] for r in rows], dtype=torch.float64)
    adb = torch.tensor([r["adb"] for r in rows], dtype=torch.float64)
    scores = score_from_features(modulation, adb)
    raw_tolerance = Fraction("1e-12")
    half_unit = Fraction("0.0005")
    max_raw_error = Fraction(0)
    max_archived_raw_difference = Fraction(0)
    max_published_difference = Fraction(0)
    interior_margins = []
    for r, raw, clipped in zip(rows, scores.raw.tolist(), scores.clipped.tolist(), strict=True):
        exact = exact_raw_score(r["avg_mod_diff1"], r["adb"])
        raw_error = abs(Fraction(raw) - exact)
        archived_difference = abs(Fraction(raw) - Fraction(r["raw"]))
        target = Fraction(r["target"])
        published_difference = abs(Fraction(clipped) - target)
        expected_clip = min(100.0, max(0.0, raw))
        identity = r["reference"] == r["test"]
        if (raw_error > raw_tolerance or archived_difference > raw_tolerance
                or clipped != expected_clip or published_difference > half_unit
                or (identity and clipped != 100.0)):
            raise AssertionError(
                f"{engine} {r['reference']} vs {r['test']}: raw {raw}, "
                f"exact raw error {float(raw_error)}, archived raw {r['raw']}, "
                f"clipped {clipped}, published {r['target']}"
            )
        if not identity:
            exact_clipped = min(100, max(0, exact))
            margin = half_unit - abs(exact_clipped - target)
            if margin <= raw_tolerance:
                raise AssertionError(f"{engine} {r['test']}: raw tolerance reaches a rounding boundary")
            interior_margins.append((margin, r["reference"], r["test"]))
        max_raw_error = max(max_raw_error, raw_error)
        max_archived_raw_difference = max(max_archived_raw_difference, archived_difference)
        max_published_difference = max(max_published_difference, published_difference)
    margin, reference, test = min(interior_margins)
    return {"engine": engine, "pairs": len(rows), "max_raw_error_vs_exact": float(max_raw_error),
            "max_raw_difference_vs_archive": float(max_archived_raw_difference),
            "max_clipped_difference_vs_published": float(max_published_difference),
            "smallest_exact_rounding_margin": float(margin), "closest_pair": [reference, test]}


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
    power = replay_power()
    temporal = replay_temporal()
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print("::notice title=McGill frame power::" + json.dumps(power))
        print("::notice title=McGill temporal spreading::" + json.dumps(temporal))
    print(json.dumps({
        "torch": str(torch.__version__),
        "calibration": values,
        "stage_domains": check_stage_domains(),
        "detection_gradient": check_detection_gradient(),
        "matching_mcgill_frame_probes": frozen_probes(),
        "mcgill_read_plan": replay_read_plan(),
        "feature_replays": [
            replay_features("native-retry-ef65456.jsonl", "McGill-v1r0-with-Octave-compat", 6),
            replay_features("sassec-182-79007e9.jsonl", "audioeval-rs", 182),
        ],
        "feature_gradient": native,
        "composed_wave_gradient": replay_wave_gradient(),
        "detached_adb_control": detached,
        "unwindowed_rfft_control": unwindowed_rfft(),
        "temporal_spreading": temporal,
        "power": power,
        "excitation_gradient_and_floor": gradient_and_floor(),
        "captured_power_gradient": captured_power_gradient(),
        "status": "PASS",
    }, allow_nan=False))


if __name__ == "__main__":
    main()

"""Compare the fixed-length scorer with standalone CPU calls and frozen McGill results."""
import argparse
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import twof
import twof.batch as batch
from twof import waveform

EXPERIMENTS = Path(__file__).resolve().parents[1]
SLICE = EXPERIMENTS / "first-slice"
sys.path[:0] = [str(SLICE / "waveform"), str(SLICE)]
from gradient import load_pair
from replay_six import check_scalar


def branch_fields(result):
    return {
        "truncated_dB": result.trunc_db.to(torch.int32),
        "probability_winners": result.probability == result.probability.amax(-2, keepdim=True),
        "step_winners": result.steps == result.steps.amax(-2, keepdim=True),
    }


def observed_features(reference, test, chunk_frames):
    captured = []
    chunks = []
    original = batch._batch_precursors
    detect = batch._detection

    def observe(*args, **kwargs):
        value = original(*args, **kwargs)
        captured.append(value)
        return value

    def observe_detection(*args, **kwargs):
        result = detect(*args, **kwargs)
        chunks.append(branch_fields(result))
        return result

    with patch.object(batch, "_batch_precursors", observe), patch.object(batch, "_detection", observe_detection):
        values = twof.features_batch(reference, test, chunk_frames=chunk_frames)
    rows, = captured
    discrete = {k: torch.cat([d[k] for d in chunks], dim=1) for k in chunks[0]} if chunks else {}
    return values, rows, discrete


def standalone(reference, test):
    frames = []
    detect = waveform.mcgill_detection

    def observe(*args, **kwargs):
        result = detect(*args, **kwargs)
        frames.append(branch_fields(result))
        return result

    with patch.object(waveform, "mcgill_detection", observe):
        rows = waveform._precursors(reference, test)
    features = twof.features(reference, test)
    score = twof.score(reference, test)
    decisions = {k: torch.stack([d[k] for d in frames]) for k in frames[0]} if frames else {}
    return rows, features, score, decisions


def retained_rows(rows, i, native_plan):
    retained = native_plan.retained
    if not (rows.plans[i].bounds == native_plan.bounds and rows.plans[i].retained == retained):
        raise ValueError(f"Example {i} plan differs from {native_plan}")
    actual = rows.retained_mask[i].nonzero().flatten().tolist()
    eligible = rows.eligible_mask[i].nonzero().flatten().tolist()
    if actual != list(retained) or eligible != [j for j in retained if j >= 24]:
        raise ValueError(f"Example {i} wrong retained or eligible absolute frames: {actual}, {eligible}")
    times = slice(retained.start, retained.stop)
    return waveform._Precursors(rows.plans[i], rows.modulation[i, :, times].cpu(),
                                rows.weights[i, :, times].cpu(), rows.probability[i, times].cpu(),
                                rows.steps[i, times].cpu())


def check_public(values, scores, expected, expected_score, i):
    for field, actual, baseline, budget in (
        ("AvgModDiff1B", values.avg_mod_diff_1b, expected.avg_mod_diff_1b, 1e-8),
        ("ADBB", values.adb_b, expected.adb_b, 1e-9),
        ("raw", scores.raw, expected_score.raw, 4e-8),
        ("clipped", scores.clipped, expected_score.clipped, 4e-8),
    ):
        check_scalar(actual[i].item(), baseline.item(), budget, f"Example {i} {field}")
    if (scores.raw[i].item() > 100, scores.raw[i].item() < 0) != (expected_score.raw.item() > 100, expected_score.raw.item() < 0):
        raise ValueError(f"Example {i} clipping branch changed")


def mixed_fixture():
    ref, test = load_pair()
    late = ref.clone()
    late[:, :31*1024] = 0
    late[:, 54*1024:] = 0
    return torch.stack([ref, late, torch.zeros_like(ref)]), torch.stack([test, late.double(), test])


def verify_mixed(device):
    ref, test = mixed_fixture()
    with torch.no_grad():
        oracle = [standalone(r, t) for r, t in zip(ref, test, strict=True)]
        plans = [item[0].plan.retained for item in oracle]
        if len(set(plans)) != 3 or not (0 < oracle[0][2].clipped < 100 and oracle[1][2].raw > 100):
            raise ValueError("Fixture lost its distinct read plans, interior or clipped case")
        for indices, chunk in (([0], 16), ([0, 1], 16), ([0, 1, 2], 8), ([2, 1, 0], 5)):
            r, t = ref[indices].to(device), test[indices].to(device)
            values, rows, discrete = observed_features(r, t, chunk)
            scores = twof.score_batch(r, t, chunk_frames=chunk)
            for field in (*values, *scores):
                if field.shape != (len(indices),) or field.device != r.device:
                    raise ValueError(f"Wrong batch output shape or device: {field.shape}, {field.device}")
            for i, j in enumerate(indices):
                native, expected, expected_score, decisions = oracle[j]
                check_public(values, scores, expected, expected_score, i)
                actual = retained_rows(rows, i, native.plan)
                torch.testing.assert_close(actual.probability > .5, native.probability > .5)
                times = slice(native.plan.retained.start, native.plan.retained.stop)
                for name, field in decisions.items():
                    torch.testing.assert_close(discrete[name][i, times].cpu(), field, rtol=0, atol=0)
                for name, atol, rtol in (("modulation", 1e-9, 1e-9), ("weights", 1e-10, 1e-10),
                                         ("probability", 1e-10, 0), ("steps", 1e-9, 1e-9)):
                    torch.testing.assert_close(getattr(actual, name), getattr(native, name), atol=atol, rtol=rtol)
        check_scalar(oracle[0][2].raw.item(), 57.23275430556345, 4e-8, "Historical synthetic")
    base_test = test[0].detach().requires_grad_()
    base_grad, = torch.autograd.grad(twof.score(ref[0], base_test).clipped, base_test)
    mixed = test[:2].to(device).requires_grad_()
    gradient, = torch.autograd.grad(twof.score_batch(ref[:2].to(device), mixed).clipped[0], mixed)
    torch.testing.assert_close(gradient[1], torch.zeros_like(gradient[1]), rtol=0, atol=0)
    g = gradient[0].cpu()
    torch.testing.assert_close(g, base_grad, atol=1e-10, rtol=1e-6)
    slope = (g[0, :1024] * test[0, 0, :1024]).sum().item()
    # Independently checked at h=1e-5 and 1e-6 on the existing branch-stable fixture.
    if not math.isclose(slope, -2.804049439, abs_tol=1e-8, rel_tol=2e-4):
        raise ValueError(f"Fixed-direction waveform derivative changed: {slope}")
    print(json.dumps(dict(device=str(device), retained=[(p.start,p.stop) for p in plans],
                          max_gradient_error=(g-base_grad).abs().max().item(), directional_derivative=slope,
                          cross_item_nonzero=gradient[1].count_nonzero().item())), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--corpus-dir", type=Path, help="Directory containing SASSEC.zip and ReferenceNumbers.csv")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA parity run requires a CUDA device")
    torch.set_num_threads(1)
    verify_mixed(args.device)
    if args.corpus_dir:
        from corpus import verify_corpus
        verify_corpus(args.corpus_dir, args.device, retained_rows)


if __name__ == "__main__":
    main()

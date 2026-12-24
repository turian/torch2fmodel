"""Qualify waveform derivatives on two decoded PCM-count fixtures."""
import argparse
import json
import math
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.score import score_from_features
from gradient_observations import branch_changes, finite, observed
from verify import mixed_fixture


# Frozen before confirmation in issue 144. The full-vector criterion applies independently.
CAP = {"AvgModDiff1B": 4.80e-6, "raw": 4.31e-6}
SLOPE = -2.804049439
STEPS = (1e-4, 1e-5, 1e-6)


def emit(**report):
    print(json.dumps(report, allow_nan=False), flush=True)


def asymmetric():
    rng = torch.Generator().manual_seed(127)
    ref = torch.randint(-12000, 12001, (2, 2, 32768), generator=rng, dtype=torch.int16)
    disturbance = torch.randint(-700, 701, ref.shape, generator=rng, dtype=torch.int16)
    gains = torch.tensor([0.76, 0.89], dtype=torch.float64).view(1, 2, 1)
    return ref, ref.double() * gains + disturbance


def compare_component(name, expected, actual, atol=1e-10):
    if actual.shape != expected.shape:
        raise ValueError(f"{name} gradient shapes differ")
    finite(name, expected)
    finite(name, actual)
    error = finite(f"{name} difference", expected - actual).abs()
    coord = tuple(torch.unravel_index(error.argmax(), error.shape))
    failed = ~torch.isclose(actual, expected, atol=atol, rtol=1e-6)
    # The largest absolute error need not be the coordinate that fails isclose.
    excess = error - (atol + 1e-6 * expected.abs())
    worst = tuple(torch.unravel_index(excess.argmax(), error.shape))
    return dict(failed=failed.sum().item(), max_abs=error[coord].item(), index=[i.item() for i in coord],
                peak_scalar=expected.abs().max().item(), peak_batch=actual.abs().max().item(),
                worst=[expected[worst].item(), actual[worst].item()],
                scalar=expected[coord].item(), batch=actual[coord].item())


def sustained_gate(scalar, multi, branches):
    metrics = {key: compare_component(key, scalar[key], multi[key]) for key in scalar}
    for key, cap in CAP.items():
        if metrics[key]["max_abs"] > cap:
            raise ValueError(f"Exceeded sustained {key} ceiling: {metrics[key]}")
    unexpected = branches.keys() - {"modulation difference", "envelope change", "signed dB"}
    if unexpected:
        raise ValueError(f"Unexpected sustained branch changes: {sorted(unexpected)}")
    if metrics["ADBB"]["failed"]:
        raise ValueError("Sustained ADBB gradient changed")
    if metrics["raw"]["failed"] and not (metrics["AvgModDiff1B"]["failed"] and
                                         branches.keys() & {"modulation difference", "envelope change"}):
        raise ValueError("Unexplained sustained raw-gradient difference")
    return metrics


def rejection_controls(scalar, multi, branches):
    passed = []
    for value, expected in ((float("nan"), "Nonfinite"), (float("inf"), "Nonfinite"),
                            (scalar["raw"][0, 0].item() + 4 * CAP["raw"], "Exceeded sustained raw ceiling")):
        corrupted = {**multi, "raw": multi["raw"].clone()}
        corrupted["raw"][0, 0] = value
        try:
            sustained_gate(scalar, corrupted, branches)
        except ValueError as exc:
            if not str(exc).startswith(expected):
                raise
            if math.isnan(value):
                passed.append("nan")
            elif math.isinf(value):
                passed.append("infinity")
            else:
                passed.append("over_budget")
        else:
            raise ValueError(f"Sustained gate accepted injected {expected} fault")
    return passed


def sustained_db_ties(s, b):
    # Subtracting two close dB levels can leave one rounding unit on either side
    # of zero. Inspect every such coordinate before accepting a strict-rule change.
    a, z = s["signed dB"], b["signed dB"]
    mask = a.sign() != z.sign()
    level = torch.maximum(s["level"].abs(), b["level"].abs()).clamp_min(1)
    ulp = torch.nextafter(level, torch.full_like(level, math.inf)) - level
    distance = torch.maximum(a.abs(), z.abs()) / ulp
    if (distance[mask] > 4).any():
        raise ValueError("A differing sustained dB sign exceeded four local level ulps")
    for fields in (s, b):
        for field in ("probability winners", "step winners"):
            if fields[field][mask].count_nonzero():
                raise ValueError(f"A differing sustained dB sign had nonzero {field} operand")
    coordinates = mask.nonzero()
    return dict(count=len(coordinates), strict_rule_changes=((a > 0) != (z > 0)).sum().item(),
                max_level_ulps=distance[mask].max().item() if len(coordinates) else 0,
                first=[dict(index=c.tolist(), scalar=a[tuple(c)].item(), batch=z[tuple(c)].item())
                       for c in coordinates[:5]])


def prefix_slope(gradient, waveform):
    return finite("prefix derivative", finite("prefix products", gradient[0, :1024] * waveform[0, :1024]).sum()).item()


def tiled(x):
    """CUDA advances the streams a tile at a time unless a per-frame stage is replaced."""
    return x.is_cuda


def ordinary_call(reference, test, active, observed_raw, observed_gradients):
    """Compare one ordinary batch call, with no stage replaced, with the observed one."""
    leaf = test.detach().requires_grad_()
    modulation, adb = batch.features_batch(reference, leaf)
    score = score_from_features(modulation, adb)
    metrics = {}
    for name, value in (("AvgModDiff1B", modulation), ("ADBB", adb), ("raw", score.raw)):
        grad, = torch.autograd.grad(value[active], leaf, retain_graph=name != "raw")
        finite(f"ordinary {name} gradient", grad)
        if grad[:active].count_nonzero() or grad[active + 1:].count_nonzero():
            raise ValueError(f"Ordinary {name} gradient leaked into neighboring example")
        expected = observed_gradients[name]
        # Feature gradients can be small (ADBB is near 3e-9 per PCM count), so the
        # absolute allowance also shrinks with the largest observed entry.
        atol = 1e-10 if name == "raw" else min(1e-10, 1e-6 * expected.abs().max().item())
        metrics[name] = compare_component(name, expected, grad[active].cpu(), atol)
    return dict(score_equal=score.raw[active].item() == observed_raw, gradient=metrics.pop("raw"),
                feature_gradients=metrics)


def ordinary_gate(result):
    if not result["score_equal"]:
        raise ValueError("Ordinary batch call and observed batch call give different scores")
    for name, metric in (("raw", result["gradient"]), *result["feature_gradients"].items()):
        if metric["failed"]:
            raise ValueError(f"Ordinary batch {name} gradient differs from the observed one: {metric}")


def detached_carry_control(*args):
    """Cut the state that CUDA carries between tiles. Only the gradients may change."""
    original = batch._advance_stream

    def detached(es, filtered, state, *retentions):
        return original(es, filtered.detach(), type(state)(*(x.detach() for x in state)), *retentions)

    with patch.object(batch, "_advance_stream", detached):
        result = ordinary_call(*args)
    failures = {name: metric["failed"] for name, metric in
                (("raw", result["gradient"]), *result["feature_gradients"].items())}
    if not result["score_equal"] or not all(failures.values()):
        raise ValueError(f"Detached tile state was not rejected by its gradients alone: {result}")
    return failures


def compare(label, reference, test, active):
    single, sb, sg = observed(reference, test, batched=False, active=active, backward=True)
    multi, mb, mg = observed(reference, test, batched=True, active=active, backward=True)
    changes = branch_changes(sb, mb)
    for k, budget in (("AvgModDiff1B", 1e-8), ("ADBB", 1e-9), ("raw", 4e-8)):
        if not math.isclose(single[k], multi[k], abs_tol=budget, rel_tol=0):
            raise ValueError(f"Forward {k} changed: {single[k]}, {multi[k]}")
    if not (0 < single["raw"] < 100 and 0 < multi["raw"] < 100):
        raise ValueError("Expected both observations to have an interior score")
    metrics = {k: compare_component(k, sg[k], mg[k]) for k in sg}
    # Observing replaces stages, and CUDA then leaves the tiles that ordinary calls use.
    arguments = reference, test, active, multi["raw"], mg
    ordinary = ordinary_call(*arguments)
    if tiled(test) and label == "asymmetric":
        failures = detached_carry_control(*arguments)
        ordinary["detached_carry_failures"] = failures.pop("raw")
        ordinary["detached_carry_feature_failures"] = failures
    emit(fixture=label, active=active, device=str(test.device), scalar=single, batch=multi,
         branch_changes=changes, gradients=metrics, full_gradient_trial="FAIL" if metrics["raw"]["failed"] else "PASS",
         ordinary_call=ordinary)
    ordinary_gate(ordinary)
    if label == "asymmetric":
        if changes or any(m["failed"] for m in metrics.values()):
            raise ValueError("Asymmetric fixture failed its fixed-branch vector comparison")
        for name, grad in sg.items():
            if grad.abs().max().item() <= 1e-10 or mg[name].abs().max().item() <= 1e-10:
                raise ValueError(f"Asymmetric {name} gradient is within the absolute tolerance")
        return

    ties = sustained_db_ties(sb, mb)
    sustained_gate(sg, mg, changes)
    directions = [prefix_slope(grad["raw"], test[active].cpu()) for grad in (sg, mg)]
    if not all(math.isclose(d, SLOPE, rel_tol=2e-4, abs_tol=1e-8) for d in directions):
        raise ValueError(f"Sustained prefix derivative changed: {directions}")
    emit(fixture=label, signed_prefix_derivatives=directions, sustained_db_ties=ties,
         rejected_gradient_faults=rejection_controls(sg, mg, changes))
    sweep(reference, test, active, mb, directions[1])


@torch.no_grad()
def sweep(reference, test, active, baseline, ad):
    direction = torch.zeros_like(test)
    direction[active, 0, :1024] = test[active, 0, :1024]
    rows = []
    for h in STEPS:
        sides, changes = [], {}
        for label, sign in (("minus", -1), ("plus", 1)):
            shifted = test + (sign * h) * direction
            sides.append(batch.score_batch(reference, shifted).raw[active].item())
            # Replacing stages turns CUDA tiles off, so this second call supplies decisions only.
            _, branches, _ = observed(reference, shifted, batched=True, active=active, backward=False)
            changes[label] = branch_changes(baseline, branches)
        centered = (sides[1] - sides[0]) / (2 * h)
        if not math.isfinite(centered):
            raise ValueError(f"Nonfinite centered derivative at {h}")
        rows.append(dict(h=h, centered=centered, changes=changes, fixed=not any(changes.values())))
    fixed = [r for r in rows if r["fixed"]]
    emit(fixture="sustained", device=str(test.device), autograd=ad, bilateral_steps=rows)
    if len(fixed) < 2 or not all(math.isclose(r["centered"], ad, rel_tol=2e-4, abs_tol=1e-8) for r in fixed):
        raise ValueError("Expected two or more branch-stable steps agreeing with actual batch backward")


def cross_chunk(reference, test):
    # Cut the carried filter state in the stage that scores this device, so CUDA keeps its tiles.
    stage = "_advance_stream" if tiled(test) else "_temporal_spread"
    original = getattr(batch, stage)
    band_63 = (0, 0, 0, 63) if tiled(test) else (0, 0, 63)
    expected = 46338071.166
    rows = []
    if 1 not in mcgill_read_plan(reference[0].cpu()).retained:
        raise ValueError("Expected physical frame one to be retained")
    for mode in ("connected", "detached", "restored"):
        leaf = test.detach().requires_grad_()
        calls = 0
        later = []

        def observe(es, filtered, *rest):
            nonlocal calls
            if not torch.is_grad_enabled():
                return original(es, filtered, *rest)
            if calls == 1 and mode == "detached":
                filtered = filtered.detach()
            out = original(es, filtered, *rest)
            if calls == 1:
                later.append(out[0][band_63])  # Both stages return the pattern first.
            calls += 1
            return out

        with patch.object(batch, stage, observe):
            score = batch.score_batch(reference, leaf, chunk_frames=1)
        band, = later
        grad, = torch.autograd.grad(band, leaf)
        finite("cross-chunk gradient", grad)
        if grad[1:].count_nonzero():
            raise ValueError(f"{mode} cross-chunk gradient leaked into a neighbor")
        rows.append(dict(mode=mode, band=finite("second frame band 63", band).item(),
                         scores=[finite("raw", score.raw).tolist(), finite("clipped", score.clipped).tolist()],
                         slope=prefix_slope(grad[0], test[0]), neighbor_nonzero=0))
        del score, band, later, grad
    connected, cut, restored = rows
    emit(fixture="sustained", device=str(test.device), chunk_frames=1, absolute_frame=1, test_left_band=63,
         cross_chunk=rows)
    if not all(r["scores"] == connected["scores"] and r["band"] == connected["band"] for r in rows):
        raise ValueError("Detaching the carried state changed the forward band or score")
    if not math.isclose(connected["slope"], expected, rel_tol=1e-6) or restored["slope"] != connected["slope"]:
        raise ValueError("Connected cross-chunk derivative changed")
    if cut["slope"] != 0:
        raise ValueError("Prefix derivative survived the targeted chunk-state detachment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    device = parser.parse_args().device
    torch.set_num_threads(1)
    ref, test = (x[:2].to(device) for x in mixed_fixture())
    compare("sustained", ref, test, 0)
    cross_chunk(ref, test)
    ref, test = (x.to(device) for x in asymmetric())
    compare("asymmetric", ref, test, 0)
    compare("asymmetric", ref.flip(0), test.flip(0), 1)


if __name__ == "__main__":
    main()

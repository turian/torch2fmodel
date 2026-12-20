"""Replace selected abs derivatives in the sustained batch using CPU scalar signs."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import torch

from torch2fmodel import batch, waveform


# _modulation_detached performs three unstacked Tensor.abs calls per frame:
# reference envelope change (under torch.no_grad), test envelope change, and
# test-vs-reference modulation difference.
ABS_CALLS = ("ref_envelope", "test_envelope", "modulation")
SITES = ("test_envelope", "modulation")


class AbsoluteWithSign(torch.autograd.Function):
    """Return the native absolute value and use a supplied local slope in backward."""

    @staticmethod
    def forward(ctx, operand, sign):
        ctx.save_for_backward(sign)
        return torch.abs(operand)

    @staticmethod
    def backward(ctx, incoming):
        sign, = ctx.saved_tensors
        return incoming * sign, None


@dataclass
class Observation:
    operands: dict
    values: torch.Tensor
    gradients: dict


def observe(ref, test, *, batched, scalar_operands=None, substitute=(), same_sign=False, record=True):
    unknown = set(substitute) - set(SITES)
    if unknown:
        raise ValueError(f"Unsupported substitution site(s): {sorted(unknown)}; expected subset of {SITES}")
    if substitute and scalar_operands is None:
        raise ValueError("scalar_operands is required when substitute is non-empty")

    provider = batch if batched else waveform
    kernel_name = "_modulation" if batched else "_modulation_detached"
    forward_modulation = getattr(provider, kernel_name)
    native_abs = torch.Tensor.abs
    batch_size = ref.size(0)
    channels = ref.size(1)
    expected_shape = ((batch_size,) if batched else ()) + (channels, 109)
    operands = {site: [] for site in ABS_CALLS}

    def observe_frame(*args):
        # _modulation_detached contains exactly three unstacked Tensor.abs calls.
        # Check their shapes, grad-mode contract, and call order so a future kernel
        # change cannot silently retarget or bypass the probe.
        seen = []

        def absolute(x):
            if len(seen) >= len(ABS_CALLS):
                raise ValueError(f"Unexpected extra abs call #{len(seen) + 1} with shape {x.shape}")
            site = ABS_CALLS[len(seen)]
            seen.append(site)
            if x.shape != expected_shape:
                raise ValueError(f"Unexpected {site} operand shape {x.shape}, expected {expected_shape}")
            if site == "ref_envelope" and torch.is_grad_enabled():
                raise ValueError("Expected ref_envelope abs to execute under torch.no_grad()")
            if site != "ref_envelope" and not torch.is_grad_enabled():
                raise ValueError(f"Expected {site} abs to execute with gradients enabled")
            frame = len(operands[site])
            operands[site].append(x.detach().clone())
            if site == "ref_envelope" or (site not in substitute and not same_sign):
                return native_abs(x)
            sign = x.detach().sign()
            if site in substitute:
                target = sign[0] if batched else sign
                # Replacing this lane leaves every already-agreeing cell unchanged.
                target.copy_(scalar_operands[site][frame].sign())
            return AbsoluteWithSign.apply(x, sign)

        with patch.object(torch.Tensor, "abs", absolute):
            out = forward_modulation(*args)
        if tuple(seen) != ABS_CALLS:
            raise ValueError(f"Unexpected abs call sequence {seen}, expected {list(ABS_CALLS)}")
        return out

    ref_in = ref if batched else ref[0]
    test_in = (test if batched else test[0]).detach().requires_grad_()
    hook = patch.object(provider, kernel_name, observe_frame) if record else nullcontext()
    with hook, patch.object(provider, "score_from_features", wraps=provider.score_from_features) as calibration:
        result = (batch.score_batch if batched else waveform.score)(ref_in, test_in)
    calibration.assert_called_once()
    features = calibration.call_args.args
    values = torch.stack((*features, *result)).detach().clone()
    gradients = {}
    for name, output in zip(("avg_mod_diff_1b", "adb_b", "raw"), (*features, result.raw), strict=True):
        gradient, = torch.autograd.grad(output.flatten()[0], test_in, retain_graph=name != "raw")
        if not torch.isfinite(gradient).all():
            raise ValueError(f"Nonfinite {name} gradient")
        if batched and gradient[1:].count_nonzero():
            raise ValueError(f"{name} gradient leaked into the other clip")
        gradients[name] = gradient[0] if batched else gradient
    if record and any(not rows for rows in operands.values()):
        raise ValueError(f"Modulation hook on {provider.__name__}.{kernel_name} recorded no frames")
    observed = {site: torch.stack(rows) for site, rows in operands.items()} if record else {}
    if not torch.isfinite(values).all() or any(not x.isfinite().all() for x in observed.values()):
        raise ValueError("Nonfinite forward value")
    return Observation(observed, values, gradients)


def require_identical(label, actual, expected):
    if not torch.equal(actual.contiguous().view(torch.int64), expected.contiguous().view(torch.int64)):
        raise ValueError(f"Changed binary64 value in {label}")


def errors(actual, expected):
    difference = (actual - expected).abs()
    if difference.shape != expected.shape or not difference.isfinite().all():
        raise ValueError(f"Expected {expected.numel()} finite coordinate errors")
    where = torch.unravel_index(difference.argmax(), difference.shape)
    return dict(failed=int((difference > (1e-10 + 1e-6 * expected.abs())).sum()),
                max_abs=difference[where].item(), worst=[int(i) for i in where],
                scalar=expected[where].item(), batch=actual[where].item())


def run_diagnostic(
    ref,
    test,
    *,
    expected_frames=None,
    require_switches=True,
    require_baseline_discrepancy=True,
    fixed_coordinates=(),
    emit=None,
):
    scalar = observe(ref.cpu(), test.cpu(), batched=False)
    for table in (scalar.operands, scalar.gradients):
        for name, tensor in table.items():
            table[name] = tensor.to(test.device)
    baseline = observe(ref, test, batched=True)
    switches = {}
    for site in ABS_CALLS:
        operand = baseline.operands[site][:, 0]
        single = scalar.operands[site]
        if single.shape != operand.shape or (expected_frames is not None and len(operand) != expected_frames):
            raise ValueError(f"Unaligned scalar and batch operands at {site}")
        differing = (operand.sign() != single.sign()).nonzero()
        if require_switches and site in SITES and not len(differing):
            raise ValueError(f"Sustained fixture did not reproduce the expected {site} sign changes")
        if len(differing):
            first = tuple(differing[0].tolist())
            switches[site] = dict(count=len(differing), first=first, scalar=single[first].item(),
                                  batch=operand[first].item())
        else:
            switches[site] = dict(count=0)
    header = dict(torch=torch.__version__, python=platform.python_version(), threads=torch.get_num_threads(),
                  raw=baseline.values[2, 0].item(), switches=switches,
                  cpu_scalar=scalar.values.tolist(), batch=baseline.values[:, 0].tolist())
    if emit is not None:
        emit(header)
    outcomes = {}
    for arm, sites in (("native", ()), ("same_sign", ()), ("test_envelope", ("test_envelope",)),
                       ("modulation", ("modulation",)), ("both", SITES), ("restored", ())):
        actual = baseline if arm == "native" else observe(
            ref, test, batched=True, scalar_operands=scalar.operands, substitute=sites,
            same_sign=arm == "same_sign", record=arm != "restored")
        require_identical(f"{arm} features and scores", actual.values, baseline.values)
        for site, x in actual.operands.items():
            require_identical(f"{arm} {site} forward operands", x, baseline.operands[site])
        for name in actual.gradients:
            if arm in ("same_sign", "restored") or name == "adb_b":
                require_identical(f"{arm} {name} native backward control", actual.gradients[name], baseline.gradients[name])
        measures = {name: errors(value, scalar.gradients[name]) for name, value in actual.gradients.items()}
        if fixed_coordinates:
            measures["raw"]["fixed"] = [
                dict(index=coord, scalar=scalar.gradients["raw"][coord].item(),
                     batch=actual.gradients["raw"][coord].item())
                for coord in fixed_coordinates
            ]
        outcomes[arm] = measures
        if emit is not None:
            emit(dict(arm=arm, gradients=measures))
    discrepancy = outcomes["native"]["raw"]["failed"] > 0
    if require_baseline_discrepancy and not discrepancy:
        raise ValueError("Baseline full-vector discrepancy was absent")
    summary = dict(both_sites_sufficient=(outcomes["both"]["raw"]["failed"] == 0 if discrepancy else None),
                   all_forward_and_restoration_controls_passed=True)
    if emit is not None:
        emit(summary)
    return dict(header=header, outcomes=outcomes, summary=summary)


def require_agreement(report):
    """The current CPU fixture must preserve all observed signs and coordinate budgets."""
    if tuple(report["header"]["switches"]) != ABS_CALLS:
        raise ValueError("Missing or reordered sign observations")
    if tuple(report["outcomes"]) != ("native", "same_sign", "test_envelope", "modulation", "both", "restored"):
        raise ValueError("Missing or reordered gradient arms")
    for site, switches in report["header"]["switches"].items():
        if switches["count"]:
            raise ValueError(f"Unexpected {site} sign changes: {switches}")
    for arm, gradients in report["outcomes"].items():
        if tuple(gradients) != ("avg_mod_diff_1b", "adb_b", "raw"):
            raise ValueError(f"Missing or reordered {arm} gradients")
        for name, errors in gradients.items():
            if errors["failed"]:
                raise ValueError(f"Unexpected {arm} {name} gradient discrepancy: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-agreement", action="store_true",
                        help="Require matching signs and gradients on the current CPU wheel")
    args = parser.parse_args()
    torch.set_num_threads(1)
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from verify import mixed_fixture

    refs, tests = mixed_fixture()
    ref, test = refs[:2], tests[:2]
    if ref.shape != (2, 2, 65536) or test.shape != ref.shape:
        raise ValueError("Expected two 65,536-sample stereo pairs")
    report = run_diagnostic(
        ref,
        test,
        expected_frames=64,
        require_switches=not args.expect_agreement,
        require_baseline_discrepancy=not args.expect_agreement,
        emit=lambda record: print(json.dumps(record), flush=True),
    )
    if args.expect_agreement:
        require_agreement(report)
        print("CPU agreement confirmed across all signs and six gradient arms")


if __name__ == "__main__":
    main()

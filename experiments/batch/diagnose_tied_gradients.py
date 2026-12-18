"""Replace only selected abs derivatives in the sustained CPU batch waveform fixture."""
from contextlib import nullcontext
from dataclasses import dataclass
import json
import platform
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, modulation, waveform
from verify import mixed_fixture


SITES = ("envelope", "modulation")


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
    provider = batch if batched else waveform
    kernel_owner = batch if batched else modulation
    forward_modulation = kernel_owner._modulation
    native_abs = torch.Tensor.abs
    operands = {site: [] for site in SITES}

    def observe_frame(*args):
        # This scope contains exactly two Tensor.abs calls. Check their shapes
        # and call order to keep a future kernel change from retargeting the probe.
        seen = []

        def absolute(x):
            site = SITES[len(seen)]
            seen.append(site)
            leading = ((2,) if site == "envelope" else ()) + ((2,) if batched else ())
            if x.shape != (*leading, 2, 109):
                raise ValueError(f"Unexpected {site} operand shape {x.shape}")
            frame = len(operands[site])
            operands[site].append(x.detach().clone())
            if site not in substitute and not same_sign:
                return native_abs(x)
            sign = x.detach().sign()
            if site in substitute:
                target = sign[:, 0] if site == "envelope" else sign[0]
                # Replacing this lane leaves every already-agreeing cell unchanged.
                target.copy_(scalar_operands[site][frame].sign())
            return AbsoluteWithSign.apply(x, sign)

        with patch.object(torch.Tensor, "abs", absolute):
            out = forward_modulation(*args)
        if tuple(seen) != SITES:
            raise ValueError(f"Unexpected abs call sequence {seen}")
        return out

    ref = ref if batched else ref[0]
    test = (test if batched else test[0]).detach().requires_grad_()
    hook = patch.object(kernel_owner, "_modulation", observe_frame) if record else nullcontext()
    with hook, patch.object(provider, "score_from_features", wraps=provider.score_from_features) as calibration:
        result = (batch.score_batch if batched else waveform.score)(ref, test)
    calibration.assert_called_once()
    features = calibration.call_args.args
    values = torch.stack((*features, *result)).detach().clone()
    gradients = {}
    for name, output in zip(("avg_mod_diff_1b", "adb_b", "raw"), (*features, result.raw), strict=True):
        gradient, = torch.autograd.grad(output.flatten()[0], test, retain_graph=name != "raw")
        if not torch.isfinite(gradient).all():
            raise ValueError(f"Nonfinite {name} gradient")
        if batched and gradient[1].count_nonzero():
            raise ValueError(f"{name} gradient leaked into the other clip")
        gradients[name] = gradient[0] if batched else gradient
    observed = {site: torch.stack(rows) for site, rows in operands.items()} if record else {}
    if not torch.isfinite(values).all() or any(not x.isfinite().all() for x in observed.values()):
        raise ValueError("Nonfinite forward value")
    return Observation(observed, values, gradients)


def require_identical(label, actual, expected):
    if not torch.equal(actual.contiguous().view(torch.int64), expected.contiguous().view(torch.int64)):
        raise ValueError(f"Changed binary64 value in {label}")


def errors(actual, expected):
    difference = (actual - expected).abs()
    if difference.shape != (2, 65536) or not difference.isfinite().all():
        raise ValueError("Expected 131072 finite coordinate errors")
    where = torch.unravel_index(difference.argmax(), difference.shape)
    return dict(failed=int((difference > (1e-10 + 1e-6 * expected.abs())).sum()),
                max_abs=difference[where].item(), worst=[int(i) for i in where],
                scalar=expected[where].item(), batch=actual[where].item())


def main():
    torch.set_num_threads(1)
    refs, tests = mixed_fixture()
    ref, test = refs[:2], tests[:2]
    scalar = observe(ref, test, batched=False)
    baseline = observe(ref, test, batched=True)
    switches = {}
    for site in SITES:
        all_lanes = baseline.operands[site]
        operand = all_lanes[:, :, 0] if site == "envelope" else all_lanes[:, 0]
        single = scalar.operands[site]
        if single.shape != operand.shape or len(operand) != 64:
            raise ValueError(f"Unaligned scalar and batch operands at {site}")
        differing = (operand.sign() != single.sign()).nonzero()
        if not len(differing):
            raise ValueError(f"Sustained fixture did not reproduce the expected {site} sign changes")
        first = tuple(differing[0].tolist())
        switches[site] = dict(count=len(differing), first=first, scalar=single[first].item(),
                              batch=operand[first].item())
    print(json.dumps(dict(torch=torch.__version__, python=platform.python_version(), threads=torch.get_num_threads(),
                          raw=baseline.values[2, 0].item(), switches=switches)), flush=True)
    outcomes = {}
    for arm, sites in (("native", ()), ("same_sign", ()), ("envelope", ("envelope",)),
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
        outcomes[arm] = measures
        print(json.dumps(dict(arm=arm, gradients=measures)), flush=True)
    if outcomes["native"]["raw"]["failed"] == 0:
        raise ValueError("Baseline full-vector discrepancy was absent")
    # A nonzero residual is an informative outcome of the experiment.
    print(json.dumps(dict(both_sites_sufficient=outcomes["both"]["raw"]["failed"] == 0,
                          all_forward_and_restoration_controls_passed=True)), flush=True)


if __name__ == "__main__":
    main()
